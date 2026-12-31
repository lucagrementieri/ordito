"""Regression tests for ``ordito.laplacian`` against igl (CPU reference)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, Literal, cast

import igl
import numpy as np
import potpourri3d as pp3d
import pytest
import pytorch3d.ops as p3d_ops
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import trimesh as tm
import trimesh.smoothing as tms
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
import ordito.typing as odt
from ordito import _common, _launch
from ordito.constants import TOLERANCE_MOLLIFY
from ordito.kernels import array as kernel_array
from ordito.kernels import laplacian as kernel_laplacian
from tests.comparisons import assert_nonconstant, meshlab_umbrella, sparse_allclose
from tests.conftest import MESHES
from tests.conversions import (
    bsr_to_csr,
    bsr_to_dense,
    faces_igl,
    mesh_igl,
    numpy_to_warp,
    points_to_warp,
    trimesh_to_meshlib,
    trimesh_to_pytorch3d,
    trimesh_to_pyvista,
    warp_empty,
)

# The intrinsic route takes ``float32`` edge lengths, and on needles those lengths do not determine
# the triangle: igl's own ``cotmatrix_entries``, handed its ``float64`` lengths rounded to
# ``float32``, moves by 22x the ``1e-5`` entry tolerance on ``saddle_graded`` and 25x on
# ``sphere_irregular`` (the area is ``eps * aspect^2`` sensitive to the sides). So a comparison
# against a reference fed ``float64`` lengths or positions cannot hold there, and these tests keep
# the needle-free ``sphere_well_shaped`` (0.03x). ``test_cotmatrix_entries_intrinsic`` runs on the
# hard fixtures by handing igl the same rounded lengths; ``robust_laplacian`` warns where the
# rounding moves its rows (``test_robust_laplacian_warns_where_lengths_do_not_determine_it``).
_INTRINSIC_MESHES = ["sphere_well_shaped", "sphere_well_shaped_open"]

# -----------------------------------------------------------------------------------------
# face_gradients (libigl `grad`, pyvista `compute_derivative`)
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("face_gradients", "igl", "pyvista")
def test_face_gradients_matches_igl_and_pyvista(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The per-face gradient against libigl's sparse operator and VTK's per-point field.

    **igl, Class B (matrix form applied)**: ``igl.grad`` is the same operator as a sparse
    ``(3F, V)`` map. igl returns the operator; ordito returns its product with the field. The named
    transform is therefore to *apply* igl's matrix and unstack the result, which comes back as
    ``[all x; all y; all z]`` rather than interleaved -- getting that wrong yields a permutation of
    the right numbers, so the test also checks the gradient's defining identity,
    ``dot(grad, v1 - v0) == values[v1] - values[v0]`` for every face, which no permutation
    satisfies (and a finite difference along the edges, or a gradient left in the wrong plane,
    fails). The tolerance is the package's standard ``1e-5`` rather than something tighter, and the
    reason is structural rather than a fudge: ordito accumulates in ``float64`` but takes its
    normals and areas from ``face_normals_and_areas``, which is ``float32``, so the geometry enters
    at single precision where igl's is double throughout. Measured worst deviation across these
    fixtures is **2.1e-7 of the largest gradient** (``sphere_irregular``; 1.2e-7 on
    ``saddle_graded``) -- a float32-vs-float64 gap, not a disagreement about the operator.

    **pyvista, Class B (averaged onto vertices)**: ``compute_derivative`` returns a per-**point**
    gradient for a point-data field, and ``preference='cell'`` does not move it (measured: the array
    stays ``(n_vertices, 3)``), so the named transform is ordito's answer averaged onto vertices
    with ``interpolation.average_onto_vertices`` -- which turns out to be exactly what VTK computes,
    element-wise to 1.4e-07 on ``sphere_irregular`` and 5.9e-08 on ``saddle_graded``. Its tangential
    convention is pinned by [`test_face_gradients_pyvista_reference_is_tangential`].
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np, faces_np = mesh_igl(mesh_tm)
    n_vertices = vertices_np.shape[0]
    values_np = np.ascontiguousarray(vertices_np[:, 2])
    values_wp = wp.array(values_np, dtype=wp.float64, device=mesh_wp.device)
    gradients_np = od.laplacian.face_gradients(mesh_wp.points, mesh_wp.indices, values_wp).numpy()

    # igl: apply the operator and unstack [all x; all y; all z].
    n_faces = faces_np.shape[0]
    stacked_igl = np.asarray(igl.grad(vertices_np, faces_np) @ values_np)
    gradients_igl = np.stack(
        [stacked_igl[:n_faces], stacked_igl[n_faces : 2 * n_faces], stacked_igl[2 * n_faces :]],
        axis=1,
    )
    assert np.allclose(gradients_np, gradients_igl, rtol=1e-5, atol=1e-5)

    # The identity that defines a piecewise-linear gradient, independent of either library.
    edges_np = vertices_np[faces_np[:, 1]] - vertices_np[faces_np[:, 0]]
    differences_np = values_np[faces_np[:, 1]] - values_np[faces_np[:, 0]]
    assert np.allclose(np.einsum("ij,ij->i", gradients_np, edges_np), differences_np, atol=1e-5)

    # pyvista: a per-point gradient, compared after averaging ordito's onto vertices.
    mesh_pv = trimesh_to_pyvista(mesh_tm)
    mesh_pv.point_data["field"] = values_np
    gradients_pv = np.asarray(
        mesh_pv.compute_derivative(scalars="field", gradient=True).point_data["gradient"]
    )
    averaged_np = np.stack(
        [
            od.interpolation.average_onto_vertices(
                n_vertices,
                mesh_wp.indices,
                wp.array(
                    np.ascontiguousarray(gradients_np[:, axis], dtype=np.float32),
                    dtype=wp.float32,
                    device=mesh_wp.device,
                ),
            ).numpy()
            for axis in range(3)
        ],
        axis=1,
    )
    assert np.allclose(averaged_np, gradients_pv, rtol=1e-5, atol=1e-5)


def test_face_gradients_pyvista_reference_is_tangential() -> None:
    """
    Not a library comparison: pins the convention VTK's reference above computes.

    The quantity is the **tangential** surface gradient on both sides, which is the thing most
    likely to be misread as a bug: for ``f = x`` on the unit sphere the mean is ``2/3 e_x``, not
    ``e_x``, because the ambient x-direction is only partly tangent to the surface. The value is
    asserted rather than described; it involves no Warp array, so it runs once per process.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3, radius=1.0)
    sphere_pv = trimesh_to_pyvista(sphere_tm)
    sphere_pv.point_data["field"] = np.ascontiguousarray(sphere_tm.vertices[:, 0])
    sphere_gradient_pv = np.asarray(
        sphere_pv.compute_derivative(scalars="field", gradient=True).point_data["gradient"]
    )
    assert np.allclose(sphere_gradient_pv.mean(axis=0), [2.0 / 3.0, 0.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity(
    "face_gradients",
    "meshlib",
    benchmarked=False,
    reason="gradientInTri takes one triangle's three corners and three values, so "
    "a batched row would be a Python loop over the face buffer and would time the "
    "loop rather than MeshLib -- the same reason a per-element loop is barred "
    "from a benchmark row, and the same call shape as triCenter and "
    "triangleAspectRatio in tests/test_triangles.py. It is nonetheless the only "
    "reference in the suite that returns the gradient itself rather than the "
    "operator, which is what makes it worth comparing here. igl and pyvista carry "
    "the timed rows for this group.",
)
def test_face_gradients_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the *applied* gradient, face by face, against the only reference that returns it.

    igl gives this operator as a sparse ``(3F, V)`` matrix and pyvista as a smoothed point field,
    so both need a named transform before they can be compared (see the test above).
    ``gradientInTri`` is the third form -- one triangle's three corners and three values in, one
    vector out -- and needs none: it is the same quantity ordito returns, in the same units, per
    face.

    Measured on ``sphere_irregular``: **1.9e-04** absolute, **4.0e-07** relative per face, against
    gradient norms spanning 1 243 (``saddle_graded``: 2.2e-07 relative) -- so the residual is the
    float32 vertex buffer on both sides (MeshLib stores points in float32 too; its own
    round-trip is 2.58e-08) rather than a disagreement about the formula.

    The four-argument overload is the one to call: ``gradientInTri(b, c, vb, vc)`` assumes the value
    at ``a`` is zero and returns a different vector, and nothing in the signature says so. And the
    **double** one (``Vector3d``), fed the same float32 corners: the float32 overload solves the
    2x2 Gram system ``bb * cc - bc^2``, which cancels on a needle -- on ``saddle_graded`` it
    returned ``None`` (``det <= 0``) for 16 faces and was off by up to 176 % on others, where the
    double overload agrees with ordito to 2.0e-07 relative (gradients reach 6.8e5 there).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = np.asarray(mesh_tm.faces)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    rng = np.random.default_rng(7)
    field_np = rng.standard_normal(len(mesh_tm.vertices))

    field_wp = wp.array(field_np, dtype=wp.float64, device=mesh_wp.device)
    gradients_wp = od.laplacian.face_gradients(mesh_wp.points, mesh_wp.indices, field_wp)

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    assert mesh_ml.topology.numValidFaces() == len(faces_np) > 0  # non-vacuity
    gradients_ml = np.array(
        [
            [
                *mm.gradientInTri(
                    mm.Vector3d(*vertices_np[a].tolist()),
                    mm.Vector3d(*vertices_np[b].tolist()),
                    mm.Vector3d(*vertices_np[c].tolist()),
                    float(field_np[a]),
                    float(field_np[b]),
                    float(field_np[c]),
                )
            ]
            for a, b, c in faces_np
        ]
    )
    # Non-vacuity: a constant field would make every row zero and pass any tolerance.
    assert_nonconstant(np.linalg.norm(gradients_ml, axis=1), tol=1.0)
    assert np.allclose(gradients_wp.numpy(), gradients_ml, rtol=1e-5, atol=1e-5)


def test_face_gradients_precomputed_face_data(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """Passing the face normals and areas must not change the answer -- only skip recomputing."""
    _mesh_tm, mesh_wp = saddle_graded
    values_wp = wp.array(
        np.ascontiguousarray(mesh_wp.points.numpy()[:, 2], dtype=np.float64),
        dtype=wp.float64,
        device=mesh_wp.device,
    )
    normals_wp, areas_wp = od.triangles.face_normals_and_areas(mesh_wp.points, mesh_wp.indices)

    derived = od.laplacian.face_gradients(mesh_wp.points, mesh_wp.indices, values_wp)
    supplied = od.laplacian.face_gradients(
        mesh_wp.points, mesh_wp.indices, values_wp, face_normals=normals_wp, face_areas=areas_wp
    )
    assert np.array_equal(derived.numpy(), supplied.numpy())


# -----------------------------------------------------------------------------------------
# cotmatrix_entries
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("cotmatrix_entries", "igl")
def test_cotmatrix_entries(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: the per-face half-cotangent table against ``igl.cotmatrix_entries``, column order too.

    igl uses the same ``(n_faces, 3)`` opposite-corner convention, so no permutation is needed
    -- which makes this the test that pins the column order every downstream assembly depends
    on.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    cot_entries_igl = igl.cotmatrix_entries(*mesh_igl(mesh_tm))
    cot_entries_wp = od.laplacian.cotmatrix_entries(mesh_wp.points, mesh_wp.indices)

    assert np.allclose(cot_entries_wp.numpy(), cot_entries_igl, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular_cap"])
def test_nonnegative_weights_are_igls_clamped_at_zero(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: ``igl.cotmatrix_entries`` with its negative entries set to zero, the named transform.

    Both the table and the operator assembled from it (in SciPy from igl's clamped table, the
    igl sign convention) are compared. The fixtures are the obtuse ones: ``saddle_graded``'s
    needles give 1 024 negative half-cotangents of 6 534 and ``sphere_irregular_cap`` 369 of
    1 551, so the clamp changes both answers; every operator off-diagonal is then ``>= 0``. A
    caller's ``cot_entries`` cannot be clamped by ``cotmatrix``, which says so.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np, faces_np = mesh_igl(mesh_tm)
    cot_entries_igl = np.asarray(igl.cotmatrix_entries(vertices_np, faces_np))
    assert (cot_entries_igl < 0).sum() > 300
    clamped_igl = np.maximum(cot_entries_igl, 0.0)

    cot_entries_wp = od.laplacian.cotmatrix_entries(
        mesh_wp.points, mesh_wp.indices, nonnegative_weights=True
    )
    assert np.allclose(cot_entries_wp.numpy(), clamped_igl, rtol=1e-5, atol=1e-5)

    n_vertices = vertices_np.shape[0]
    # Column ``c`` weighs the edge opposite corner ``c``: (1, 2), (2, 0), (0, 1).
    rows = np.concatenate([faces_np[:, (c + 1) % 3] for c in range(3)])
    cols = np.concatenate([faces_np[:, (c + 2) % 3] for c in range(3)])
    weights = np.concatenate([clamped_igl[:, c] for c in range(3)])
    off_diagonal = sp.coo_matrix((weights, (rows, cols)), shape=(n_vertices, n_vertices))
    off_diagonal = (off_diagonal + off_diagonal.T).tocsr()
    laplacian_np = (off_diagonal - sp.diags(np.asarray(off_diagonal.sum(axis=1)).ravel())).tocsr()
    laplacian_wp = bsr_to_csr(
        od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, nonnegative_weights=True)
    )
    assert sparse_allclose(laplacian_wp, laplacian_np, rtol=1e-5, atol=1e-5)
    assert (laplacian_wp - sp.diags(laplacian_wp.diagonal())).min() >= 0.0

    with pytest.raises(ValueError, match="nonnegative_weights clamps the weights it computes"):
        od.laplacian.cotmatrix(
            mesh_wp.points, mesh_wp.indices, cot_entries_wp, nonnegative_weights=True
        )


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity(
    "cotmatrix_entries",
    "meshlib",
    benchmarked=False,
    reason="leftCotan answers one directed edge per call, so a batched row would "
    "be a Python loop over the edge buffer and would price the loop rather than "
    "MeshLib's arithmetic -- the per-element rule. igl carries the "
    "timed row for this group, and it is the same quantity.",
)
def test_cotmatrix_entries_matches_meshlib(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class B (a factor of two, and an edge-to-corner mapping): ``leftCotan`` per directed edge.

    Two named transforms, both of which the loop below performs rather than assumes. MeshLib keys
    the weight by the *directed edge* whose left face owns it, so the ``(face, corner)`` slot is
    recovered from the edge's endpoints -- the corner is the face vertex that is neither
    ``org(e)`` nor ``dest(e)``. And ``leftCotan`` is the plain cotangent where ordito's table
    holds **half** of it (igl's convention), so the comparison carries the factor 2.

    Measured on the three fixtures: **2.38e-07** absolute, 1.35e-07 relative. The loop also asserts
    it filled every slot, which is what makes the mapping a claim rather than a hope -- a mapping
    that silently missed a corner would leave a zero there and still pass an ``allclose`` on a
    nearly-flat mesh.

    ``cotan(topology, points, ue)`` is *not* the pairing: it is the sum of the two ``leftCotan``
    values across an undirected edge, i.e. the assembled off-diagonal, which is what
    [`test_cotmatrix`] compares through igl's matrix.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    faces_np = np.asarray(mesh_tm.faces)
    entries_wp = od.laplacian.cotmatrix_entries(mesh_wp.points, mesh_wp.indices).numpy()

    mesh_ml = trimesh_to_meshlib(mesh_tm)
    topology_ml, points_ml = mesh_ml.topology, mesh_ml.points
    cot_ml = np.zeros_like(entries_wp)
    filled = np.zeros(entries_wp.shape, dtype=bool)
    for undirected in range(topology_ml.undirectedEdgeSize()):
        for edge_ml in (mm.EdgeId(2 * undirected), mm.EdgeId(2 * undirected + 1)):
            face_ml = topology_ml.left(edge_ml)
            if not face_ml.valid():
                continue  # a boundary edge has no left face, so it owns no corner
            org, dest = int(topology_ml.org(edge_ml)), int(topology_ml.dest(edge_ml))
            row = faces_np[int(face_ml)]
            corner = int(np.flatnonzero((row != org) & (row != dest))[0])
            cot_ml[int(face_ml), corner] = mm.leftCotan(topology_ml, points_ml, edge_ml)
            filled[int(face_ml), corner] = True

    assert filled.all()  # the mapping reached every (face, corner) slot
    # Non-vacuity: the table must carry real weights, and on the irregular fixtures it must vary
    # (on a regular mesh it is constant by construction, and a spread check there would be testing
    # the fixture rather than the function). Individual entries do sit near zero -- a right-angled
    # corner has cotangent 0 -- so only the maximum is bounded away.
    assert np.abs(entries_wp).max() > 0.1
    assert_nonconstant(entries_wp, tol=0.1)
    assert np.allclose(2.0 * entries_wp, cot_ml, rtol=1e-5, atol=1e-5)


# -----------------------------------------------------------------------------------------
# cotmatrix_entries_intrinsic
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("cotmatrix_entries_intrinsic", "igl")
def test_cotmatrix_entries_intrinsic(
    request: pytest.FixtureRequest, mesh_name: str, dtype: type[wp.float32 | wp.float64]
) -> None:
    """
    Class A: the length-only overload against igl's, both fed the same ``float32`` lengths.

    igl's ``edge_lengths``, rounded to ``float32``, go to both sides, so only the formula differs
    -- not [`ordito.edges`] (which has its own oracle), and not the rounding, which on these
    needles moves igl's own answer 22-25x the ``1e-5`` tolerance (``_INTRINSIC_MESHES``).

    The ``float64`` arm evaluates in ``float64`` and equals igl's ``float64`` evaluation bit for
    bit on both fixtures (asserted at 1e-12). It used to compute in ``float32`` and cast: 6.5x the
    ``1e-5`` tolerance off on ``saddle_graded``. The ``float32`` arm is ``float32`` arithmetic, and
    the law of cosines cancels a needle's squared sides, so it is measured against each face's
    largest weight: 2.0e-7 / 2.3e-7 there (``saddle_graded`` / ``sphere_irregular``), bar 1e-6.
    With the area's Kahan formula fed the sides in the wrong order (as it was until 2026-10-08) the
    ``float32`` arm fails on both fixtures (a needle's area 1.2e-4 off); the ``float64`` arm does
    not see it, the reversed order costing only ``float64`` digits.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    edge_lengths_np = np.asarray(igl.edge_lengths(*mesh_igl(mesh_tm))).astype(np.float32)
    cot_entries_igl = igl.cotmatrix_entries(edge_lengths_np.astype(np.float64))
    edge_lengths_wp = odt.as_array2d(
        wp.array(edge_lengths_np, dtype=wp.float32, device=mesh_wp.device), wp.float32
    )
    cot_entries_wp = od.laplacian.cotmatrix_entries_intrinsic(edge_lengths_wp, dtype=dtype)

    assert cot_entries_wp.dtype == dtype
    assert np.ptp(cot_entries_igl) > 100.0  # non-vacuity: the needles' weights are present
    if dtype == wp.float64:
        assert np.allclose(cot_entries_wp.numpy(), cot_entries_igl, rtol=1e-12, atol=0.0)
    else:
        face_scale = np.abs(cot_entries_igl).max(axis=1, keepdims=True)
        assert (np.abs(cot_entries_wp.numpy() - cot_entries_igl) / face_scale).max() < 1e-6


# -----------------------------------------------------------------------------------------
# cotmatrix (and the mass matrix it is compared alongside)
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("cotmatrix", "igl", "potpourri3d")
@pytest.mark.parity("mass_matrix_entries", "potpourri3d")
def test_cotmatrix(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    The assembled cotangent operator against ``igl.cotmatrix`` and geometry-central's bindings.

    **igl, Class A, dense and elementwise**: both are densified first, because the two builds
    order their CSR entries differently while holding the same matrix. This is the igl sign
    convention (negative diagonal), which the module's other operators deliberately do not share.

    **potpourri3d**: a third independent implementation of quantities libigl already pins is worth
    having precisely because it is cheap: these are the operators every solver in the library is
    built on, so a regression here surfaces as a wrong answer several modules away.
    ``vertex_areas`` is Class A: it is one third of the incident face areas, which is exactly the
    barycentric lumped mass diagonal ``mass_matrix_entries`` returns. ``cotan_laplacian`` is
    Class B, and the transform is a **sign flip**. geometry-central builds the
    positive-semidefinite Laplacian while libigl -- and ordito with it -- builds the negative one:
    measured on ``icosahedron``, ``pp3d.cotan_laplacian`` is ``-igl.cotmatrix`` to 1e-9 entry for
    entry, with a ``+2.887`` diagonal against igl's ``-2.887``. Neither is wrong, but handing one to
    a solver expecting the other flips the sign of every diffusion step, so the negation here is the
    substance of the comparison rather than bookkeeping. Read potpourri3d as the *weakest* of the
    three references rather than the strongest: it assembles both of these in vectorized numpy into
    a scipy COO, not in geometry-central's C++, so it is closer to an independent re-derivation of
    the same formula than to a separate codebase.

    **Null space, not a library comparison**: the constant vector must be in the operator's null
    space. Both sides are checked against the *property* rather than against each other -- igl at
    1e-10 in float64 and ordito at 1e-6 of each row's absolute sum in float32 -- which is what makes
    the differing thresholds honest rather than a hidden tolerance. Catches a row that does not sum
    to zero, which a matrix comparison at 1e-5 can miss on a large-valued row. Relative per row
    because the float32 residual is a rounding of the row's own sum: measured at most 1.0e-7 of it
    on every fixture, where an absolute bound (1e-4 on the vector norm, once) read 2.0e-3 on
    ``saddle_graded``, whose rows reach 4 842.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np, faces_np = mesh_igl(mesh_tm)

    laplacian_igl = igl.cotmatrix(vertices_np, faces_np).tocsr()
    laplacian_wp = bsr_to_csr(od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices))
    assert sparse_allclose(laplacian_wp, laplacian_igl, rtol=1e-5, atol=1e-5)

    faces_pp = np.ascontiguousarray(faces_np, dtype=np.int32)
    cotmatrix_pp = pp3d.cotan_laplacian(vertices_np, faces_pp).tocsr()
    assert sparse_allclose(laplacian_wp, -cotmatrix_pp, rtol=1e-5, atol=1e-5)

    mass_pp = pp3d.vertex_areas(vertices_np, faces_pp)
    mass_wp = od.laplacian.mass_matrix_entries(mesh_wp.points, mesh_wp.indices)
    assert np.allclose(mass_wp.numpy(), mass_pp, rtol=1e-5, atol=1e-5)

    ones = np.ones(vertices_np.shape[0], dtype=np.float64)
    assert np.linalg.norm(cast("np.ndarray", laplacian_igl @ ones)) < 1e-10
    ones_wp = np.ones(mesh_wp.points.size, dtype=np.float32)
    row_scale = np.asarray(abs(laplacian_wp).sum(axis=1)).ravel()
    assert (np.abs(laplacian_wp @ ones_wp) / row_scale).max() < 1e-6


@pytest.mark.parity("cotmatrix", "pytorch3d")
@pytest.mark.parity("mass_matrix", "pytorch3d")
def test_cotmatrix_and_mass_match_pytorch3d(sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh]) -> None:
    """
    Class B: ``cot_laplacian`` returns **twice** ordito's off-diagonal and a **zero** diagonal.

    Two conventions in one call and neither is guessable from the name. The off-diagonal ratio is
    measured at exactly ``0.5`` -- ordito keeps the *half*-cotangent table that
    ``cotmatrix_entries`` produces, pytorch3d assembles the sum -- and pytorch3d never writes the
    row sum onto the diagonal at all (``max|diag|`` is ``0.0``, not merely small), where ordito's
    ``cotmatrix`` assembles it. So the comparison is off-diagonals only, and the zero diagonal is
    asserted rather than sidestepped, because it is what a caller assembling from
    ``cot_laplacian`` has to know: the ``laplacian_smoothing_loss`` variants need that
    matrix and not this one.

    Its second return value is the mass matrix in the reciprocal: ``1 / inv_areas`` is **three
    times** ordito's ``mass_matrix`` diagonal, because the barycentric lumped mass is a third of
    the incident area sum. Measured 5.96e-08 absolute / 2.45e-07 relative.

    On ``sphere_well_shaped``, not ``sphere_irregular``: ``cot_laplacian`` forms its cotangents by
    the law of cosines in ``float32`` (its ``float64`` path fails inside, a scatter dtype mismatch),
    which cancels on ``sphere_irregular``'s needles -- 4.7e-02 off ordito's off-diagonals there,
    where ordito agrees with igl's ``float64`` matrix (``test_cotmatrix``).
    """
    mesh_tm, mesh_wp = sphere_well_shaped
    n_vertices = len(mesh_tm.vertices)
    mesh_p3d = trimesh_to_pytorch3d(mesh_tm)
    verts_p3d, faces_p3d = mesh_p3d.verts_packed(), mesh_p3d.faces_packed()
    assert verts_p3d is not None
    assert faces_p3d is not None
    cotangent_p3d, inv_areas_p3d = p3d_ops.cot_laplacian(verts_p3d, faces_p3d)
    cotangent_p3d = cotangent_p3d.to_dense().numpy()
    inv_areas_p3d = inv_areas_p3d.numpy().reshape(-1)

    cotangent_np = bsr_to_dense(od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices), n_vertices)
    mass_np = bsr_to_dense(od.laplacian.mass_matrix(mesh_wp.points, mesh_wp.indices), n_vertices)

    off_diagonal = ~np.eye(n_vertices, dtype=bool)
    assert float(np.abs(np.diag(cotangent_p3d)).max()) == 0.0
    assert float(np.abs(cotangent_p3d[off_diagonal]).max()) > 1e-2
    assert np.allclose(
        cotangent_np[off_diagonal], 0.5 * cotangent_p3d[off_diagonal], rtol=1e-5, atol=1e-6
    )
    assert np.allclose(1.0 / inv_areas_p3d, 3.0 * np.diag(mass_np), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("laplacian_equal_weight", "pytorch3d")
@pytest.mark.parity("laplacian_inverse_distance", "pytorch3d")
def test_laplacian_operators_match_pytorch3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class B: the two ``ops`` graph Laplacians are ordito's two ``equal_weight`` branches.

    Both transforms were recovered by measurement rather than read off the docstrings. For the
    uniform operator, pytorch3d writes **-1** on the diagonal where ordito writes 0, so
    ``L_p3d == L_od - I``; the off-diagonals are bit-identical (**0.0**), which is what makes the
    diagonal claim a claim about the convention and not a tolerance. For the inverse-distance one,
    pytorch3d leaves the rows *unnormalized* -- it is ``1 / (||vi - vj|| + 1e-12)`` raw, the same
    formula and the same literal ``eps`` ordito's docstring quotes -- so dividing by the row sum
    is the transform, and the two then agree to 1.49e-08 including the diagonal, which is 0 on
    both sides.

    That second measurement is why there is no ``edge_weights=`` keyword to add here: pytorch3d's
    ``norm_laplacian`` *is* ``laplacian(equal_weight=False)``, and ``filter_taubin`` already takes
    it through ``laplacian_operator=``.

    On the open fixture pytorch3d's ``edges_packed`` is the **undirected** 1-ring, which is
    ordito's ``symmetric=True`` branch: equal there to **0.0** (uniform) and **1.2e-07**
    (inverse-distance), against **0.5 / 0.95** for the default directed operator, whose rim rows
    drop the neighbour each rim vertex only reaches backwards -- asserted, so the branch choice is
    pinned from both sides. On the closed fixture the two branches coincide and the default is
    the one compared.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    symmetric = not mesh_tm.is_watertight
    n_vertices = len(mesh_tm.vertices)
    mesh_p3d = trimesh_to_pytorch3d(mesh_tm)
    verts_p3d, edges_p3d = mesh_p3d.verts_packed(), mesh_p3d.edges_packed()
    assert verts_p3d is not None
    assert edges_p3d is not None
    uniform_p3d = p3d_ops.laplacian(verts_p3d, edges_p3d).to_dense().numpy()
    inverse_p3d = p3d_ops.norm_laplacian(verts_p3d, edges_p3d).to_dense().numpy()
    row_sums_p3d = inverse_p3d.sum(axis=1, keepdims=True)
    normalized_p3d = inverse_p3d / np.where(row_sums_p3d == 0.0, 1.0, row_sums_p3d)

    uniform_np = bsr_to_dense(
        od.laplacian.laplacian(
            mesh_wp.points, mesh_wp.indices, equal_weight=True, symmetric=symmetric
        ),
        n_vertices,
    )
    inverse_np = bsr_to_dense(
        od.laplacian.laplacian(
            mesh_wp.points, mesh_wp.indices, equal_weight=False, symmetric=symmetric
        ),
        n_vertices,
    )
    if symmetric:
        directed_np = bsr_to_dense(
            od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices, equal_weight=True), n_vertices
        )
        assert np.abs(directed_np - uniform_p3d - np.eye(n_vertices)).max() > 0.1

    assert np.array_equal(np.diag(uniform_p3d), np.full(n_vertices, -1.0, dtype=np.float32))
    assert np.array_equal(uniform_np, uniform_p3d + np.eye(n_vertices))
    assert float(np.abs(np.diag(inverse_p3d)).max()) == 0.0
    assert np.allclose(inverse_np, normalized_p3d, rtol=1e-5, atol=1e-7)


def _force_pattern_build(monkeypatch: pytest.MonkeyPatch, threshold: int) -> None:
    """Make every mesh take the directed pattern build (a huge ``threshold``) or the undirected."""
    monkeypatch.setattr(od.laplacian, "_UNDIRECTED_PATTERN_FROM_FACES", threshold)
    monkeypatch.setattr(od.laplacian, "_UNDIRECTED_PATTERN_FROM_FACES_CPU", threshold)


def _ring_mesh(shape: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(vertices, faces)`` whose vertices have the corners ``shape`` asks for."""
    rng = np.random.default_rng(29)
    vertices_np = rng.random((300, 3), dtype=np.float32)
    if shape == "hub":
        # One vertex past ``RING_LONG_CORNERS``: the whole mesh goes back to the keys.
        rim_np = np.arange(1, 101, dtype=np.int32)
        return vertices_np, np.stack([np.zeros_like(rim_np), rim_np, rim_np + 1], axis=1)
    # About eleven corners a vertex, on both sides of the twelve the registers hold, with degenerate
    # and repeated faces, edges on many faces, and vertices no face names.
    faces_np = rng.integers(0, 290, (1100, 3)).astype(np.int32)
    faces_np[:40, 1] = faces_np[:40, 0]
    return vertices_np, np.concatenate([faces_np, faces_np[:200]])


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64], ids=["float32", "float64"])
@pytest.mark.parametrize("mesh_name", [*MESHES, "soup", "hub"])
def test_operators_from_corner_rings_are_the_keys(
    mesh_name: str,
    dtype: type,
    device: str,
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the build from corner rings gives the sorted keys' matrix bit for bit.

    A CUDA device takes the rings from ``_CORNER_RINGS_FROM_FACES``, above every fixture here; the
    keys' build is what the oracle tests of this file compare. The launches say which build ran, so
    the comparison is not of one with itself, and that the soup reaches the long rows' pass.
    """
    if mesh_name in ("soup", "hub"):
        vertices_wp, faces_wp = numpy_to_warp(*_ring_mesh(mesh_name), device)
    else:
        mesh_wp = request.getfixturevalue(mesh_name)[1]
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    launched: list[str] = []
    launch = _launch.launch

    def recording(kernel: wp.Kernel, *args: Any, **kwargs: Any) -> Any:
        launched.append(kernel.key)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(_launch, "launch", recording)
    operators: dict[str, Callable[[], odt.BsrMatrix[Any]]] = {
        "cotmatrix": lambda: od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=dtype),
        "cotmatrix of float32 weights": lambda: od.laplacian.cotmatrix(
            vertices_wp,
            faces_wp,
            od.laplacian.cotmatrix_entries(vertices_wp, faces_wp),
            dtype=dtype,
        ),
        "directed": lambda: od.laplacian.laplacian(vertices_wp, faces_wp, dtype=dtype),
        "symmetric": lambda: od.laplacian.laplacian(
            vertices_wp, faces_wp, symmetric=True, dtype=dtype
        ),
        "inverse length": lambda: od.laplacian.laplacian(
            vertices_wp, faces_wp, equal_weight=False, dtype=dtype
        ),
        "directed inverse length": lambda: od.laplacian.laplacian(
            vertices_wp, faces_wp, equal_weight=False, symmetric=False, dtype=dtype
        ),
        "face weighted": lambda: od.laplacian.face_weighted_laplacian(
            vertices_wp, faces_wp, dtype=dtype
        ),
        "graph": lambda: od.laplacian.graph_laplacian(vertices_wp, faces_wp, dtype=dtype),
    }
    for name, build in operators.items():
        monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", 10**12)
        keys_wp = build()
        launched.clear()
        monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", 0)
        rings_wp = build()
        rows = [key for key in launched if key.startswith("ring_")]
        by_rings = wp.get_device(vertices_wp.device).is_cuda and mesh_name != "hub"
        assert bool(rows) == by_rings, name
        if mesh_name == "soup" and by_rings:
            assert any("long_rows" in key for key in rows)
        n_entries = keys_wp.nnz_sync()
        assert rings_wp.nnz_sync() == n_entries > 0
        assert np.array_equal(rings_wp.offsets.numpy(), keys_wp.offsets.numpy()), name
        for ring_array, key_array in (
            (rings_wp.columns, keys_wp.columns),
            (rings_wp.values, keys_wp.values),
        ):
            ring_np, key_np = ring_array.numpy()[:n_entries], key_array.numpy()[:n_entries]
            assert np.array_equal(ring_np, key_np, equal_nan=ring_np.dtype.kind == "f"), name


@pytest.mark.parametrize("scrambled", [False, True])
def test_the_directed_umbrella_of_a_scrambled_mesh_keeps_the_keys(
    scrambled: bool, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: which build a mesh past the cache takes is no other library's.

    A mesh whose faces come in no vertex order goes back to the keys, one in order does not, and
    the matrix is the same. The cache bound is forced low, at a size with faces enough to sample.
    """
    vertices_wp, faces_wp = od.creation.grid(count=(300, 300), device=device)
    if scrambled:
        rng = np.random.default_rng(31)
        order_np = rng.permutation(vertices_wp.size).astype(np.int32)
        faces_np = order_np[faces_wp.numpy().reshape(-1, 3)][rng.permutation(faces_wp.size // 3)]
        vertices_np = np.empty((vertices_wp.size, 3), np.float32)
        vertices_np[order_np] = vertices_wp.numpy()
        vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    keyed = od.laplacian.laplacian(
        vertices_wp,
        faces_wp,
        pattern=od.laplacian.mesh_operator_pattern(
            faces_wp, vertices_wp.size, operator="laplacian_directed"
        ),
    )
    launched: list[str] = []
    launch = _launch.launch

    def recording(kernel: wp.Kernel, *args: Any, **kwargs: Any) -> Any:
        launched.append(kernel.key)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(_launch, "launch", recording)
    monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", 0)
    monkeypatch.setattr(od.laplacian, "_RINGS_IN_CACHE", 0)
    result_wp = od.laplacian.laplacian(vertices_wp, faces_wp)
    by_rings = any(key.startswith("ring_umbrella_rows") for key in launched)
    assert by_rings == (wp.get_device(device).is_cuda and not scrambled)
    n_entries = result_wp.nnz_sync()
    assert n_entries == keyed.nnz_sync()
    assert np.array_equal(result_wp.columns.numpy()[:n_entries], keyed.columns.numpy()[:n_entries])
    assert np.array_equal(result_wp.values.numpy()[:n_entries], keyed.values.numpy()[:n_entries])


@pytest.mark.parametrize("shape", ["sphere", "hub"])
@pytest.mark.parametrize(
    "operator",
    [
        "cotmatrix",
        "connection_laplacian",
        "graph_laplacian",
        "laplacian_uniform",
        "laplacian_inverse",
    ],
)
def test_mesh_operator_pattern_builds_agree(
    operator: str, shape: str, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """
    Ordito against ordito: the directed and undirected pattern builds give the same matrix.

    ``_mesh_operator_pattern`` switches builds at ``_UNDIRECTED_PATTERN_FROM_FACES`` and every
    fixture here sits below it, so the threshold is forced each way. ``test_cotmatrix`` carries the
    igl oracle for the directed build; this pins the other to it bit for bit -- offsets, columns
    and values -- with the large meshes' counting sort of the keys and without. The hub is on more
    edges than a row orders in place, so its lower half takes the second sort. The mesh carries an
    unreferenced vertex and a degenerate face -- whose self-edge the symmetric ``laplacian`` keeps
    as a diagonal entry, which the undirected build flags rather than sorts -- except for the
    connection Laplacian, which requires an edge-manifold mesh.
    """
    sphere = tm.creation.icosphere(3)
    vertices_np, faces_np = sphere.vertices, sphere.faces
    if shape == "hub":
        # A cone whose apex is the last vertex, so the higher end of every spoke.
        rim_np = np.arange(300)
        angles_np = rim_np * (2.0 * np.pi / 300)
        rim_points_np = np.stack([np.cos(angles_np), np.sin(angles_np), 0.0 * angles_np], axis=1)
        vertices_np = np.vstack([rim_points_np, [[0.0, 0.0, 1.0]]])
        faces_np = np.stack([np.full(300, 300), rim_np, np.roll(rim_np, -1)], axis=1)
    if operator != "connection_laplacian":
        vertices_np = np.vstack([vertices_np, [[3.0, 3.0, 3.0]]])
        faces_np = np.vstack([faces_np, [[0, 0, 1]]])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    builds = {
        "laplacian_uniform": lambda v, f: od.laplacian.laplacian(v, f, symmetric=True),
        "laplacian_inverse": lambda v, f: od.laplacian.laplacian(v, f, equal_weight=False),
    }
    build = builds.get(operator) or getattr(od.laplacian, operator)
    arrays = []
    for threshold, buckets_from in ((10**12, 10**12), (10**12, 0), (0, 10**12), (0, 0)):
        _force_pattern_build(monkeypatch, threshold)
        monkeypatch.setattr(_common, "EDGE_BUCKETS_FROM_HALFEDGES", buckets_from)
        matrix = build(vertices_wp, faces_wp)
        n_entries = matrix.nnz_sync()
        arrays.append(
            (
                matrix.offsets.numpy(),
                matrix.columns.numpy()[:n_entries],
                matrix.values.numpy()[:n_entries],
            )
        )
    directed = arrays[0]
    assert directed[0][-1] > vertices_np.shape[0]  # a real pattern, not an empty one
    for other in arrays[1:]:
        for directed_np, other_np in zip(directed, other, strict=True):
            assert np.array_equal(directed_np, other_np)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "torus_irregular_holes", "soup", "hub"])
def test_mesh_operator_pattern_from_corner_rings_serves_its_operators(
    mesh_name: str, device: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: every reader of a pattern gets the same from the rings' as the keys'.

    The rings' pattern has no keys: an entry's contributors end where the next entry's start. The
    readers are the row kernels of the operators, the rim test of the least squares conformal energy
    and the edge multiplicities of the heat method's time step; the keys' pattern is what the oracle
    tests of each compare.
    """
    if mesh_name in ("soup", "hub"):
        vertices_wp, faces_wp = numpy_to_warp(*_ring_mesh(mesh_name), device)
    else:
        mesh_wp = request.getfixturevalue(mesh_name)[1]
        vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices_wp.size
    by_rings = wp.get_device(vertices_wp.device).is_cuda and mesh_name != "hub"

    def read(
        operator: Literal["cotmatrix", "laplacian_symmetric", "laplacian_directed"],
    ) -> list[np.ndarray]:
        pattern = od.laplacian.mesh_operator_pattern(faces_wp, n_vertices, operator=operator)
        matrices: list[odt.BsrMatrix[Any]]
        if operator == "laplacian_directed":
            matrices = [od.laplacian.laplacian(vertices_wp, faces_wp, pattern=pattern)]
        elif operator == "laplacian_symmetric":
            matrices = [
                od.laplacian.laplacian(vertices_wp, faces_wp, equal_weight=False, pattern=pattern)
            ]
        else:
            matrices = [
                od.laplacian.cotmatrix(vertices_wp, faces_wp, pattern=pattern),
                od.energies.lscm_hessian(vertices_wp, faces_wp, pattern=pattern),
            ]
            if mesh_name == "sphere_irregular":
                matrices.append(
                    od.laplacian.connection_laplacian(vertices_wp, faces_wp, pattern=pattern)
                )
        arrays = [np.array([pattern.keys is None])]
        for matrix in matrices:
            n_entries = matrix.nnz_sync()
            arrays += [
                matrix.offsets.numpy(),
                matrix.columns.numpy()[:n_entries],
                matrix.values.numpy()[:n_entries],
            ]
        if operator == "cotmatrix":
            sums = od.heat._edge_length_sums(  # pyright: ignore[reportPrivateUsage]
                vertices_wp, pattern, "face_edges"
            )
            arrays.append(sums.numpy())
        return arrays

    for operator in ("cotmatrix", "laplacian_symmetric", "laplacian_directed"):
        monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", 10**12)
        keyed = read(operator)
        monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", 0)
        ringed = read(operator)
        assert not keyed[0][0]
        assert ringed[0][0] == by_rings
        assert keyed[1][-1] > n_vertices // 2  # a real pattern, not an empty one
        for keyed_np, ringed_np in zip(keyed[1:], ringed[1:], strict=True):
            assert np.array_equal(ringed_np, keyed_np, equal_nan=ringed_np.dtype.kind == "f")


@pytest.mark.parametrize(
    "operator", ["cotmatrix", "connection_laplacian", "laplacian_symmetric", "laplacian_directed"]
)
def test_mesh_operator_pattern_reused_matches_a_fresh_build(
    operator: Literal[
        "cotmatrix", "connection_laplacian", "laplacian_symmetric", "laplacian_directed"
    ],
    device: str,
) -> None:
    """
    Ordito against ordito: an operator over a reused pattern equals one that builds its own.

    The pattern is built once on the faces and handed over with *moved* vertices, the use it
    exists for (a smoothing flow re-linearising on the moving surface). ``test_cotmatrix`` and the
    ``laplacian`` tests carry the oracles for the fresh build; this pins the reused one to it bit
    for bit, and checks the two share the pattern's storage rather than copying it.
    """
    sphere = tm.creation.icosphere(3)
    rng = np.random.default_rng(26)
    vertices_np = sphere.vertices * (1.0 + 0.1 * rng.standard_normal((len(sphere.vertices), 1)))
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, sphere.faces, device)
    kind = "cotmatrix" if operator == "connection_laplacian" else operator
    builds = {
        "cotmatrix": od.laplacian.cotmatrix,
        "connection_laplacian": od.laplacian.connection_laplacian,
        "laplacian_symmetric": lambda v, f, **kw: od.laplacian.laplacian(
            v, f, equal_weight=False, **kw
        ),
        "laplacian_directed": lambda v, f, **kw: od.laplacian.laplacian(v, f, **kw),
    }
    build = builds[operator]
    pattern = od.laplacian.mesh_operator_pattern(faces_wp, len(vertices_np), operator=kind)
    reused = build(vertices_wp, faces_wp, pattern=pattern)
    fresh = build(vertices_wp, faces_wp)
    n_entries = fresh.nnz_sync()
    assert n_entries > len(vertices_np)  # a real pattern, not an empty one
    assert reused.nnz_sync() == n_entries
    assert reused.offsets is pattern.offsets
    assert np.array_equal(reused.offsets.numpy(), fresh.offsets.numpy())
    assert np.array_equal(reused.columns.numpy()[:n_entries], fresh.columns.numpy()[:n_entries])
    assert np.array_equal(reused.values.numpy()[:n_entries], fresh.values.numpy()[:n_entries])


def test_mesh_operator_pattern_rejects_a_mismatch(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    A pattern built for another operator, adjacency or vertex count raises rather than being read.

    Not a library comparison: no reference exposes a reusable operator pattern. Each misuse would
    otherwise index a pattern whose rows mean something else and return a wrong matrix silently.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    n = len(mesh_tm.vertices)
    directed = od.laplacian.mesh_operator_pattern(faces, n, operator="laplacian_directed")
    cot = od.laplacian.mesh_operator_pattern(faces, n)
    with pytest.raises(ValueError, match="operator='laplacian_directed'"):
        od.laplacian.cotmatrix(vertices, faces, pattern=directed)
    with pytest.raises(ValueError, match="operator='laplacian_directed'"):
        od.laplacian.connection_laplacian(vertices, faces, pattern=directed)
    with pytest.raises(ValueError, match="operator='cotmatrix'"):
        od.laplacian.laplacian(vertices, faces, equal_weight=False, pattern=cot)
    with pytest.raises(ValueError, match="operator='laplacian_directed'"):
        od.laplacian.laplacian(vertices, faces, symmetric=True, pattern=directed)
    od.laplacian.laplacian(vertices, faces, pattern=directed)  # the matching adjacency is accepted
    larger = od.laplacian.mesh_operator_pattern(faces, n + 1)
    with pytest.raises(ValueError, match=f"over {n + 1} vertices"):
        od.laplacian.cotmatrix(vertices, faces, pattern=larger)
    edges, _ = od.edges.edges_unique(faces, n_vertices=n)
    with pytest.raises(ValueError, match="edges or pattern"):
        od.laplacian.laplacian(vertices, faces, equal_weight=False, edges=edges, pattern=cot)
    with pytest.raises(ValueError, match="operator must be one of"):
        od.laplacian.mesh_operator_pattern(
            faces,
            n,
            operator="graph",  # pyright: ignore[reportArgumentType]  # the off-menu value under test
        )


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64], ids=["f32", "f64"])
@pytest.mark.parametrize("intrinsic", [False, True], ids=["extrinsic", "intrinsic"])
@pytest.mark.parametrize("threshold", [10**12, 0], ids=["directed", "undirected"])
def test_cotmatrix_entries_and_pattern(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
    dtype: type,
    intrinsic: bool,
    threshold: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Ordito against ordito: the pair equals ``cotmatrix_entries`` and ``mesh_operator_pattern``.

    The two separate calls carry their own oracles (``test_cotmatrix_entries``,
    ``test_cotmatrix_entries_intrinsic``, ``test_cotmatrix``); this pins the fused build, which
    writes the weights in the pattern's key pass below ``_UNDIRECTED_PATTERN_FROM_FACES`` and in a
    pass of their own above it (both forced), to them bit for bit.
    """
    _force_pattern_build(monkeypatch, threshold)
    mesh_tm, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    lengths = od.edges.face_edge_lengths(vertices, faces) if intrinsic else None
    cot_entries, pattern = od.laplacian.cotmatrix_entries_and_pattern(
        vertices, faces, dtype, edge_lengths=lengths
    )
    if lengths is None:
        separate = od.laplacian.cotmatrix_entries(vertices, faces, dtype=dtype)
    else:
        separate = od.laplacian.cotmatrix_entries_intrinsic(lengths, dtype=dtype)
    alone = od.laplacian.mesh_operator_pattern(faces, len(mesh_tm.vertices))
    assert cot_entries.dtype == dtype
    assert np.ptp(separate.numpy()) > 1e-3
    assert np.array_equal(cot_entries.numpy(), separate.numpy())
    assert pattern.operator == alone.operator
    assert pattern.n_keys == alone.n_keys
    n_entries = int(alone.offsets.numpy()[-1])
    assert n_entries > len(mesh_tm.vertices)
    assert np.array_equal(pattern.offsets.numpy(), alone.offsets.numpy())
    assert np.array_equal(pattern.columns.numpy()[:n_entries], alone.columns.numpy()[:n_entries])


# -----------------------------------------------------------------------------------------
# robust_laplacian (libigl reference)
#
# test_cotmatrix_entries_are_zero_for_a_zero_area_face is here rather than with cotmatrix_entries:
# its subject is the degeneracy that motivates this path, not the entry formula.
# -----------------------------------------------------------------------------------------


def test_robust_laplacian_keeps_couplings_the_plain_one_drops(
    sliver_patch: tuple[np.ndarray, np.ndarray, wp.array[wp.vec3], wp.array[wp.int32]],
) -> None:
    """
    Mollification's purpose, on a mesh with a collinear triangle, which has no cotangents.

    Both operators are *finite* -- the cotangent table refuses to divide by a zero area, so a
    degenerate face contributes nothing rather than an infinity. Contributing nothing is the only
    finite choice available (a zero-area triangle's angles are 0 or pi), but it is not free: that
    face's edge couplings vanish from the operator, which is what mollification exists to avoid.
    Here vertices 0 and 1 share an edge of the degenerate face and end up **uncoupled** in the
    plain operator while the mollified one couples them.
    """
    vertices_np, _, vertices_wp, faces_wp = sliver_patch
    n_vertices = len(vertices_np)
    plain = bsr_to_dense(od.laplacian.cotmatrix(vertices_wp, faces_wp), n_vertices)
    # A mollified degenerate face is the needle whose weights its float32 lengths cannot fix.
    with pytest.warns(UserWarning, match="robust_laplacian:"):
        robust_operator = od.laplacian.robust_laplacian(
            vertices_wp, faces_wp, use_intrinsic_delaunay=False
        )
    robust = bsr_to_dense(robust_operator, n_vertices)

    assert np.isfinite(plain).all()
    assert np.isfinite(robust).all()

    # The coupling the degenerate face should have provided.
    assert plain[0, 1] == 0.0
    assert robust[0, 1] != 0.0
    off_diagonal = ~np.eye(n_vertices, dtype=bool)
    assert (np.abs(plain[off_diagonal]) > 0).sum() < (np.abs(robust[off_diagonal]) > 0).sum()


def test_robust_laplacian_barely_perturbs_the_rows_it_did_not_need_to(
    sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh], device: str
) -> None:
    """
    Ordito against ordito: the price mollification charges the *undegenerate* part of the mesh.

    ``cotmatrix`` carries the oracle here -- it is what
    ``test_cotmatrix`` pins against ``igl.cotmatrix`` -- and this bounds how far
    ``robust_laplacian`` may drift from it on the rows that no degenerate face touches.

    ``delta`` is one **global** constant added to every edge length, so ``TOLERANCE_MOLLIFY`` buys
    a finite cotangent on the bad face by perturbing the whole mesh, and the size of that
    perturbation is what bounds the constant from *above*. Without this the constant is guarded on
    one side only: raising it 1000x (to ``1e-2``) leaves the whole of ``test_laplacian``,
    ``test_heat`` and ``test_remesh`` green, because every other fixture in those files is clean
    enough that ``delta`` comes out zero and the constant is never exercised at all.

    The rows priced are those of vertices outside every face of the moved apex: the collapse also
    leaves two of the apex's other faces nearly degenerate (corners of 177 and 168 degrees), whose
    cotangents mollification rightly moves a lot. The deviation is linear in epsilon -- 3.25 * eps
    on ``sphere_well_shaped`` (0.66 * eps on a regular icosphere, whose edges are all near the mean
    length that ``delta`` is a multiple of) -- so ``1e-4`` sits 3.1x above the shipped value's
    measured 3.26e-05 and is crossed once epsilon reaches ~3.1e-5. On ``sphere_irregular`` the rows
    also carry the ``float32``-length premise of ``_INTRINSIC_MESHES``. The companion lower bound is
    ``test_robust_laplacian_keeps_couplings_the_plain_one_drops``, which fails if the constant is
    *lowered* until ``delta`` no longer survives float32 storage.
    """
    mesh_tm, _ = sphere_well_shaped
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64).copy()
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int32)
    # Collapse face 0 exactly, by snapping its apex onto the midpoint of its own opposite edge.
    apex_a, apex_b, apex_c = (int(index) for index in faces_np[0])
    vertices_np[apex_c] = 0.5 * (vertices_np[apex_a] + vertices_np[apex_b])
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np.reshape(-1), device)
    n_vertices = len(vertices_np)

    _lengths, delta = od.laplacian.mollify_intrinsic(vertices_wp, faces_wp)
    # Non-vacuity: if the collapse did not actually break the inequality there is nothing to price.
    assert delta > 0.0

    plain = bsr_to_dense(od.laplacian.cotmatrix(vertices_wp, faces_wp), n_vertices)
    # A mollified degenerate face is the needle whose weights its float32 lengths cannot fix.
    with pytest.warns(UserWarning, match="robust_laplacian:"):
        robust_operator = od.laplacian.robust_laplacian(
            vertices_wp, faces_wp, use_intrinsic_delaunay=False
        )
    robust = bsr_to_dense(robust_operator, n_vertices)
    clean = np.setdiff1d(np.arange(n_vertices), np.unique(faces_np[(faces_np == apex_c).any(1)]))
    block = np.ix_(clean, clean)
    scale = np.abs(plain[block]).max()
    assert scale > 0.0

    deviation = np.abs(robust[block] - plain[block]).max() / scale
    assert deviation < 1e-4


def test_cotmatrix_entries_are_zero_for_a_zero_area_face(device: str) -> None:
    """
    A collinear triangle yields zero weights, not infinities.

    Regression guard for the division in ``cot_entries_from_l2``: its denominator is
    ``4 * doublearea``, and ``doublearea_from_lengths`` deliberately reports ``0.0`` for a
    degenerate triangle, so an unguarded divide sends the whole assembled operator -- and any
    solve against it -- to NaN off a single bad face.
    """
    collinear_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array(np.array([0, 1, 2], dtype=np.int32), dtype=wp.int32, device=device)

    entries_wp = od.laplacian.cotmatrix_entries(collinear_wp, faces_wp)
    assert np.array_equal(entries_wp.numpy(), np.zeros((1, 3), dtype=np.float32))
    assert np.isfinite(bsr_to_dense(od.laplacian.cotmatrix(collinear_wp, faces_wp), 3)).all()


@pytest.mark.parity(
    "mollify_intrinsic",
    "igl",
    benchmarked=False,
    reason="libigl binds no mollification: igl.cotmatrix_intrinsic takes the length table as "
    "given, so there is nothing on its side to time. What it can still check is the table "
    "mollify_intrinsic emits -- delta is asserted zero on these clean fixtures, and igl's "
    "intrinsic assembly over those lengths then confirms they are the plain edge lengths.",
)
# An intrinsic, length-based assembly -- see ``_INTRINSIC_MESHES``.
@pytest.mark.parametrize("mesh_name", _INTRINSIC_MESHES)
def test_robust_laplacian_matches_igl_intrinsic_assembly(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: the intrinsic assembly against ``igl.cotmatrix_intrinsic`` on identical lengths.

    ``delta == 0.0`` is asserted first, which is what makes this a comparison of the *assembly*
    alone: on a clean mesh mollification is the identity, so both sides see the same length
    table and any difference is in how the entries are placed.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    lengths_wp, delta = od.laplacian.mollify_intrinsic(mesh_wp.points, mesh_wp.indices)
    assert delta == 0.0  # these fixtures are clean, so the comparison is against the plain lengths

    # igl takes the same (n_faces, 3) opposite-edge-length table, which pins the column order.
    laplacian_igl = igl.cotmatrix_intrinsic(
        np.ascontiguousarray(lengths_wp.numpy(), dtype=np.float64), faces_igl(mesh_tm)
    )
    entries_wp = od.laplacian.cotmatrix_entries_intrinsic(lengths_wp)
    laplacian_wp = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, cot_entries=entries_wp)

    dense_igl = np.asarray(laplacian_igl.todense())
    assert np.allclose(
        bsr_to_dense(laplacian_wp, len(mesh_tm.vertices)), dense_igl, rtol=1e-5, atol=1e-5
    )


# An intrinsic, length-based assembly -- see ``_INTRINSIC_MESHES``.
@pytest.mark.parametrize("mesh_name", [*_INTRINSIC_MESHES, "torus_well_shaped"])
@pytest.mark.parity("robust_laplacian", "igl")
def test_robust_laplacian_matches_igl_intrinsic_delaunay(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A against ``igl.intrinsic_delaunay_cotmatrix`` -- the strongest oracle in this module.

    It pins the flip's new-edge-length formula and its winding bookkeeping at once, and it can
    be elementwise because the intrinsic Delaunay triangulation is *unique*: the two
    implementations need not perform the same flips in the same order to agree on the matrix.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = len(mesh_tm.vertices)

    laplacian_igl, _, _ = igl.intrinsic_delaunay_cotmatrix(*mesh_igl(mesh_tm))
    laplacian_wp = od.laplacian.robust_laplacian(mesh_wp.points, mesh_wp.indices)
    assert np.allclose(
        bsr_to_dense(laplacian_wp, n_vertices),
        np.asarray(laplacian_igl.todense()),
        rtol=1e-5,
        atol=1e-5,
    )


# -----------------------------------------------------------------------------------------
# mollify_intrinsic
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mesh_name", "use_intrinsic_delaunay", "warns"),
    [
        ("sphere_irregular", False, True),
        ("sphere_irregular", True, False),
        ("saddle_graded", False, False),
        ("sphere_well_shaped", False, False),
    ],
)
def test_robust_laplacian_warns_where_lengths_do_not_determine_it(
    request: pytest.FixtureRequest, mesh_name: str, use_intrinsic_delaunay: bool, warns: bool
) -> None:
    """
    Not a library comparison: the warning fires where rounding the ``float32`` lengths moves rows.

    Without the Delaunay flips the operator is ``cotmatrix``'s triangulation, so the movement is
    measurable directly, against ``cotmatrix`` from positions in ``float64``: 5.6e-5 of a row's
    scale on ``sphere_irregular`` (the warning's bound reads 3.9e-4, over its 1e-4 limit), 8.2e-8 on
    ``saddle_graded`` and 1.9e-7 on ``sphere_well_shaped`` (bounds 5.4e-7 and 1e-6). With the flips
    ``sphere_irregular``'s needles are gone and the bound reads 9.5e-6: silent.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        operator = od.laplacian.robust_laplacian(
            mesh_wp.points,
            mesh_wp.indices,
            dtype=wp.float64,
            use_intrinsic_delaunay=use_intrinsic_delaunay,
        )
    messages = [str(w.message) for w in caught if "robust_laplacian:" in str(w.message)]
    assert len(messages) == int(warns)
    if use_intrinsic_delaunay:
        return
    reference = bsr_to_csr(
        od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices, dtype=wp.float64)
    )
    moved = abs(bsr_to_csr(operator) - reference).tocsr()
    row_scale = np.asarray(abs(reference).sum(axis=1)).ravel()
    movement = (np.asarray(moved.max(axis=1).todense()).ravel() / row_scale).max()
    assert movement > 1e-5 if warns else movement < 1e-6


@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "saddle_graded", "torus_irregular_holes"]
)
def test_robust_laplacian_rounding_filter_keeps_every_row_near_the_limit(
    request: pytest.FixtureRequest, mesh_name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Not a library comparison: the ``float32`` row filter is ordito's own shortcut.

    ``kernels/laplacian.flag_rounding_rows`` leaves a row unflagged only when its ``float32``
    sensitivity proves every term under the warning limit, so the ``float64`` pass may skip it.
    Every unflagged row's full ``float64`` ratio must then sit under the limit -- here under a
    quarter of it, the margin the filter claims -- and on these needle fixtures the filter must
    flag some rows and leave others. A filter whose bound were too small would leave a row at the
    limit unflagged and fail the first assert. The filtered call must also give the unfiltered one's
    operator and warning, bit for bit, and so must a large mesh's, whose rows CUDA forms from its
    corners with the check in a launch of its own.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    n_vertices = vertices.size
    lengths, _ = od.laplacian.mollify_intrinsic(vertices, faces)
    limit = od.laplacian._INTRINSIC_ROUNDING_LIMIT  # pyright: ignore[reportPrivateUsage]
    flags = wp.zeros(n_vertices, dtype=wp.int32, device=vertices.device)
    wp.launch(
        kernel_laplacian.flag_rounding_rows,
        dim=faces.size // 3,
        inputs=[faces, lengths, wp.float32(limit)],
        outputs=[flags, warp_empty(0, wp.int32, vertices.device)],
        device=vertices.device,
    )
    flagged = flags.numpy() != 0
    with od.config.deterministic(False):
        rows = od.laplacian._intrinsic_rounding_rows(  # pyright: ignore[reportPrivateUsage]
            n_vertices, faces, lengths
        )
    assert rows.out is not None
    rows_np = rows.out.numpy()
    weighted = rows_np[:, 1] > 0.0
    ratio = np.where(weighted, rows_np[:, 0] / np.where(weighted, rows_np[:, 1], 1.0), 0.0)
    assert 0 < int(flagged.sum()) < int(weighted.sum())
    assert ratio[~flagged].max() < 0.25 * limit
    results = []
    for threshold, rings_from in ((0, 10**12), (10**12, 10**12), (0, 0)):
        monkeypatch.setattr(od.laplacian, "_ROUNDING_FILTER_FROM_FACES", threshold)
        monkeypatch.setattr(od.laplacian, "_CORNER_RINGS_FROM_FACES", rings_from)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            matrix = od.laplacian.robust_laplacian(vertices, faces, use_intrinsic_delaunay=False)
        n_entries = matrix.nnz_sync()
        results.append(
            (
                matrix.values.numpy()[:n_entries].tobytes(),
                [str(w.message) for w in caught if "robust_laplacian:" in str(w.message)],
            )
        )
    assert results[0] == results[1] == results[2]


def test_robust_laplacian_warning_repeats_run_to_run(
    sphere_irregular: tuple[object, wp.Mesh],
) -> None:
    """
    Ordito against ordito: under the deterministic setting the rounding check repeats bit for bit.

    ``sphere_irregular`` without the Delaunay flips warns, its bound at 3.9e-4 of a row's scale.
    Summed by ``float64`` atomics in arrival order, the largest ratio took two distinct values in
    50 CUDA calls; the fixed-point rows (whose words the ratio is read from) give one, and so one
    warning text, on every call.
    """
    _, mesh_wp = sphere_irregular
    lengths, _ = od.laplacian.mollify_intrinsic(mesh_wp.points, mesh_wp.indices)
    sums: set[bytes] = set()
    for _ in range(50):
        rows = od.laplacian._intrinsic_rounding_rows(  # pyright: ignore[reportPrivateUsage]
            mesh_wp.points.size, mesh_wp.indices, lengths
        )
        assert rows.words is not None
        sums.add(rows.words.numpy().tobytes())
    assert len(sums) == 1
    messages: set[str] = set()
    for _ in range(3):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            od.laplacian.robust_laplacian(
                mesh_wp.points, mesh_wp.indices, use_intrinsic_delaunay=False
            )
        messages.update(str(w.message) for w in caught if "robust_laplacian:" in str(w.message))
    assert len(messages) == 1


def test_robust_laplacian_hints_change_no_answer(
    sphere_well_shaped: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``pattern=`` and ``mates=`` only spare work.

    Without the flips the cotmatrix pattern of the input faces must assemble the same operator,
    and with them the mates must seed the same flips; a pattern beside the flips is refused, since
    they change the edges the operator sums over. On the well-shaped sphere, whose lengths
    determine the operator, so no rounding warning fires.
    """
    _mesh_tm, mesh_wp = sphere_well_shaped
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    mesh = od.Trimesh(vertices_wp, faces_wp)

    robust = od.laplacian.robust_laplacian
    for plain_bsr, given_bsr in (
        (
            robust(vertices_wp, faces_wp, use_intrinsic_delaunay=False),
            robust(
                vertices_wp,
                faces_wp,
                use_intrinsic_delaunay=False,
                pattern=mesh.mesh_operator_pattern,
            ),
        ),
        (robust(vertices_wp, faces_wp), robust(vertices_wp, faces_wp, mates=mesh.halfedge_mates)),
    ):
        n_stored = int(plain_bsr.offsets.numpy()[-1])
        assert np.array_equal(given_bsr.offsets.numpy(), plain_bsr.offsets.numpy())
        for given_wp, plain_wp in (
            (given_bsr.columns, plain_bsr.columns),
            (given_bsr.values, plain_bsr.values),
        ):
            assert np.array_equal(given_wp.numpy()[:n_stored], plain_wp.numpy()[:n_stored])

    with pytest.raises(ValueError, match="use_intrinsic_delaunay=False"):
        od.laplacian.robust_laplacian(vertices_wp, faces_wp, pattern=mesh.mesh_operator_pattern)


def test_mollify_intrinsic_is_a_no_op_on_a_clean_mesh(
    sphere_irregular: tuple[object, wp.Mesh],
) -> None:
    _, mesh_wp = sphere_irregular
    original = od.edges.face_edge_lengths(mesh_wp.points, mesh_wp.indices)
    mollified, delta = od.laplacian.mollify_intrinsic(mesh_wp.points, mesh_wp.indices)

    assert delta == 0.0
    assert np.array_equal(mollified.numpy(), original.numpy())


def test_mollify_intrinsic_restores_the_triangle_inequality(
    sliver_patch: tuple[np.ndarray, np.ndarray, wp.array[wp.vec3], wp.array[wp.int32]],
) -> None:
    _, _, vertices_wp, faces_wp = sliver_patch
    original = od.edges.face_edge_lengths(vertices_wp, faces_wp).numpy()
    mollified, delta = od.laplacian.mollify_intrinsic(vertices_wp, faces_wp)

    assert delta > 0.0

    # Every mollified triangle satisfies the inequality strictly; at least one original did not.
    def worst_slack(lengths: np.ndarray) -> np.ndarray:
        a, b, c = lengths[:, 0], lengths[:, 1], lengths[:, 2]
        return np.minimum(np.minimum(a + b - c, b + c - a), c + a - b)

    assert worst_slack(original).min() <= 0.0
    # Against the *documented* margin, not merely against zero. ``> 0.0`` alone passes for any
    # positive ``delta`` and so cannot tell a correct mollification from one that adds half of what
    # the inequality needs -- which is exactly the defect this assert was rewritten to catch.
    # ``mollify_intrinsic`` promises ``epsilon * mean_edge_length``; the slack it delivers is
    # ``delta`` above the original's, and the float32 sum of two lengths of ~1 with a ~1e-5 delta
    # is what sets the 5 % slop.
    #
    # That slop is also what makes this the *lower* guard on ``TOLERANCE_MOLLIFY``: at 1e-6 the
    # constant is only ~13 ULP of the mean edge, so rounding the stored sum eats far more than 5 %
    # of it and this assert fails -- which is the float32 floor
    # ``kernels/laplacian.face_edge_lengths_and_margin`` documents, caught rather than reasoned
    # about.
    margin = TOLERANCE_MOLLIFY * float(original.mean())
    assert worst_slack(mollified.numpy()).min() >= margin * (1.0 - 5e-2)
    # One global constant, added to every length: that is what keeps the operator symmetric. The
    # tolerance is loose because ``delta`` here is ~1e-5 against lengths of ~1, so the sum lands at
    # the edge of float32's resolution.
    assert np.allclose(mollified.numpy() - original, delta, rtol=5e-2, atol=1e-9)


# -----------------------------------------------------------------------------------------
# connection_laplacian
# -----------------------------------------------------------------------------------------


# --- connection_laplacian / laplacian_entries -------------------------------------------


def _sparse_blocks_2x2(matrix: odt.BsrMatrix[wp.mat22d], n_vertices: int) -> sp.bsr_matrix:
    """
    Read a ``(n, n)`` matrix of ``mat22d`` blocks as a scipy ``(2n, 2n)`` block-sparse matrix.

    [`tests.conversions.bsr_to_csr`][] reads one scalar per entry and so cannot read a blocked
    matrix; the row offsets are the only safe way in (``values`` is allocated at the triplet
    count), and the entry count is ``offsets[n]``.
    """
    offsets = matrix.offsets.numpy()[: n_vertices + 1]
    return sp.bsr_matrix(
        (matrix.values.numpy()[: offsets[-1]], matrix.columns.numpy()[: offsets[-1]], offsets),
        shape=(2 * n_vertices, 2 * n_vertices),
    )


def _connection_complex(matrix: odt.BsrMatrix[wp.mat22d], n_vertices: int) -> sp.csr_matrix:
    """
    Fold the ``2 x 2`` real blocks into one complex matrix, the form potpourri3d returns.

    Each block is a rotation-scale, i.e. ``[[a, -b], [b, a]]``, which is complex multiplication by
    ``a + ib``. That is asserted rather than assumed by the caller, since the fold is only valid in
    that form.
    """
    nnz = matrix.nnz_sync()
    offsets = matrix.offsets.numpy()[: n_vertices + 1]
    values = matrix.values.numpy()[:nnz]
    entries = values[:, 0, 0] + 1j * values[:, 1, 0]
    return sp.csr_matrix(
        (entries, matrix.columns.numpy()[:nnz], offsets), shape=(n_vertices, n_vertices)
    )


# ``cave_cube`` and ``half_torus`` cannot be used here, for the reason recorded at the top of
# ``tests/test_tangent_space.py``: every face of a diagonal-split quad grid carries an edge whose
# two opposite angles are right angles, so that edge's cotangent weight is exactly zero and its
# phase is erased from the operator -- a limit of the oracle, not of the computation.
@pytest.mark.parity(
    "connection_laplacian",
    "potpourri3d",
    benchmarked=False,
    reason="the operator is only reachable through MeshVectorHeatSolver, whose construction builds "
    "a halfedge mesh, tangent frames and a factorization before get_connection_laplacian returns a "
    "cached matrix -- so a row would price that build rather than the assembly, exactly as in the "
    "halfedge_transport_angles claim. The operator itself is what is comparable.",
)
@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_connection_laplacian_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: the same operator, entry for entry, in the same tangent-frame gauge.

    ordito stores real ``2 x 2`` rotation-scale blocks where potpourri3d stores complex scalars, and
    ``_connection_complex`` reads each block as the complex number it multiplies by (the form
    asserted exactly: ``v01 == -v10`` and ``v00 == v11`` to ``0.0``). A connection Laplacian is
    defined only up to a reference direction per vertex, and ordito takes geometry-central's (see
    ``tests/test_tangent_space.py::test_vertex_tangent_frames_match_potpourri3d``), so the entries
    themselves compare: measured worst ``|L_wp - L_pp|`` of 1.2e-4 on entries up to 279
    (``sphere_irregular``) and 3.6e-3 up to 4 973 (``saddle_graded``), float32 relative, held to
    ``1e-5`` relative plus ``1e-5``. Mutation probe: the conjugate operator, every transport angle
    negated, is 253 and 39 off.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])

    matrix = od.laplacian.connection_laplacian(mesh_wp.points, mesh_wp.indices)
    blocks = matrix.values.numpy()[: matrix.nnz_sync()]
    # The fold below is only valid for a rotation-scale block; pin that rather than trusting it.
    assert np.array_equal(blocks[:, 0, 1], -blocks[:, 1, 0])
    assert np.array_equal(blocks[:, 0, 0], blocks[:, 1, 1])
    connection_wp = _connection_complex(matrix, n_vertices)

    connection_pp = sp.csr_matrix(
        pp3d.MeshVectorHeatSolver(
            np.ascontiguousarray(mesh_tm.vertices, dtype=np.float64),
            np.ascontiguousarray(mesh_tm.faces, dtype=np.int32),
            use_intrinsic_delaunay=False,
        ).get_connection_laplacian()
    )

    # Non-vacuity: a comparison of two all-zero operators would pass everything below.
    assert abs(connection_pp).max() > 1e-3
    assert abs(connection_wp - connection_wp.conj().T).max() < 1e-9

    assert sparse_allclose(connection_wp, connection_pp, rtol=1e-5, atol=1e-5)
    assert not sparse_allclose(connection_wp.conj(), connection_pp, rtol=1e-5, atol=1e-5)


def test_connection_laplacian_with_zero_transport_is_the_cotangent_laplacian(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: with every transport angle zeroed, each ``2 x 2`` block collapses to ``-w * I``.

    The rotations are the *only* thing separating this operator from
    [`cotmatrix`][ordito.laplacian.cotmatrix] -- same weights, same sparsity -- so feeding it a
    zero angle per halfedge has to reproduce that matrix exactly, in both diagonal components and
    with nothing off-diagonal inside a block. Measured on ``sphere_irregular``: the intra-block
    off-diagonals are identically ``0.0``, the two diagonal components agree bit-for-bit, and each
    equals ``-cotmatrix`` to 3.3e-05 absolute (the sign flip is documented -- this operator is
    assembled positive semi-definite for its CG consumers, against ``cotmatrix``'s igl convention).
    """
    mesh_tm, mesh_wp = sphere_irregular
    n_vertices = int(mesh_tm.vertices.shape[0])
    zero_angles_wp = wp.zeros(mesh_wp.indices.size, dtype=wp.float64, device=mesh_wp.points.device)

    connection_sp = _sparse_blocks_2x2(
        od.laplacian.connection_laplacian(
            mesh_wp.points, mesh_wp.indices, transport_angles=zero_angles_wp
        ),
        n_vertices,
    ).tocsr()
    cotmatrix_sp = bsr_to_csr(od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices))

    assert abs(connection_sp[0::2, 1::2]).max() == 0.0
    assert abs(connection_sp[1::2, 0::2]).max() == 0.0
    assert abs(connection_sp[0::2, 0::2] - connection_sp[1::2, 1::2]).max() == 0.0
    assert sparse_allclose(connection_sp[0::2, 0::2], -cotmatrix_sp, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["sphere_irregular", "saddle_graded"])
def test_connection_laplacian_is_symmetric_psd_and_a_rotation_per_block(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    The three properties its docstring promises, and the one comparison the gauge permits.

    A single ``2 x 2`` block is gauge-dependent -- it re-expresses a vector in the neighbour's
    frame, and that frame is fixed by a convention no reference library shares -- so an
    element-wise oracle here (see ``test_tangent_space.py``, where the holonomy around a face is
    what can be compared). What is gauge-*invariant* is the block's spectral norm: the rotation is
    orthogonal, so ``‖block‖`` must be the cotangent weight itself, whatever frame it maps between.
    Measured on ``sphere_irregular``: agreement with ``|cotmatrix|`` to 2.1e-06 relative, exact
    symmetry, a minimum diagonal of 2.83 and a minimum eigenvalue of 3.1e-02 (``saddle_graded``:
    1.92 and 7.4e-04).

    The PSD clause is the smallest eigenvalue, found by shift-invert Lanczos about ``-1`` (below
    the spectrum, so the eigenvalue nearest the shift is the smallest): it reports the *margin*
    (3.1e-02 above), which a Cholesky of ``A + eps*I`` does not, and it never forms the dense
    ``2n x 2n`` matrix -- whose ``eigvalsh`` cost 19 s on the 68 x 68 ``saddle_graded``'s 9 248
    rows.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    n_vertices = int(mesh_tm.vertices.shape[0])
    connection = od.laplacian.connection_laplacian(mesh_wp.points, mesh_wp.indices)
    cotmatrix = od.laplacian.cotmatrix(mesh_wp.points, mesh_wp.indices)

    # Same sparsity as the scalar operator: it is the same stencil with a rotation per entry.
    assert np.array_equal(connection.offsets.numpy(), cotmatrix.offsets.numpy())
    nnz = connection.nnz_sync()
    assert nnz == cotmatrix.nnz_sync()
    assert np.array_equal(
        connection.columns.numpy()[:nnz], cotmatrix.columns.numpy()[: cotmatrix.nnz_sync()]
    )

    connection_sp = _sparse_blocks_2x2(connection, n_vertices).tocsr()
    assert abs(connection_sp - connection_sp.T).max() == 0.0
    assert connection_sp.diagonal().min() > 0.0
    smallest = spla.eigsh(connection_sp, k=1, sigma=-1.0, which="LM", return_eigenvectors=False)
    assert smallest.min() > -1e-8

    block_norms_np = np.linalg.norm(connection.values.numpy()[:nnz], ord=2, axis=(1, 2))
    rows_np = np.repeat(
        np.arange(n_vertices), np.diff(connection.offsets.numpy()[: n_vertices + 1])
    )
    cotmatrix_sp = bsr_to_csr(cotmatrix)
    weights_np = np.abs(np.asarray(cotmatrix_sp[rows_np, connection.columns.numpy()[:nnz]]).ravel())
    assert np.allclose(block_norms_np, weights_np, rtol=1e-5, atol=1e-5)


# -----------------------------------------------------------------------------------------
# laplacian_entries
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("equal_weight", [True, False])
@pytest.mark.parametrize("symmetric", [True, False])
def test_laplacian_entries_assemble_into_the_laplacian(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], equal_weight: bool, symmetric: bool
) -> None:
    """
    Class A: the unassembled triplets are the row-normalized entries ``laplacian`` builds from.

    ``laplacian_entries`` is the umbrella analogue of ``cotmatrix_entries`` and its only in-repo
    caller is ``laplacian`` itself, so the contract worth pinning is that the two agree: summing
    the triplets per row and dividing by the row's total weight has to reproduce the assembled
    operator, for each of the four ``(equal_weight, symmetric)`` combinations.
    """
    mesh_tm, mesh_wp = saddle_graded
    n_vertices = int(mesh_tm.vertices.shape[0])
    rows_wp, cols_wp, vals_wp = od.laplacian.laplacian_entries(
        mesh_wp.points, mesh_wp.indices, equal_weight=equal_weight, symmetric=symmetric
    )
    rows_np, cols_np, vals_np = rows_wp.numpy(), cols_wp.numpy(), vals_wp.numpy()
    assert rows_np.size > 0
    assert equal_weight == bool(np.array_equal(vals_np, np.ones_like(vals_np)))

    weights_np = np.zeros((n_vertices, n_vertices))
    np.add.at(weights_np, (rows_np, cols_np), vals_np)
    totals_np = weights_np.sum(axis=1, keepdims=True)
    expected_np = np.where(
        totals_np > 0.0, weights_np / np.where(totals_np > 0.0, totals_np, 1.0), 0.0
    )
    # 3 072-3 136 non-zero entries here; an all-zero table would compare equal to an empty operator.
    assert np.count_nonzero(expected_np) == rows_np.size

    assembled_np = bsr_to_dense(
        od.laplacian.laplacian(
            mesh_wp.points, mesh_wp.indices, equal_weight=equal_weight, symmetric=symmetric
        ),
        n_vertices,
    )
    assert np.allclose(assembled_np, expected_np, rtol=1e-5, atol=1e-5)


# -----------------------------------------------------------------------------------------
# laplacian / graph_laplacian
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("equal_weight", [True, False])
@pytest.mark.parity("laplacian_equal_weight", "trimesh")
@pytest.mark.parity("laplacian_inverse_distance", "trimesh")
def test_laplacian_operator(
    request: pytest.FixtureRequest, mesh_name: str, equal_weight: bool
) -> None:
    """
    Class A: the row-normalized umbrella operator against ``trimesh.smoothing``, both weightings.

    Both ``equal_weight`` branches are compared, which matters because the inverse-distance
    branch also changes trimesh's default adjacency shape -- ``laplacian_entries``'
    ``symmetric`` default tracks that, and
    [`test_laplacian_entries_assemble_into_the_laplacian`] pins the tracking.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)

    operator_coo_tm = tms.laplacian_calculation(mesh_tm, equal_weight=equal_weight)
    assert operator_coo_tm is not None
    operator_tm = operator_coo_tm.tocsr()
    operator_wp = bsr_to_csr(
        od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices, equal_weight=equal_weight)
    )

    assert sparse_allclose(operator_wp, operator_tm, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", ["saddle_graded", "sphere_irregular"])
@pytest.mark.parametrize("by_rows_from", [1, 1 << 30], ids=["by_rows", "sorted"])
def test_laplacian_from_given_edges_matches_trimesh(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    mesh_name: str,
    by_rows_from: int,
) -> None:
    """
    Class A: the operator assembled from caller-supplied unique edges, against ``trimesh``.

    Passing ``edges=`` assembles the entries (a large CUDA mesh's by rows, else by sorted keys) and
    normalizes the rows, instead of reading the face pattern, so it is pinned against the same
    reference as the default route: the inverse-distance weighting, whose default adjacency is
    symmetric. ``laplacian_entries`` resolves that default itself, so its triplet count is also
    checked: both directions of every unique edge.
    """
    monkeypatch.setattr(_common, "_CSR_BY_ROWS_FROM_ENTRIES", by_rows_from)
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    edges_wp, _ = od.edges.edges_unique(mesh_wp.indices, n_vertices=mesh_wp.points.size)
    rows_wp, _, _ = od.laplacian.laplacian_entries(
        mesh_wp.points, mesh_wp.indices, equal_weight=False, edges=edges_wp
    )
    assert rows_wp.size == 2 * len(mesh_tm.edges_unique)

    operator_coo_tm = tms.laplacian_calculation(mesh_tm, equal_weight=False)
    assert operator_coo_tm is not None
    operator_wp = bsr_to_csr(
        od.laplacian.laplacian(mesh_wp.points, mesh_wp.indices, equal_weight=False, edges=edges_wp)
    )
    assert sparse_allclose(operator_wp, operator_coo_tm.tocsr(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_face_weighted_laplacian_is_meshlabs_stencil(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Not a library comparison: the operator against the stencil fitted to MeshLab's filters.

    MeshLab never returns the matrix, so its own oracle is the output of the two filters that apply
    it (``tests/test_smoothing.py``, Class A on ``filter_laplacian`` and ``filter_sharpen``); this
    pins the operator entry for entry against
    [`meshlab_umbrella`][tests.comparisons.meshlab_umbrella], the stencil solved for from those
    filters. ``saddle_graded`` carries the rim rows, whose interior edges must be zero and whose
    diagonal is twice a rim neighbour's weight; both row kinds are asserted present.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    operator_wp = bsr_to_csr(od.laplacian.face_weighted_laplacian(mesh_wp.points, mesh_wp.indices))
    expected_sp = meshlab_umbrella(np.asarray(mesh_tm.faces), len(mesh_tm.vertices))
    assert sparse_allclose(operator_wp, expected_sp, rtol=1e-5, atol=1e-6)
    assert np.allclose(np.asarray(operator_wp.sum(axis=1)).ravel(), 1.0, rtol=1e-5, atol=1e-5)
    diagonal_np = operator_wp.diagonal()
    degree_np = np.diff(sp.csr_matrix(abs(expected_sp) > 0).indptr) - 1
    interior_np = np.isclose(diagonal_np, 1.0 / (2.0 * degree_np + 1.0), rtol=1e-5)
    assert interior_np.any()
    assert interior_np.all() == bool(mesh_tm.is_watertight)


def test_face_weighted_laplacian_leaves_unreferenced_rows_empty(device: str) -> None:
    """
    Not a library comparison: an unreferenced vertex has an empty row, and no faces no rows.

    The filters read an empty row as "stay in place"; a stray diagonal would do the same for the
    smoothing but not for an operator a caller applies directly. One triangle with a fourth,
    unreferenced vertex: each corner is a rim vertex (all three edges lie on one face), so each row
    is ``(2 / 4, 1 / 4, 1 / 4)`` with the half on the diagonal.
    """
    vertices_wp = wp.array(
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )
    faces_wp = wp.array(np.arange(3, dtype=np.int32), dtype=wp.int32, device=device)
    operator_np = bsr_to_csr(od.laplacian.face_weighted_laplacian(vertices_wp, faces_wp)).toarray()
    expected_np = np.zeros((4, 4))
    expected_np[:3, :3] = 0.25 + 0.25 * np.eye(3)
    assert np.allclose(operator_np, expected_np, rtol=1e-6, atol=1e-7)

    empty = od.laplacian.face_weighted_laplacian(
        vertices_wp, wp.zeros(0, dtype=wp.int32, device=device)
    )
    assert empty.shape == (4, 4)
    assert empty.nnz_sync() == 0


# -----------------------------------------------------------------------------------------
# mass_matrix_entries and mass_matrix
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("mass_matrix_entries", "igl")
@pytest.mark.parity("mass_matrix", "igl")
def test_mass_matrix_assembled_matches_igl(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    The lumped mass entries and the *assembled* barycentric mass matrix against ``igl.massmatrix``.

    **``mass_matrix_entries``, Class B**: the named transform is taking igl's diagonal -- ordito
    returns the lumped vector, not a matrix.

    **``mass_matrix``, Class A on the dense form**: what this adds over the entries is the sparse
    build around the same numbers, and that is a separate benchmark group for the same reason. The
    matrix is diagonal, so every off-diagonal entry must be zero, and asserting on the full array
    rather than on ``.diagonal()`` is what makes a stray off-diagonal triplet visible.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    mass_igl = igl.massmatrix(*mesh_igl(mesh_tm), igl.MASSMATRIX_TYPE_BARYCENTRIC).tocsr()

    entries_wp = od.laplacian.mass_matrix_entries(mesh_wp.points, mesh_wp.indices)
    assert np.allclose(entries_wp.numpy(), mass_igl.diagonal(), rtol=1e-5, atol=1e-5)

    mass_wp = bsr_to_csr(od.laplacian.mass_matrix(mesh_wp.points, mesh_wp.indices))
    assert sparse_allclose(mass_wp, mass_igl, rtol=1e-5, atol=1e-5)


# -----------------------------------------------------------------------------------------
# Cross-cutting
#
# Spans six public functions at once, so it mirrors no single position above.
# -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_mass_matrix_entries_is_reproducible_and_exact(
    request: pytest.FixtureRequest, mesh_name: str, dtype: type
) -> None:
    """
    Not a library comparison: every call returns the same bits, the exactly rounded sum.

    Each vertex's mass is its faces' ``float32`` areas summed exactly, then divided by three once:
    ``math.fsum`` per vertex over the same areas, divided by three and rounded to ``dtype``, is
    the oracle, and five calls must equal it bit for bit on both devices. The rounded-thirds
    atomic scatter it replaced moved the last bits from call to call on CUDA, which a graded
    biharmonic system (condition ~1e17) amplified to 2e-3 of its range between two
    factorizations. The value's oracle is ``test_mass_matrix_assembled_matches_igl``.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    areas_np = od.triangles.face_normals_and_areas(vertices, faces)[1].numpy().astype(np.float64)
    faces_np = faces.numpy()
    rows: list[list[float]] = [[] for _ in range(vertices.size)]
    for corner, vertex in enumerate(faces_np):
        rows[int(vertex)].append(float(areas_np[corner // 3]))
    exact_np = (np.array([math.fsum(row) for row in rows]) / 3.0).astype(
        np.float32 if dtype == wp.float32 else np.float64
    )
    for _ in range(5):
        mass_np = od.laplacian.mass_matrix_entries(vertices, faces, dtype=dtype).numpy()
        assert np.array_equal(mass_np, exact_np)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64])
def test_mass_matrix_entries_float64_areas_repeat_in_face_order(
    request: pytest.FixtureRequest, mesh_name: str, dtype: type
) -> None:
    """
    Not a library comparison: given ``float64`` areas, five calls return one sum in face order.

    ``float64`` areas have no exact sum, so with the deterministic setting on (every test) each
    vertex adds its rounded thirds in ascending corner order. The oracle is that sum formed on the
    host in the same order, bit for bit, on both devices; the arrival-order atomic scatter it
    replaces moved the last bits between calls on CUDA. ``mass_matrix`` must carry the same values.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    vertices, faces = mesh_wp.points, mesh_wp.indices
    areas = od.array.astype(od.triangles.face_normals_and_areas(vertices, faces)[1], wp.float64)
    areas_np = areas.numpy()
    np_dtype = np.float32 if dtype == wp.float32 else np.float64
    third_np = (areas_np.astype(np_dtype) / np_dtype(3.0)).astype(np_dtype)
    ordered_np = np.zeros(vertices.size, dtype=np_dtype)
    for corner, vertex in enumerate(faces.numpy()):
        ordered_np[vertex] = np_dtype(ordered_np[vertex] + third_np[corner // 3])
    for _ in range(5):
        mass_np = od.laplacian.mass_matrix_entries(
            vertices, faces, dtype=dtype, face_areas=areas
        ).numpy()
        assert np.array_equal(mass_np, ordered_np)
    matrix = od.laplacian.mass_matrix(vertices, faces, dtype=dtype, face_areas=areas)
    assert np.array_equal(matrix.values.numpy()[: vertices.size], ordered_np)


@pytest.mark.parametrize("mesh_name", MESHES)
def test_operators_float64_match_float32(request: pytest.FixtureRequest, mesh_name: str) -> None:
    # Every operator exposes a ``dtype`` parameter for native float64 assembly (used by the
    # linear-system solvers). The float64 build must carry float64 values and agree with the
    # float32 build within float32 precision.
    _, mesh_wp = request.getfixturevalue(mesh_name)
    points, indices = mesh_wp.points, mesh_wp.indices

    cot_entries_f32 = od.laplacian.cotmatrix_entries(points, indices)
    cot_entries_f64 = od.laplacian.cotmatrix_entries(points, indices, dtype=wp.float64)
    assert cot_entries_f64.dtype == wp.float64
    assert np.allclose(cot_entries_f64.numpy(), cot_entries_f32.numpy(), rtol=1e-5, atol=1e-5)

    mass_f32 = od.laplacian.mass_matrix_entries(points, indices)
    mass_f64 = od.laplacian.mass_matrix_entries(points, indices, dtype=wp.float64)
    assert mass_f64.dtype == wp.float64
    assert np.allclose(mass_f64.numpy(), mass_f32.numpy(), rtol=1e-5, atol=1e-5)

    builders = [
        od.laplacian.cotmatrix,
        od.laplacian.laplacian,
        od.laplacian.graph_laplacian,
        od.laplacian.mass_matrix,
    ]
    for builder in builders:
        matrix_f32 = builder(points, indices)
        matrix_f64 = builder(points, indices, dtype=wp.float64)
        assert matrix_f64.values.dtype == wp.float64
        assert sparse_allclose(bsr_to_csr(matrix_f64), bsr_to_csr(matrix_f32), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64], ids=["float32", "float64"])
def test_operators_on_a_hub_match_their_references(device: str, dtype: type) -> None:
    """
    Class A: every row builder on a cone whose two hub rows are long, against its reference.

    A cone of 1 100 sections has an apex and a base centre of valence 1 100, past
    ``kernels/array.CSR_LONG_ROW_ENTRIES``, so on CUDA each builder's hub rows are walked by a warp
    (``kernels/laplacian.signed_cotmatrix_rows`` and its siblings), the row sums -- the
    normalization, the diagonal -- taken over the lanes. ``laplacian`` (both weightings) against
    ``trimesh.smoothing``, ``cotmatrix`` against ``igl.cotmatrix``, ``graph_laplacian`` against
    ``igl.adjacency_matrix`` less its degrees, ``face_weighted_laplacian`` against MeshLab's
    fitted stencil and ``connection_laplacian`` against potpourri3d's. The hub rows themselves are
    asserted to agree, so a wrong lane stride, a sum one lane misses or a diagonal written from a
    partial sum fails here (each changes a hub entry by far more than ``1e-5``).
    """
    mesh_tm = tm.creation.cone(radius=1.0, height=1.0, sections=1100)
    vertices_np = mesh_tm.vertices.astype(np.float32).astype(np.float64)
    faces_np = np.asarray(mesh_tm.faces)
    mesh_tm = tm.Trimesh(vertices_np, faces_np, process=False)
    vertices_wp, faces_wp = numpy_to_warp(vertices_np, faces_np, device)
    n_vertices = vertices_np.shape[0]
    adjacency_igl = igl.adjacency_matrix(faces_np).tocsr()
    degrees_np = np.diff(adjacency_igl.indptr)
    hubs_np = np.flatnonzero(degrees_np >= int(kernel_array.CSR_LONG_ROW_ENTRIES))
    # Non-vacuity: the apex and the base centre are long rows.
    assert hubs_np.shape[0] == 2

    def assert_rows_match(operator: odt.BsrMatrix[wp.float32], expected_csr: sp.csr_matrix) -> None:
        operator_wp = bsr_to_csr(operator)
        assert sparse_allclose(operator_wp, expected_csr, rtol=1e-5, atol=1e-5)
        hub_rows_wp = operator_wp[hubs_np].toarray()
        hub_rows_ref = expected_csr[hubs_np].toarray()
        assert np.abs(hub_rows_ref).max() > 1e-6
        assert np.allclose(hub_rows_wp, hub_rows_ref, rtol=1e-5, atol=1e-7)

    for equal_weight in (True, False):
        operator_coo_tm = tms.laplacian_calculation(mesh_tm, equal_weight=equal_weight)
        assert operator_coo_tm is not None
        assert_rows_match(
            od.laplacian.laplacian(vertices_wp, faces_wp, equal_weight=equal_weight, dtype=dtype),
            operator_coo_tm.tocsr(),
        )
    assert_rows_match(
        od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=dtype),
        igl.cotmatrix(vertices_np, faces_np).tocsr(),
    )
    assert_rows_match(
        od.laplacian.graph_laplacian(vertices_wp, faces_wp, dtype=dtype),
        cast("sp.csr_matrix", adjacency_igl - sp.diags(degrees_np.astype(np.float64))),
    )
    assert_rows_match(
        od.laplacian.face_weighted_laplacian(vertices_wp, faces_wp, dtype=dtype),
        meshlab_umbrella(faces_np, n_vertices).tocsr(),
    )

    connection = od.laplacian.connection_laplacian(vertices_wp, faces_wp)
    connection_wp = _connection_complex(connection, n_vertices)
    connection_pp = sp.csr_matrix(
        pp3d.MeshVectorHeatSolver(
            vertices_np,
            np.ascontiguousarray(faces_np, dtype=np.int32),
            use_intrinsic_delaunay=False,
        ).get_connection_laplacian()
    )
    assert sparse_allclose(connection_wp, connection_pp, rtol=1e-5, atol=1e-5)
    hub_diagonal_wp = connection_wp.diagonal()[hubs_np]
    assert np.allclose(hub_diagonal_wp, connection_pp.diagonal()[hubs_np], rtol=1e-5, atol=1e-7)


def test_operators_on_a_faceless_mesh(device: str) -> None:
    """
    Not a library comparison: three vertices and no faces size every operator by the vertices.

    Each builder returns before its first launch: the per-face tables are empty ``(0, 3)``, the
    mollifier adds nothing, every square operator is ``3 x 3`` with no stored entry and the lumped
    mass is zero; with no vertices either, the mass matrix is ``0 x 0`` and the face gradient
    empty. A ``0 x 0`` operator would break a caller's dimensions (``igl.cotmatrix`` sizes
    by ``len(V)`` too, asserted), and a ``wp.empty`` mass would hand back garbage.
    """
    assert igl.cotmatrix(np.eye(3), np.empty((0, 3), dtype=np.int64)).shape == (3, 3)
    vertices_wp = points_to_warp(np.eye(3), device)
    faces_wp = wp.array(np.zeros(0, dtype=np.int32), dtype=wp.int32, device=device)

    assert od.laplacian.cotmatrix_entries(vertices_wp, faces_wp).shape == (0, 3)
    no_lengths = odt.as_array2d(wp.zeros((0, 3), dtype=wp.float32, device=device), wp.float32)
    assert od.laplacian.cotmatrix_entries_intrinsic(no_lengths).shape == (0, 3)
    lengths_wp, delta = od.laplacian.mollify_intrinsic(vertices_wp, faces_wp)
    assert lengths_wp.shape == (0, 3)
    assert delta == 0.0

    operators = [
        od.laplacian.cotmatrix(vertices_wp, faces_wp),
        od.laplacian.robust_laplacian(vertices_wp, faces_wp),
        od.laplacian.connection_laplacian(vertices_wp, faces_wp),
        od.laplacian.laplacian(vertices_wp, faces_wp),
        od.laplacian.graph_laplacian(vertices_wp, faces_wp),
    ]
    for operator in operators:
        assert (operator.nrow, operator.ncol) == (3, 3)
        assert operator.nnz_sync() == 0

    mass_np = od.laplacian.mass_matrix_entries(vertices_wp, faces_wp).numpy()
    assert np.array_equal(mass_np, np.zeros(3, dtype=np.float32))
    no_vertices = points_to_warp(np.zeros((0, 3)), device)
    empty_mass = od.laplacian.mass_matrix(no_vertices, faces_wp)
    assert (empty_mass.nrow, empty_mass.ncol) == (0, 0)
    no_values = wp.zeros(0, dtype=wp.float64, device=device)
    assert od.laplacian.face_gradients(no_vertices, faces_wp, no_values).shape == (0,)


def test_operators_reject_precomputed_inputs_of_the_wrong_size(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: a precomputed per-face table one face short is refused by name.

    ``cotmatrix`` and ``connection_laplacian`` take ``cot_entries``, ``connection_laplacian`` also
    ``transport_angles``, and the mass builders ``face_areas``; each is indexed per face, so a short
    one would read past its end. ``laplacian_entries`` likewise refuses edges naming a vertex that
    does not exist.
    """
    _, mesh_wp = sphere_irregular
    vertices_wp, faces_wp = mesh_wp.points, mesh_wp.indices
    device = vertices_wp.device
    n_faces = faces_wp.size // 3
    short_cot = odt.as_array2d(
        wp.zeros((n_faces - 1, 3), dtype=wp.float32, device=device), wp.float32
    )
    with pytest.raises(ValueError, match=r"cot_entries must have shape \(n_faces, 3\)"):
        od.laplacian.cotmatrix(vertices_wp, faces_wp, cot_entries=short_cot)
    with pytest.raises(ValueError, match=r"cot_entries must have shape \(n_faces, 3\)"):
        od.laplacian.connection_laplacian(vertices_wp, faces_wp, cot_entries=short_cot)
    short_angles = wp.zeros(3 * n_faces - 1, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match="transport_angles must have length 3 \\* n_faces"):
        od.laplacian.connection_laplacian(vertices_wp, faces_wp, transport_angles=short_angles)
    short_areas = wp.zeros(n_faces - 1, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match=f"face_areas must have length n_faces={n_faces}"):
        od.laplacian.mass_matrix_entries(vertices_wp, faces_wp, face_areas=short_areas)
    bad_edges = odt.as_array2d(
        wp.array(np.array([[0, vertices_wp.size]], dtype=np.int32), dtype=wp.int32, device=device),
        wp.int32,
    )
    with pytest.raises(ValueError, match="edges must reference vertex indices"):
        od.laplacian.laplacian_entries(vertices_wp, faces_wp, symmetric=True, edges=bad_edges)


@pytest.mark.parity("mass_matrix_entries", "igl")
def test_mass_matrix_entries_float64_areas_off_mode_matches_igl(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class B: with the deterministic setting off, ``float64`` areas take the atomic scatter.

    The transform is taking ``igl.massmatrix``'s diagonal, as in
    ``test_mass_matrix_assembled_matches_igl``; this pins the off-mode branch every test otherwise
    skips (``tests/conftest.py`` turns the setting on), against the same oracle.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices, faces = mesh_wp.points, mesh_wp.indices
    areas = od.array.astype(od.triangles.face_normals_and_areas(vertices, faces)[1], wp.float64)
    mass_igl = igl.massmatrix(*mesh_igl(mesh_tm), igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal()
    with od.config.deterministic(False):
        mass_wp = od.laplacian.mass_matrix_entries(
            vertices, faces, dtype=wp.float64, face_areas=areas
        )
    assert np.allclose(mass_wp.numpy(), mass_igl, rtol=1e-5, atol=1e-5)
