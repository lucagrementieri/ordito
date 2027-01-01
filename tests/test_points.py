import math
from collections.abc import Callable
from fractions import Fraction
from typing import Literal, cast

import igl
import manifold3d as m3
import numpy as np
import open3d as o3d
import potpourri3d as pp3d
import pymeshlab as ml
import pytest
import pytorch3d.ops as p3d_ops
import pyvista as pv
import scipy.sparse.csgraph as csgraph
import scipy.spatial
import trimesh.geometry as tm_geometry
import trimesh.points as tm
import warp as wp
from hilbertcurve.hilbertcurve import HilbertCurve
from meshlib import mrmeshnumpy as mn
from meshlib import mrmeshpy as mm
from trimesh import Trimesh

import ordito.config as od_config
import ordito.creation as od_creation
import ordito.equality as od_equality
import ordito.grouping as od_grouping
import ordito.heat as od_heat
import ordito.neighbors as od_neighbors
import ordito.points as od
import ordito.repair as od_repair
import ordito.typing as odt
from ordito.kernels import points as kernel_points
from ordito.kernels import predicates as kernel_predicates
from tests.comparisons import assert_same_up_to_sign, by_warps_and_by_walks, lexsort_rows
from tests.conftest import CLOSED_MESHES, MESHES
from tests.conversions import (
    meshlib_bitset_to_numpy,
    meshlib_indices_to_numpy,
    meshlib_to_trimesh,
    numpy_to_meshlib_point_vector,
    numpy_to_warp,
    points_to_meshlib,
    points_to_open3d,
    points_to_pymeshlab,
    points_to_torch,
    points_to_warp,
    warp_empty,
)


def _fibonacci_sphere(n: int) -> np.ndarray:
    """Deterministic near-uniform points on the unit sphere (unique pairwise distances)."""
    i = np.arange(n, dtype=np.float64)
    phi = np.pi * (3.0 - np.sqrt(5.0))  # golden angle
    z = 1.0 - 2.0 * (i + 0.5) / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    theta = phi * i
    return np.stack([r * np.cos(theta), r * np.sin(theta), z], axis=1)


def _random_points(n: int, seed: int) -> np.ndarray:
    """Fixed-seed float32 point cloud."""
    return np.random.default_rng(seed).standard_normal((n, 3)).astype(np.float32)


@pytest.mark.parity("point_plane_distance", "trimesh", "pyvista")
@pytest.mark.parity("half_space_mask", "pyvista")
def test_point_plane_distance(device: str) -> None:
    """
    Class A: signed distances against trimesh and against VTK's plane implicit function.

    The normal is not unit length here, which is what makes the normalization part of the claim
    rather than an assumption both sides happen to share. The default-origin overload is compared
    against trimesh's own default too.

    pyvista's ``compute_implicit_distance`` evaluates the same signed dot product, and the
    comparison is made against the **exact** float64 answer as well as against ordito's so the
    residuals are attributable: measured 1.27e-07 for pyvista and 2.11e-07 for ordito on a
    1 000-point cloud, i.e. each at its own storage precision rather than either being wrong.

    ``half_space_mask`` is claimed here too, because pyvista reaches it the only way it can -- one
    host threshold on that distance field -- and asserting the threshold agrees is the whole content
    of the claim. It is the *strict* boundary that makes this worth pinning; the meshlib comparison
    below covers the same convention from the other side.

    Two things about the ``pv.Plane``: its implicit function is unbounded but the object carries an
    extent, so it is built large enough to span the cloud; and it is a *parameter* rather than an
    input, which is why the benchmark row builds it outside its timed callable.
    """
    rng = np.random.default_rng(0)
    points_np = rng.standard_normal((50, 3))
    plane_normal_np = rng.standard_normal(3)
    plane_origin_np = rng.standard_normal(3)

    distances_tm = tm.point_plane_distance(points_np, plane_normal_np, plane_origin_np)

    points_wp = points_to_warp(points_np, device)
    distances_wp = od.point_plane_distance(
        points_wp, wp.vec3(*plane_normal_np.tolist()), wp.vec3(*plane_origin_np.tolist())
    )

    assert np.allclose(distances_wp.numpy(), distances_tm, rtol=1e-5, atol=1e-5)

    # The default origin is the world origin, a different code path from any value the caller could
    # pass: an implementation defaulting to the centroid would pass the line above and fail this.
    assert np.allclose(
        od.point_plane_distance(points_wp, wp.vec3(*plane_normal_np.tolist())).numpy(),
        tm.point_plane_distance(points_np, plane_normal_np),
        rtol=1e-5,
        atol=1e-5,
    )

    # pyvista, against the exact answer as well as against ordito's.
    unit_np = plane_normal_np / np.linalg.norm(plane_normal_np)
    exact_np = (points_np - plane_origin_np) @ unit_np
    extent = 20.0 * float(np.abs(points_np).max())
    plane_pv = pv.Plane(
        center=plane_origin_np.tolist(), direction=unit_np.tolist(), i_size=extent, j_size=extent
    )
    distances_pv = np.asarray(
        pv.PolyData(points_np).compute_implicit_distance(plane_pv)["implicit_distance"]
    )
    assert np.abs(distances_pv - exact_np).max() < 1e-6
    assert np.allclose(distances_wp.numpy(), distances_pv, rtol=1e-5, atol=1e-5)

    # half_space_mask is that field thresholded, which is pyvista's only route to it.
    mask_wp = od.half_space_mask(
        points_wp, wp.vec3(*plane_normal_np.tolist()), wp.vec3(*plane_origin_np.tolist())
    )
    assert 0 < int(mask_wp.numpy().sum()) < points_np.shape[0]  # both branches present
    assert np.array_equal(mask_wp.numpy(), distances_pv > 0.0)


@pytest.mark.parity("half_space_mask", "meshlib")
def test_half_space_mask_matches_meshlib(device: str) -> None:
    """
    Class A: the same half-space selection as ``findHalfSpacePoints``, boundary convention included.

    meshlib's plane is ``dot(n, x) = d`` and ordito's is a normal plus a point on it, so the
    transform is ``d = dot(n, origin)`` -- an argument mapping, not a value one, which is why this
    is Class A rather than B. The normal is deliberately **not** unit length: only the sign of the
    projection can matter, and a comparison at unit scale would not show that.

    The **strict** boundary is the part worth pinning, since it is the one convention two
    implementations can silently disagree on. Measured against the wheel: with the plane ``z = 1``,
    a point at exactly ``z = 1`` is in neither half for either library. The invariant that follows
    is asserted directly -- the masks for opposite normals are disjoint and together cover every
    point off the plane.
    """
    points_np = _random_points(300, seed=3)
    plane_normal_np = np.array([0.4, -1.7, 0.9], dtype=np.float64)
    plane_origin_np = np.array([0.1, 0.2, -0.3], dtype=np.float64)

    plane_ml = mm.Plane3f(
        mm.Vector3f(*plane_normal_np.tolist()), float(plane_normal_np @ plane_origin_np)
    )
    mask_ml = meshlib_bitset_to_numpy(
        mm.findHalfSpacePoints(points_to_meshlib(points_np), plane_ml), points_np.shape[0]
    )

    points_wp = points_to_warp(points_np, device)
    normal_wp = wp.vec3(*plane_normal_np.tolist())
    origin_wp = wp.vec3(*plane_origin_np.tolist())
    mask_wp = od.half_space_mask(points_wp, normal_wp, origin_wp)

    assert np.array_equal(mask_wp.numpy(), mask_ml)
    assert 0 < int(mask_ml.sum()) < points_np.shape[0]  # both answers present, so not vacuous

    # Opposite normals partition the points off the plane, which the strict test is what makes true.
    opposite_wp = od.half_space_mask(points_wp, wp.vec3(*(-plane_normal_np).tolist()), origin_wp)
    assert not np.any(mask_wp.numpy() & opposite_wp.numpy())
    assert np.all(mask_wp.numpy() | opposite_wp.numpy())

    # A point exactly on the plane is in neither half, for both libraries and both normals.
    on_plane_np = np.ascontiguousarray(plane_origin_np[None, :], dtype=np.float32)
    on_plane_wp = points_to_warp(on_plane_np, device)
    assert not bool(od.half_space_mask(on_plane_wp, normal_wp, origin_wp).numpy()[0])
    assert not bool(
        od.half_space_mask(on_plane_wp, wp.vec3(*(-plane_normal_np).tolist()), origin_wp).numpy()[0]
    )
    assert not bool(
        meshlib_bitset_to_numpy(
            mm.findHalfSpacePoints(points_to_meshlib(on_plane_np), plane_ml), 1
        )[0]
    )


def test_half_space_mask_defaults_to_the_origin(device: str) -> None:
    """
    Not a library comparison: the ``plane_origin=None`` default and the empty input.

    ``None`` means the world origin, matching
    [`point_plane_distance`][ordito.points.point_plane_distance], so the mask is then the sign of
    ``dot(n, p)`` alone.
    """
    points_np = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    points_wp = points_to_warp(points_np, device)
    assert np.array_equal(
        od.half_space_mask(points_wp, wp.vec3(0.0, 0.0, 1.0)).numpy(),
        np.array([True, False, False]),
    )

    empty_wp = od.half_space_mask(warp_empty(0, wp.vec3, device), wp.vec3(1.0, 0.0, 0.0))
    assert empty_wp.shape == (0,)
    assert empty_wp.dtype == wp.bool


@pytest.mark.parity("centroid", "numpy")
def test_centroid(device: str) -> None:
    """Class A against ``numpy.mean(axis=0)`` of the same cloud."""
    points_np = _random_points(128, seed=14)
    points_wp = points_to_warp(points_np, device)
    centroid_wp = od.centroid(points_wp)
    assert np.allclose(centroid_wp.numpy()[0], points_np.mean(axis=0), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
@pytest.mark.parametrize("n_points", [200, 1_000_000])
def test_gram_matrix(device: str, n_points: int, deterministic: bool) -> None:
    """
    Not a library comparison: the Gram matrix against NumPy's float64 ``X.T @ X``, on both commits.

    200 points exercise the remainder path inside one block; a million span 977 blocks, whose
    sums the fixed-order commit (determinism on) must repeat bit for bit and the atomic one
    must still match to float32 rounding.
    """
    points_np = _random_points(n_points, seed=10)
    points_wp = points_to_warp(points_np, device)
    gram_np = points_np.T @ points_np
    gram_wp = od.gram_matrix(points_wp)
    assert gram_wp.shape == (1,)
    assert np.allclose(gram_wp.numpy()[0], gram_np, rtol=1e-4, atol=1e-4)
    if deterministic:
        assert np.array_equal(od.gram_matrix(points_wp).numpy(), gram_wp.numpy())


@pytest.mark.parametrize(("n_points", "seed"), [(200, 2), (5000, 5)], ids=["small", "multi_tile"])
@pytest.mark.parity("fit_line", "trimesh")
def test_fit_line(device: str, n_points: int, seed: int) -> None:
    """
    Class B (sign fix): the major axis against ``trimesh.points.major_axis``, up to direction.

    An eigenvector is defined only up to sign, so the comparison goes through
    [`tests.comparisons.assert_same_up_to_sign`][]. The cloud is elongated 1000:1 so the axis
    itself is well determined -- on an isotropic cloud there would be nothing to compare.

    The 5 000-point arm (``5000 = 78 * 64 + 8``) runs past the tiled reduction's tile size and
    exercises both the multi-tile path and its remainder branch, which 200 points do not reach.

    Measured ``1 - |dot|``, worst of both arms and both devices: **1.2e-05** against trimesh and
    **3.0e-06** against the planted direction (the float32 sums of a 10-unit needle), so the bounds
    are ``4e-5`` and ``1e-5``.
    """
    rng = np.random.default_rng(seed)
    # points strongly elongated along a known direction so the major axis
    # is well-defined and robust to the SVD sign convention.
    direction_np = rng.standard_normal(3)
    direction_np /= np.linalg.norm(direction_np)
    t_np = rng.uniform(-10.0, 10.0, size=n_points)
    points_np = t_np[:, None] * direction_np[None, :] + 0.01 * rng.standard_normal((n_points, 3))

    axis_tm = tm.major_axis(points_np)

    points_wp = points_to_warp(points_np, device)
    axis_wp = od.fit_line(points_wp)

    # axis is direction-only: compare up to sign against trimesh and the
    # ground-truth direction.
    assert np.isclose(np.abs(np.dot(np.array(axis_wp), axis_tm)), 1.0, atol=4e-5)
    assert np.isclose(np.abs(np.dot(np.array(axis_wp), direction_np)), 1.0, atol=1e-5)


def test_fit_line_of_collinear_points(device: str) -> None:
    """
    Class B (sign fix): points exactly on a line through the origin, against ``major_axis``.

    Two of the scatter's singular values are zero, and round to either sign of it: the axis was a
    zero vector for three directions in five.
    """
    rng = np.random.default_rng(11)
    for direction_np in rng.standard_normal((24, 3)):
        points_np = np.outer(np.arange(1.0, 6.0), direction_np)
        axis_wp = np.array(od.fit_line(points_to_warp(points_np, device)))
        assert np.isclose(np.abs(np.dot(axis_wp, tm.major_axis(points_np))), 1.0, atol=1e-5)


@pytest.mark.parametrize("precomputed_center", [False, True], ids=["derived", "precomputed"])
def test_centered_covariance(device: str, precomputed_center: bool) -> None:
    """
    Not a library comparison: the scatter matrix about the mean, against its numpy definition.

    The ``center=`` arm hands the mean in rather than letting the function derive it, which must
    give the same matrix.
    """
    points_np = _random_points(
        150 if precomputed_center else 200, seed=12 if precomputed_center else 11
    )
    points_wp = points_to_warp(points_np, device)
    mean_np = points_np.mean(axis=0)
    centered_np = points_np - mean_np
    scatter_np = centered_np.T @ centered_np
    if precomputed_center:
        cov_wp = od.centered_covariance(
            points_wp, center=points_to_warp(mean_np.reshape(1, 3), device)
        )
    else:
        cov_wp = od.centered_covariance(points_wp)
    assert np.allclose(cov_wp.numpy()[0], scatter_np, rtol=1e-4, atol=1e-4)


@pytest.mark.parity("principal_axes", "pyvista")
def test_principal_axes(device: str) -> None:
    """Class A up to the free sign of the first two axes: rows, eigenvalues and centroid."""
    rng = np.random.default_rng(7)
    # A well-separated spectrum, so every axis is individually determined. Offset from the origin
    # too, which is what separates a centred fit from fit_line's uncentred one.
    points_np = (rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.2])) + 5.0
    points_wp = points_to_warp(points_np, device)

    rotation_wp, eigenvalues_wp, centroid_wp = od.principal_axes(points_wp)
    rotation_np = np.array(rotation_wp).reshape(3, 3)

    axes_pv = pv.principal_axes(points_np)
    for row in range(3):
        assert np.isclose(abs(float(np.dot(rotation_np[row], axes_pv[row]))), 1.0, atol=1e-5)

    # A proper, orthonormal rotation -- the determinant is what pins the third row's sign.
    assert np.allclose(rotation_np @ rotation_np.T, np.eye(3), atol=1e-5)
    assert np.isclose(float(np.linalg.det(rotation_np)), 1.0, atol=1e-5)

    # Eigenvalues are of the scatter matrix, so they carry no 1/n.
    scatter_np = np.cov(points_np.T) * (points_np.shape[0] - 1)
    assert np.allclose(
        np.array(eigenvalues_wp), np.linalg.eigvalsh(scatter_np)[::-1], rtol=1e-5, atol=1e-5
    )
    assert np.allclose(np.array(centroid_wp), points_np.mean(axis=0), rtol=1e-5, atol=1e-5)


def _point_accumulator_ml(points_np: np.ndarray) -> mm.PointAccumulator:
    """
    Accumulate a NumPy cloud into a ``PointAccumulator``, the object behind both fitting oracles.

    ``accumulatePoints`` takes a ``std_vector_Vector3_float``.
    """
    accumulator_ml = mm.PointAccumulator()
    points_ml = numpy_to_meshlib_point_vector(np.asarray(points_np, dtype=np.float64))
    mm.accumulatePoints(accumulator_ml, points_ml)
    return accumulator_ml


@pytest.mark.parity("fit_plane", "meshlib")
def test_fit_plane_matches_meshlib(device: str) -> None:
    """
    Class B (sign gauge only): ``PointAccumulator.getBestPlanef`` is the same least-squares plane.

    The transform is the *representation*: MeshLib returns a ``Plane3f`` -- a unit normal and an
    offset ``d`` -- where ordito returns a centroid and a normal, so the comparison is the normal
    up to sign (both are the smallest-eigenvalue covariance eigenvector, whose direction neither
    library fixes) plus the plane equation ``n . c == d`` evaluated at ordito's centroid.

    Measured on an anisotropic 500-point cloud: ``|dot| = 1.0000000`` to seven digits, which is
    tighter than the trimesh and MeshLab pairings above and is why this is the one asserted at
    ``1e-6``. The offset check is what makes it a plane comparison rather than a direction one --
    a fit that found the right orientation through the wrong point would pass the dot alone.
    Measured offset error **4.0e-07** (CPU; 4.2e-08 on CUDA), so it is bounded at ``1.5e-6``.
    """
    rng = np.random.default_rng(3)
    points_np = (rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.2])) + np.array(
        [2.0, -1.0, 0.5]
    )
    points_wp = points_to_warp(points_np, device)
    normal_wp, centroid_wp = od.fit_plane(points_wp)

    plane_ml = _point_accumulator_ml(points_np).getBestPlanef()
    normal_ml = np.array([plane_ml.n.x, plane_ml.n.y, plane_ml.n.z], dtype=np.float64)

    assert np.isclose(np.linalg.norm(normal_ml), 1.0, atol=1e-6)  # non-vacuity: a real plane
    assert np.isclose(
        abs(float(np.dot(np.array(centroid_wp), normal_ml)) - plane_ml.d), 0.0, atol=1.5e-6
    )
    assert np.isclose(abs(float(np.dot(np.array(normal_wp), normal_ml))), 1.0, atol=1e-6)


@pytest.mark.parity("principal_axes", "meshlib")
def test_principal_axes_matches_meshlib(device: str) -> None:
    """
    Class B: the same eigen-decomposition, reported in the **opposite** order.

    ``getCenteredCovarianceEigen`` is an out-parameter call -- it takes a centroid, a ``Matrix3``
    and an eigenvalue vector to fill and returns a ``bool`` -- and it orders its eigenvalues
    **ascending** where ordito orders them descending, so the named transform is a reversal plus
    the per-axis sign every eigenvector comparison needs. Measured on a 500-point anisotropic cloud
    the eigenvalues agree to 4 digits (4542.72 / 538.20 / 19.62 on both sides, reversed) and each
    axis matches to ``|dot| = 1``.

    Its eigenvalues are of the *scatter* matrix, carrying no ``1/n``, which is ordito's convention
    too -- so this pins that convention against a second library, where the pyvista pairing above
    pins the axes alone.

    Worst measured over both devices: centroid **3.5e-07**, eigenvalues **4.5e-07** relative, axes
    ``1 - |dot|`` **1.5e-08**; the bounds are ``1e-6``, ``1.5e-6`` relative and ``1e-6``.
    """
    rng = np.random.default_rng(4)
    points_np = (rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.2])) + np.array(
        [2.0, -1.0, 0.5]
    )
    points_wp = points_to_warp(points_np, device)
    rotation_wp, eigenvalues_wp, centroid_wp = od.principal_axes(points_wp)

    centroid_ml = mm.Vector3d()
    eigenvectors_ml = mm.Matrix3d()
    eigenvalues_ml = mm.Vector3d()
    assert _point_accumulator_ml(points_np).getCenteredCovarianceEigen(
        centroid_ml, eigenvectors_ml, eigenvalues_ml
    )

    axes_ml = np.array(
        [
            [eigenvectors_ml.x.x, eigenvectors_ml.x.y, eigenvectors_ml.x.z],
            [eigenvectors_ml.y.x, eigenvectors_ml.y.y, eigenvectors_ml.y.z],
            [eigenvectors_ml.z.x, eigenvectors_ml.z.y, eigenvectors_ml.z.z],
        ]
    )[::-1]  # ascending -> descending
    values_ml = np.array([eigenvalues_ml.x, eigenvalues_ml.y, eigenvalues_ml.z])[::-1]

    assert values_ml[0] > values_ml[1] > values_ml[2] > 0.0  # non-vacuity: a separated spectrum
    assert np.allclose(
        np.array(centroid_wp), [centroid_ml.x, centroid_ml.y, centroid_ml.z], rtol=0.0, atol=1e-6
    )
    assert np.allclose(np.array(eigenvalues_wp), values_ml, rtol=1.5e-6, atol=0.0)
    rotation_np = np.array(rotation_wp).reshape(3, 3)
    for row in range(3):
        assert np.isclose(abs(float(np.dot(rotation_np[row], axes_ml[row]))), 1.0, atol=1e-6)


@pytest.mark.parity("principal_axes", "pymeshlab")
def test_principal_axes_matches_pymeshlab(device: str) -> None:
    """
    Class B: MeshLab's ``pca`` holds the same axes as **columns**, in the opposite order.

    ``get_geometric_measures()`` on a face-less MeshSet returns ``barycenter``, ``bbox`` and
    ``pca``, a 3x3 matrix whose columns are the centred covariance's eigenvectors, smallest spread
    first. The named transform is a transpose, a reversal and the per-axis sign every eigenvector
    comparison needs. ``barycenter`` is the centroid, compared directly. The cloud is anisotropic,
    rotated off the coordinate axes and moved off the origin, so an uncentred or axis-aligned
    answer fails.
    """
    rng = np.random.default_rng(4)
    points_np = (rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.2])) @ _rotation(rng)
    points_np += np.array([2.0, -1.0, 0.5])
    measures_pml = points_to_pymeshlab(points_np).get_geometric_measures()
    axes_pml = np.asarray(measures_pml["pca"]).T[::-1]  # columns, ascending -> rows, descending

    points_wp = points_to_warp(points_np, device)
    rotation_wp, _eigenvalues_wp, centroid_wp = od.principal_axes(points_wp)
    rotation_np = np.array(rotation_wp).reshape(3, 3)

    assert np.abs(axes_pml).max(axis=1).min() < 0.99  # non-vacuity: no axis is a coordinate one
    assert np.allclose(np.array(centroid_wp), measures_pml["barycenter"], rtol=1e-5, atol=1e-5)
    for row in range(3):
        assert np.isclose(abs(float(np.dot(rotation_np[row], axes_pml[row]))), 1.0, atol=1e-5)


def test_principal_axes_is_not_fit_line(device: str) -> None:
    """
    Pin the distinction the two functions exist to keep apart.

    ``fit_line`` is ``trimesh.points.major_axis``: a *singular-value-weighted sum of all three*
    right singular vectors of the uncentered matrix. ``principal_axes`` is the leading eigenvector
    of the centred covariance. On an ordinary cloud these are different directions, which is why the
    second was added rather than the first being changed.

    Note what the weighted sum costs: because it mixes all three vectors, its value depends on each
    one's *sign*, and no SVD fixes those. So ``fit_line`` reproduces its own oracle only where one
    singular value dominates -- measured ``|dot|`` 1.000 on a 1000:1 needle against **0.992** on the
    moderate cloud below. That is a property of the quantity, not a defect in either port.
    """
    rng = np.random.default_rng(3)
    moderate_np = rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.2])
    moderate_wp = points_to_warp(moderate_np, device)

    leading_np = np.linalg.eigh(np.cov(moderate_np.T))[1][:, -1]
    first_axis_np = np.array(od.principal_axes(moderate_wp)[0]).reshape(3, 3)[0]

    # principal_axes is the leading eigenvector ...
    assert np.isclose(abs(float(np.dot(first_axis_np, leading_np))), 1.0, atol=1e-4)
    # ... and the weighted major axis is a measurably different direction, on both sides.
    assert abs(float(np.dot(tm.major_axis(moderate_np), leading_np))) < 0.99
    assert abs(float(np.dot(np.array(od.fit_line(moderate_wp)), leading_np))) < 0.99

    # On a needle every definition coincides, which is why the difference went unnoticed.
    needle_np = (rng.uniform(-10.0, 10.0, 200)[:, None] * np.array([0.3, 0.5, 0.8])) + (
        0.01 * rng.standard_normal((200, 3))
    )
    needle_wp = points_to_warp(needle_np, device)
    needle_first_np = np.array(od.principal_axes(needle_wp)[0]).reshape(3, 3)[0]
    assert np.isclose(abs(float(np.dot(needle_first_np, tm.major_axis(needle_np)))), 1.0, atol=1e-3)
    assert np.isclose(
        abs(float(np.dot(np.array(od.fit_line(needle_wp)), tm.major_axis(needle_np)))),
        1.0,
        atol=1e-3,
    )


def test_principal_axes_degenerate_spectrum(device: str) -> None:
    """Class C (one axis only): a near-equal eigenpair leaves its own plane arbitrary."""
    rng = np.random.default_rng(5)
    # 1000:1 needle: axes 2 and 3 both sit in the noise, so their split is not determined.
    points_np = (rng.uniform(-10.0, 10.0, 200)[:, None] * np.array([0.3, 0.5, 0.8])) + (
        0.01 * rng.standard_normal((200, 3))
    )
    points_wp = points_to_warp(points_np, device)
    rotation_np = np.array(od.principal_axes(points_wp)[0]).reshape(3, 3)
    axes_pv = pv.principal_axes(points_np)

    assert np.isclose(abs(float(np.dot(rotation_np[0], axes_pv[0]))), 1.0, atol=1e-5)
    # The degenerate pair still spans the same plane, even though the axes within it differ.
    assert np.isclose(
        abs(float(np.dot(rotation_np[0], np.cross(axes_pv[1], axes_pv[2])))), 1.0, atol=1e-6
    )
    assert np.allclose(rotation_np @ rotation_np.T, np.eye(3), atol=1e-5)


def test_principal_axes_empty_and_single(device: str) -> None:
    """An empty cloud gives the identity frame; a single point gives a frame at that point."""
    empty_wp = wp.array(np.zeros((0, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    rotation_wp, eigenvalues_wp, centroid_wp = od.principal_axes(empty_wp)
    assert np.array_equal(np.array(rotation_wp).reshape(3, 3), np.eye(3))
    assert np.array_equal(np.array(eigenvalues_wp), np.zeros(3))
    assert np.array_equal(np.array(centroid_wp), np.zeros(3))

    single_wp = wp.array(
        np.array([[1.0, 2.0, 3.0]], dtype=np.float32), dtype=wp.vec3, device=device
    )
    rotation_wp, _eigenvalues_wp, centroid_wp = od.principal_axes(single_wp)
    assert np.isclose(float(np.linalg.det(np.array(rotation_wp).reshape(3, 3))), 1.0, atol=1e-6)
    assert np.allclose(np.array(centroid_wp), np.array([1.0, 2.0, 3.0]))


@pytest.mark.parametrize(("n_points", "seed"), [(80, 3), (5000, 6)], ids=["small", "multi_tile"])
@pytest.mark.parity("fit_plane", "trimesh", "pymeshlab")
def test_fit_plane(device: str, n_points: int, seed: int) -> None:
    """
    Class B against both references, each needing one named transform.

    trimesh's ``plane_fit`` returns the centroid and normal directly. **MeshLab** returns a *dict*,
    so the transform is the ``"fitting_plane_normal"`` key -- the rotation matrix and average error
    it also builds are work ordito does not do. Two of its quirks are load-bearing and match what
    the benchmark passes: it raises ``Cannot compute rotation: there is no selection`` unless
    something is selected, so ``set_selection_all`` is how it is told to fit *all* the points; and
    it takes a face-less MeshSet, which is what these bare points are. Both references leave the
    normal
    **sign** free (it is a covariance eigenvector), so all three are compared up to sign.

    The 5 000-point arm runs past the tiled reduction's tile size, the multi-tile motivation of
    [`test_fit_line`]. The centroid needs no sign fix and is compared directly, which is what
    separates a reduction bug from an eigenvector one. Measured over both arms and devices: the
    centroid to **1.9e-08** and ``1 - |dot|`` to **9e-08** against both references, hence the
    ``1e-6`` bound on the normals.
    """
    rng = np.random.default_rng(seed)
    points_np = rng.standard_normal((n_points, 3))

    centroid_tm, normal_tm = tm.plane_fit(points_np)

    meshset_pml = points_to_pymeshlab(points_np)
    meshset_pml.set_selection_all()
    normal_pml = np.asarray(
        meshset_pml.compute_matrix_by_fitting_to_plane(targetplane="XY plane")[
            "fitting_plane_normal"
        ],
        dtype=np.float64,
    )
    normal_pml /= np.linalg.norm(normal_pml)

    points_wp = points_to_warp(points_np, device)
    normal_wp, centroid_wp = od.fit_plane(points_wp)

    assert np.allclose(np.array(centroid_wp), centroid_tm, rtol=1e-5, atol=1e-5)
    # normal is sign-ambiguous: compare up to sign.
    assert np.isclose(np.abs(np.dot(np.array(normal_wp), normal_tm)), 1.0, atol=1e-6)
    assert np.isclose(np.abs(np.dot(np.array(normal_wp), normal_pml)), 1.0, atol=1e-6)


@pytest.mark.parity("fit_plane", "pyvista")
def test_fit_plane_normal_matches_pyvista(device: str) -> None:
    """
    Class B, and the transform is a **projection**: only the normal is comparable.

    ``pv.fit_plane_to_points(..., return_meta=True)`` returns ``(plane, centre, normal)`` and its
    ``centre`` is *not* the centroid -- VTK re-centres the returned plane on the middle of the
    fitted patch, measured ``[5.018, 4.734, 5.008]`` against the cloud's own ``[4.784, 4.949,
    4.998]`` on the fixture below. So comparing the origin would fail for a correct implementation;
    the normal is the shared quantity, up to sign, and it agrees to ``|dot| = 1.0000004``.

    Both the centre and the normal come back **float32** even though pyvista stores points in
    float64, so the normal carries float32 rounding: measured ``1 - |dot|`` **3.6e-07** on both
    devices (three float32 ulps), bounded at ``1.5e-6``. The centroid is bounded at the default
    ``1e-5`` (measured 1.5e-06 on the CPU device).
    """
    rng = np.random.default_rng(7)
    # Nearly planar and off the origin: the normal is well determined, and the centre pyvista
    # returns is not the centroid.
    points_np = (rng.standard_normal((500, 3)) @ np.diag([3.0, 1.0, 0.05])) + 5.0

    _plane_pv, centre_pv, normal_pv = cast(
        "tuple[pv.PolyData, np.ndarray, np.ndarray]",
        pv.fit_plane_to_points(points_np, return_meta=True),
    )

    points_wp = points_to_warp(points_np, device)
    normal_wp, centroid_wp = od.fit_plane(points_wp)

    assert np.isclose(
        abs(float(np.dot(np.array(normal_wp), np.asarray(normal_pv)))), 1.0, atol=1.5e-6
    )
    # The origins are different quantities; asserting that keeps the projection above honest.
    assert np.allclose(np.array(centroid_wp), points_np.mean(axis=0), rtol=1e-5, atol=1e-5)
    assert not np.allclose(np.asarray(centre_pv), points_np.mean(axis=0), atol=1e-2)


@pytest.mark.parametrize(("n_points", "seed"), [(80, 9), (5000, 10)], ids=["small", "multi_tile"])
@pytest.mark.parity("fit_plane", "igl")
def test_fit_plane_matches_igl(device: str, n_points: int, seed: int) -> None:
    """
    Class B (sign gauge only): ``igl.fit_plane`` returns the same normal and the centroid.

    ``igl.fit_plane(V)`` returns ``(N, C)``, the smallest-eigenvalue eigenvector of the covariance
    and the point the plane passes through, which is the centroid. The centroid is compared
    directly; the normal, a covariance eigenvector whose sign neither library fixes, up to sign.
    The cloud is anisotropic and off the origin, so the normal is well determined and a fit
    through the origin fails the centroid assert.
    """
    rng = np.random.default_rng(seed)
    points_np = (rng.standard_normal((n_points, 3)) @ np.diag([3.0, 1.0, 0.2])) + np.array(
        [2.0, -1.0, 0.5]
    )
    normal_igl, centroid_igl = igl.fit_plane(points_np)

    points_wp = points_to_warp(points_np, device)
    normal_wp, centroid_wp = od.fit_plane(points_wp)

    assert np.isclose(np.linalg.norm(normal_igl), 1.0, atol=1e-6)  # non-vacuity: a real plane
    assert np.allclose(np.array(centroid_wp), centroid_igl, rtol=1e-5, atol=1e-5)
    assert np.isclose(abs(float(np.dot(np.array(normal_wp), normal_igl))), 1.0, atol=1e-6)


@pytest.mark.parametrize("fit", ["fit_line", "fit_plane"])
def test_fits_through_the_arrival_order_fit_launch(
    device: str, fit: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class B (sign fix) against trimesh, through the fit's own launch after the scatter matrix.

    With the deterministic setting off, a cloud of more than ``_FIT_TICKET_MAX_BLOCKS`` blocks
    commits its scatter matrix in arrival order and fits it in a launch of its own rather than in
    the block drawing the last ticket. The gate is lowered here so a 5 000-point cloud takes that
    path, whose axis must still be trimesh's up to sign (``1e-5``; the planted 1000:1 needle and
    the Gaussian blob are the well-determined cases of ``test_fit_line`` and ``test_fit_plane``).
    """
    monkeypatch.setattr(od, "_FIT_TICKET_MAX_BLOCKS", 0)
    rng = np.random.default_rng(8)
    if fit == "fit_line":
        direction_np = np.array([0.6, -0.48, 0.64])
        t_np = rng.uniform(-10.0, 10.0, size=5000)
        points_np = t_np[:, None] * direction_np + 0.01 * rng.standard_normal((5000, 3))
    else:
        points_np = rng.standard_normal((5000, 3)) * np.array([3.0, 2.0, 0.2])
    points_wp = points_to_warp(points_np, device)
    with od_config.deterministic(False):
        if fit == "fit_line":
            axis_wp = np.array(od.fit_line(points_wp))
            axis_tm = tm.major_axis(points_np)
        else:
            normal_wp, centroid_wp = od.fit_plane(points_wp)
            axis_wp = np.array(normal_wp)
            centroid_tm, axis_tm = tm.plane_fit(points_np)
            assert np.allclose(np.array(centroid_wp), centroid_tm, rtol=1e-5, atol=1e-5)
    assert np.isclose(np.abs(np.dot(axis_wp, axis_tm)), 1.0, atol=1e-5)


@pytest.mark.parametrize(
    "normal",
    [(0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.95, 0.1, 0.2), (0.3, 0.9, 0.1), (0.0, -2.0, 0.0)],
)
def test_plane_basis_is_right_handed_and_orthonormal(normal: tuple[float, float, float]) -> None:
    """
    All four properties its docstring promises, over both branches of the axis choice.

    The implementation picks its seed axis by whether ``|n_x| > 0.9``, so the parametrisation spans
    both: two normals take the ``x`` seed and three the ``y`` seed. A non-unit normal is included
    because the signature says it need not be normalized. Measured residuals at most 3.7e-08.
    """
    u_wp, v_wp = od.plane_basis(wp.vec3(*normal))

    u_np = np.array(list(u_wp))
    v_np = np.array(list(v_wp))
    unit_np = np.asarray(normal) / np.linalg.norm(normal)

    assert np.allclose(np.linalg.norm(u_np), 1.0, rtol=1e-6, atol=1e-6)
    assert np.allclose(np.linalg.norm(v_np), 1.0, rtol=1e-6, atol=1e-6)
    assert np.allclose([u_np @ v_np, u_np @ unit_np, v_np @ unit_np], 0.0, rtol=1e-6, atol=1e-6)
    # Right-handed: (u, v, n) in that order, so u x v is the normal rather than its negation.
    assert np.allclose(np.cross(u_np, v_np), unit_np, rtol=1e-6, atol=1e-6)


@pytest.mark.parity("covariance", "numpy")
def test_covariance(device: str) -> None:
    """Class A against ``numpy.cov(ddof=1)`` of the same cloud."""
    points_np = _random_points(200, seed=13)
    points_wp = points_to_warp(points_np, device)
    cov_np = np.cov(points_np.T, ddof=1)
    assert np.allclose(od.covariance(points_wp).numpy()[0], cov_np, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("with_start", [False, True], ids=["default_start", "given_start"])
@pytest.mark.parity("radial_sort", "trimesh")
def test_radial_sort(device: str, with_start: bool) -> None:
    """
    Class A: the angular order against ``trimesh.points.radial_sort``, index for index.

    The angles are evenly spaced by construction, which is what makes an exact index comparison
    sound: with random angles two neighbours can differ by less than ``float32`` resolves and
    the orders diverge legitimately (``lexsort`` is unreliable on float ties).

    The ``start`` arm rotates the order to begin at a supplied direction. The input is permuted
    first, so a function ignoring ``start`` and returning the input order cannot pass.
    """
    rng = np.random.default_rng(8 if with_start else 7)
    n = 256
    # evenly spaced angles so the radial order is unambiguous and float32 cannot
    # flip the order of neighboring points relative to the float64 reference.
    theta_np = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    radius_np = rng.uniform(0.1, 2.0, n)
    points_np = np.column_stack(
        (np.cos(theta_np) * radius_np, np.sin(theta_np) * radius_np, np.zeros(n))
    )
    points_np = points_np[rng.permutation(n)]
    origin_np = np.array([0.0, 0.0, 0.0])
    normal_np = np.array([0.0, 0.0, 1.0])
    start_np = np.array([1.0, 0.0, 0.0]) if with_start else None

    ordered_tm = tm.radial_sort(points_np, origin=origin_np, normal=normal_np, start=start_np)

    points_wp = points_to_warp(points_np, device)
    ordered_wp = od.radial_sort(
        points_wp,
        wp.vec3(*origin_np.tolist()),
        wp.vec3(*normal_np.tolist()),
        start=None if start_np is None else wp.vec3(*start_np.tolist()),
    )

    assert np.allclose(ordered_wp.numpy(), ordered_tm, rtol=1e-5, atol=1e-5)


def test_radial_sort_perpendicular_to_a_tilted_normal(device: str) -> None:
    """
    Not a library comparison: trimesh shares this defect, so it cannot serve as the oracle here.

    trimesh's own axis0 formula, ``[normal[0], normal[2], -normal[1]]``, is perpendicular to
    ``normal`` only when ``normal[0] == 0`` -- for any other normal, ``dot(normal, axis0) ==
    normal.x**2 != 0``, so axis0 carries a leftover component along ``normal`` into every point's
    angle. ``test_radial_sort`` alone cannot catch this: it fixes ``normal = (0, 0, 1)``, the one
    case where the defect is exactly zero. This builds points around the maximally-degenerate case,
    ``normal = (1, 0, 0)`` -- where the old formula's axis0 becomes ``normal`` itself and axis1
    collapses to the zero vector, so every point's key reads ``atan2(x, 0)`` and the "sort" ties
    every key to the same value -- and checks the descending order against an independently-built
    orthonormal frame that has nothing to do with whichever axis pair ``radial_sort`` constructs
    internally.
    """
    rng = np.random.default_rng(9)
    n = 200
    theta_np = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    radius_np = rng.uniform(0.1, 2.0, n)
    # Points confined to the y-z plane, which is perpendicular to normal = (1, 0, 0).
    points_np = np.column_stack(
        (np.zeros(n), np.cos(theta_np) * radius_np, np.sin(theta_np) * radius_np)
    )
    points_np = points_np[rng.permutation(n)]
    origin_np = np.array([0.0, 0.0, 0.0])
    normal_np = np.array([1.0, 0.0, 0.0])

    points_wp = points_to_warp(points_np, device)
    ordered_wp = od.radial_sort(
        points_wp, wp.vec3(*origin_np.tolist()), wp.vec3(*normal_np.tolist())
    ).numpy()

    # Any right-handed orthonormal pair spanning the plane perpendicular to `normal` gives a
    # monotonic (if not identical) reparametrization of the true angle around it, so the
    # *descending cyclic order* is basis-independent -- checked here against a (y, z) pair that
    # has no relationship to whichever axis0/axis1 `radial_sort` happens to build internally.
    angles_ref = np.arctan2(ordered_wp[:, 1], ordered_wp[:, 2])
    deltas = np.diff(np.concatenate([angles_ref, angles_ref[:1]]))
    deltas = (deltas + np.pi) % (2.0 * np.pi) - np.pi  # wrap into (-pi, pi]
    # A genuine radial order takes exactly one lap, so every step (however parametrized) has the
    # same sign; the old, collapsed-key order does not, since every key tied to the same value
    # leaves the points in their permuted input order instead.
    assert np.all(deltas > 0.0) or np.all(deltas < 0.0)


def test_radial_sort_parallel_start_raises(device: str) -> None:
    points_np = np.zeros((4, 3))
    origin_np = np.array([0.0, 0.0, 0.0])
    normal_np = np.array([0.0, 0.0, 1.0])
    # start parallel to normal is invalid.
    start_np = np.array([0.0, 0.0, 2.0])

    with pytest.raises(ValueError, match=r"must not.*parallel"):
        tm.radial_sort(points_np, origin=origin_np, normal=normal_np, start=start_np)

    points_wp = points_to_warp(points_np, device)
    with pytest.raises(ValueError, match=r"must not.*parallel"):
        od.radial_sort(
            points_wp,
            wp.vec3(*origin_np.tolist()),
            wp.vec3(*normal_np.tolist()),
            start=wp.vec3(*start_np.tolist()),
        )


def _lattice_morton_codes(cells_np: np.ndarray) -> np.ndarray:
    """Morton codes of ``(n, 3)`` 10-bit cells: bit ``b`` of axis ``a`` at bit ``3b + a``."""
    codes_np = np.zeros(cells_np.shape[0], dtype=np.int64)
    for bit in range(10):
        for axis in range(3):
            codes_np |= ((cells_np[:, axis].astype(np.int64) >> bit) & 1) << (3 * bit + axis)
    return codes_np


@pytest.mark.parametrize("curve", ["hilbert", "morton"])
def test_space_filling_order_matches_hilbertcurve(
    sphere_irregular: tuple[Trimesh, wp.Mesh], curve: Literal["hilbert", "morton"]
) -> None:
    """
    Class A: the order against a stable argsort of each point's curve code on the host.

    The cloud is ``sphere_irregular``'s vertices (scrambled, off the origin) mapped onto the
    integer points of ``[0, 1023]^3``, each axis's extremes landing on 0 and 1023, so the
    bounding box is that lattice exactly and every point's cell is its own coordinates on both
    sides. The Hilbert codes are ``hilbertcurve.HilbertCurve(10, 3)``'s, the Morton codes a NumPy
    interleaving of the bits (no reference library computes one). The first 300 vertices are
    appended again in reverse, so cells repeat and the tie order (input order) is tested too.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices)
    lower_np, upper_np = vertices_np.min(axis=0), vertices_np.max(axis=0)
    cells_np = np.rint((vertices_np - lower_np) / (upper_np - lower_np) * 1023).astype(np.int32)
    cells_np = np.concatenate([cells_np, cells_np[:300][::-1]])
    assert cells_np.min() == 0
    assert cells_np.max() == 1023
    if curve == "hilbert":
        codes_np = np.array(HilbertCurve(10, 3).distances_from_points(cells_np.tolist()))
    else:
        codes_np = _lattice_morton_codes(cells_np)
    expected_np = np.argsort(codes_np, kind="stable")
    assert not np.array_equal(expected_np, np.arange(cells_np.shape[0]))
    points_wp = points_to_warp(cells_np.astype(np.float32), mesh_wp.device)
    order_wp = od.space_filling_order(points_wp, curve=curve)
    assert order_wp.dtype == wp.int32
    assert np.array_equal(order_wp.numpy(), expected_np)


def test_space_filling_order_keeps_neighbours_together(
    sphere_irregular: tuple[Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: the locality the order is for, on an unsnapped surface cloud.

    No reference library orders a cloud along a curve. Consecutive points of the Hilbert order
    lie on average far closer than in the scrambled input order (measured 0.16x on this fixture;
    asserted below 0.3x), and the Morton order's in between (0.18x).
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices)

    def mean_step(order_np: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(vertices_np[order_np], axis=0), axis=1).mean())

    scrambled = mean_step(np.arange(vertices_np.shape[0]))
    hilbert = mean_step(od.space_filling_order(mesh_wp.points).numpy())
    morton = mean_step(od.space_filling_order(mesh_wp.points, curve="morton").numpy())
    assert np.array_equal(
        np.sort(od.space_filling_order(mesh_wp.points).numpy()), np.arange(vertices_np.shape[0])
    )
    assert hilbert < 0.3 * scrambled
    assert hilbert < morton < scrambled


@pytest.mark.parity(
    "estimate_normals",
    "open3d",
    "pymeshlab",
    benchmarked=False,
    reason="the marked test below calls the *table-taking* form, "
    "estimate_normals(points, neighbours), which is exactly what this group times -- "
    "the neighbour table is its input. A row would put the search back inside the "
    "callable and re-time estimate_normals_knn under a second name, since every "
    "reference builds its own.",
)
@pytest.mark.parity("estimate_normals_knn", "open3d", "pymeshlab")
def test_estimate_normals_matches_open3d(device: str) -> None:
    """
    Class B against both references on the unoriented normal, Class A on both oriented forms.

    Both fix the smallest-eigenvalue covariance eigenvector and neither fixes its direction, so the
    named transform on all three sides is ``|dot| == 1``. **MeshLab** additionally needs
    ``smoothiter=0`` -- its default runs a normal-smoothing pass afterwards, which ordito does not
    do -- and a face-less MeshSet, since ``compute_normal_for_point_clouds`` is for datasets with no
    faces. Both parameters are the ones the benchmark passes.

    Both get the same per-point bound. Open3D's ``KDTreeFlann`` neighbourhoods are checked to be
    ordito's own, as sets, at every point -- the Fibonacci sphere has no exact k-nearest ties, so
    there is nothing for the two searches to break differently -- and the normals then agree to
    ``1 - |dot|`` **7.3e-08** against both references, worst over both devices.

    Once a sign is fixed the comparison is direct (Class A): ``orient_reference`` against Open3D's
    ``orient_normals_to_align_with_direction`` and ``camera_location`` against MeshLab's
    ``flipflag`` toward ``viewpos``, each the same rule on the same normal. The direction is
    generic and the viewpoint inside the sphere, so no normal sits on a sign tie.
    """
    knn = 30
    points_np = _fibonacci_sphere(2000)

    # Open3D reference: PCA normal from the k-nearest neighbourhood (KNN includes self).
    pcd = points_to_open3d(points_np)
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=knn))
    normals_o3d = np.asarray(pcd.normals)

    meshset_pml = points_to_pymeshlab(points_np)
    meshset_pml.compute_normal_for_point_clouds(k=knn, smoothiter=0)
    normals_pml = np.asarray(meshset_pml.current_mesh().vertex_normal_matrix())

    # ordito: build the same k-neighbourhood (self + knn-1 = knn points total), then PCA.
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn, backend="bvh")
    normals_wp = od.estimate_normals(points_wp, neighbor_idx_wp)

    # The same neighbourhood on both sides, so a normal disagreement is in the eigen-solve.
    tree_o3d = o3d.geometry.KDTreeFlann(pcd)
    neighbor_idx_np = neighbor_idx_wp.numpy()
    for point in range(points_np.shape[0]):
        _found, row_o3d, _squared = tree_o3d.search_knn_vector_3d(pcd.points[point], knn)
        assert np.array_equal(np.sort(np.asarray(row_o3d)), np.sort(neighbor_idx_np[point]))

    # Both estimators fix the smallest-eigenvalue covariance eigenvector but leave the sign
    # free, so compare up to sign.
    assert_same_up_to_sign(normals_wp.numpy(), normals_o3d, atol=1e-5)
    assert_same_up_to_sign(normals_wp.numpy(), normals_pml, atol=1e-5)

    direction_np = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    pcd.orient_normals_to_align_with_direction(direction_np)
    aligned_wp = od.estimate_normals(
        points_wp, neighbor_idx_wp, orient_reference=wp.vec3(*direction_np.tolist())
    )
    assert np.allclose(aligned_wp.numpy(), np.asarray(pcd.normals), rtol=1e-5, atol=1e-5)

    viewpoint_np = np.array([0.2, -0.1, 0.05])
    viewed_pml = points_to_pymeshlab(points_np)
    viewed_pml.compute_normal_for_point_clouds(
        k=knn, smoothiter=0, flipflag=True, viewpos=viewpoint_np
    )
    toward_wp = od.estimate_normals(
        points_wp, neighbor_idx_wp, camera_location=wp.vec3(*viewpoint_np.tolist())
    )
    assert np.allclose(
        toward_wp.numpy(),
        np.asarray(viewed_pml.current_mesh().vertex_normal_matrix()),
        rtol=1e-5,
        atol=1e-5,
    )


@pytest.mark.parity("estimate_normals_knn", "pytorch3d")
def test_estimate_normals_matches_pytorch3d(device: str) -> None:
    """
    Class A: the default ``estimate_normals`` is pytorch3d's, sign included.

    ``disambiguate_directions=True``, pytorch3d's default, applies the SHOT sign rule (Tombari et
    al.): keep the smallest-eigenvector normal when at least half of the neighbourhood's offsets
    project strictly positively onto it. The default ``orientation="neighbors"`` is that rule, so
    the normals compare directly rather than as a subspace: measured worst component difference
    **1.5e-6** (CUDA) and **2.9e-6** (CPU) over 600 points on the sphere and 800 on a wavy sheet
    at a 16-neighbour window, every sign agreeing. Two clouds because the rule's answer depends on
    the curvature's sign: on the sphere every normal points inward (asserted), on the sheet the
    bumps alternate, so a rule fixed to one side of the cloud fails one of the two.

    Both sides get the identical neighbourhood: ordito's k-NN is what
    ``tests/test_neighbors.py::test_query_nearest_matches_pytorch3d`` pins against ``knn_points``,
    so a disagreement here is in the eigen-decomposition or the sign rule rather than in the
    gather. **Mutation probe:** ``orientation="centroid"`` points every sphere normal the other
    way.
    """
    rng = np.random.default_rng(13)
    sphere_np = rng.normal(size=(600, 3)).astype(np.float32)
    sphere_np /= np.linalg.norm(sphere_np, axis=1, keepdims=True)
    sheet_np = rng.random((800, 3)).astype(np.float32)
    sheet_np[:, 2] = 0.05 * np.sin(6.0 * sheet_np[:, 0]) * np.cos(5.0 * sheet_np[:, 1])
    for points_np in (sphere_np, sheet_np):
        normals_p3d = p3d_ops.estimate_pointcloud_normals(
            points_to_torch(points_np, device), neighborhood_size=16
        )[0]
        points_wp = points_to_warp(points_np, device)
        neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=16)
        normals_wp = od.estimate_normals(points_wp, neighbor_idx_wp)
        assert np.allclose(normals_wp.numpy(), normals_p3d.cpu().numpy(), rtol=1e-5, atol=1e-5)
        if points_np is sphere_np:
            assert np.all(np.einsum("ij,ij->i", normals_wp.numpy(), sphere_np) < 0.0)


@pytest.mark.parity(
    "estimate_normals",
    "meshlib",
    benchmarked=False,
    reason="the marked test below calls the *table-taking* form, "
    "estimate_normals(points, neighbours), which is exactly what this group times -- "
    "the neighbour table is its input. A row would put the search back inside the "
    "callable and re-time estimate_normals_knn under a second name, since every "
    "reference builds its own.",
)
@pytest.mark.parity("estimate_normals_knn", "meshlib")
def test_estimate_normals_matches_meshlib(device: str) -> None:
    """
    Class B (sign gauge): ``makeUnorientedNormals`` is the same PCA under a *radius* search.

    The named transform is the neighbourhood: MeshLib searches by **radius**, so ordito is handed
    the same ball as a hybrid table -- [`query_nearest`][ordito.neighbors.query_nearest] with
    ``max_radius`` the same radius and ``k`` the largest ball's population, so no ball is cut.
    Over the same points the PCA is the same: measured minimum ``|dot|`` **1 - 9e-8** at 1.5, 2
    and 3 mean spacings on the Fibonacci sphere, so the bound is ``1 - 1e-6``. The plain 30-nearest
    table this compared before agreed only to **0.99919-0.99946** (a different neighbourhood), and
    is asserted to miss the bound, which is what keeps the transform load-bearing.

    ``makeOrientedNormals`` is the oriented sibling and fixes the sign by propagating over a
    spanning structure; on a closed cloud it agrees with the outward radial direction on **100 %**
    of points, which is the assert below. That is the half ordito's ``orient_reference`` does with
    a single reference vector instead, and the two are compared here for the first time.
    """
    knn = 30
    points_np = _fibonacci_sphere(2000)
    spacing = float(np.sqrt(4.0 * np.pi / points_np.shape[0]))

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _distances_wp = od_neighbors.query_nearest(
        points_wp, points_wp, k=knn, backend="bvh"
    )
    normals_knn_wp = od.estimate_normals(points_wp, neighbor_idx_wp).numpy()

    cloud_ml = points_to_meshlib(points_np)
    tree_np = scipy.spatial.cKDTree(points_np)
    for radius_scale in (1.5, 3.0):
        radius = radius_scale * spacing
        normals_ml = mn.toNumpyArray(mm.makeUnorientedNormals(cloud_ml, radius))
        assert normals_ml.shape == points_np.shape  # non-vacuity: one normal per point
        largest_ball = int(tree_np.query_ball_point(points_np, radius, return_length=True).max())
        ball_idx_wp, _ = od_neighbors.query_nearest(
            points_wp, points_wp, k=largest_ball, max_radius=radius, backend="bvh"
        )
        normals_wp = od.estimate_normals(points_wp, ball_idx_wp).numpy()
        assert np.abs(np.einsum("ij,ij->i", normals_wp, normals_ml)).min() > 1.0 - 1e-6
        assert np.abs(np.einsum("ij,ij->i", normals_knn_wp, normals_ml)).min() < 1.0 - 1e-6

    # The oriented form, against ordito's outward reference: both point away from the centre.
    oriented_ml = mm.makeOrientedNormals(cloud_ml, 2.0 * spacing)
    outward_np = points_np / np.linalg.norm(points_np, axis=1, keepdims=True)
    assert (np.einsum("ij,ij->i", mn.toNumpyArray(oriented_ml), outward_np) > 0.0).all()


def test_estimate_normals_orientation(device: str) -> None:
    """
    Not a library comparison: ``orientation="centroid"`` points outward, the default inward.

    No reference implements the centroid rule. ``orient_reference`` and ``camera_location`` are
    compared directly against Open3D and MeshLab above, and the default against pytorch3d.
    """
    # Small negative slack: the kernel enforces the sign in float32, so a float64
    # recomputation can dip just below zero at a zero-crossing.
    tol = 1e-5
    points_np = _fibonacci_sphere(1000)
    centroid_np = points_np.mean(axis=0)
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=20, backend="bvh")

    # Outward from the cloud centroid (the reference vector the kernel uses).
    normals_centroid = od.estimate_normals(
        points_wp, neighbor_idx_wp, orientation="centroid"
    ).numpy()
    assert np.all(np.einsum("ij,ij->i", normals_centroid, points_np - centroid_np) >= -tol)
    # The default, the neighbours' side: inward on a convex cloud.
    normals_default = od.estimate_normals(points_wp, neighbor_idx_wp).numpy()
    assert np.all(np.einsum("ij,ij->i", normals_default, points_np - centroid_np) <= tol)


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("orient_normals", "open3d")
def test_orient_normals_matches_open3d(request: pytest.FixtureRequest, mesh_name: str) -> None:
    """
    Class A: Open3D's ``orient_normals_consistent_tangent_plane`` on the same normals, signed.

    Both propagate across the minimum spanning tree of the ``k``-nearest graph weighted by
    ``1 - |n_i . n_j|`` from the lowest point turned toward ``-z``. Open3D also adds the cloud's
    Euclidean minimum spanning tree, so the two trees and every sign agree only where that tree
    lies inside the ``k``-nearest graph, which is asserted. At 10 neighbours it does not on
    ``saddle_graded``: 282 equally short edges lie outside, and Open3D's signs then depend on which
    of them it took. The input normals are flipped at random first, so the answer is not the input:
    about half the normals change, and the result is not constant.
    """
    _mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    points_wp = mesh_wp.points
    knn = 16
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn)
    points_np = points_wp.numpy().astype(np.float64)
    distances_np = scipy.spatial.distance.squareform(scipy.spatial.distance.pdist(points_np))
    tree = csgraph.minimum_spanning_tree(distances_np).tocoo()
    neighbors_np = neighbor_idx_wp.numpy()
    in_row_np = (neighbors_np[tree.row] == tree.col[:, None]).any(axis=1)
    in_col_np = (neighbors_np[tree.col] == tree.row[:, None]).any(axis=1)
    assert np.all(in_row_np | in_col_np)
    normals_np = od.estimate_normals(points_wp, neighbor_idx_wp).numpy()
    signs_np = np.where(np.random.default_rng(7).random(len(normals_np)) < 0.5, -1.0, 1.0)
    scrambled_np = (normals_np * signs_np[:, None]).astype(np.float32)

    pcd = points_to_open3d(points_wp.numpy().astype(np.float64), scrambled_np.astype(np.float64))
    pcd.orient_normals_consistent_tangent_plane(knn)
    oriented_o3d = np.asarray(pcd.normals)

    oriented_wp = od.orient_normals(
        points_wp, wp.array(scrambled_np, dtype=wp.vec3, device=mesh_wp.device), neighbor_idx_wp
    )
    flipped_np = (oriented_o3d * scrambled_np).sum(axis=1) < 0.0
    assert 0.3 < flipped_np.mean() < 0.7  # non-vacuity: the propagation undid the scrambling
    assert np.allclose(oriented_wp.numpy(), oriented_o3d, rtol=1e-5, atol=1e-5)


def test_orient_normals_orients_each_component_from_its_lowest_point(device: str) -> None:
    """
    Not a library comparison: two far-apart spheres are two trees, each facing out.

    Open3D joins every point into one tree through the Euclidean minimum spanning tree, so it has
    no per-component answer to compare; ordito orients each component of the table's graph from
    its own lowest point. Each sphere's lowest normal faces ``-z``, so each sphere faces outward,
    which a single tree rooted on the first sphere would not guarantee for the second (excluded:
    a root shared across components, or a component left in the input's random signs).
    """
    sphere_np = _fibonacci_sphere(600)
    points_np = np.vstack([sphere_np, 0.5 * sphere_np + [10.0, 0.0, 0.0]]).astype(np.float32)
    centers_np = np.repeat([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 600, axis=0)
    outward_np = (points_np - centers_np) / np.linalg.norm(points_np - centers_np, axis=1)[:, None]
    signs_np = np.where(np.random.default_rng(3).random(1200) < 0.5, -1.0, 1.0)
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=8)
    oriented_wp = od.orient_normals(
        points_wp,
        wp.array((outward_np * signs_np[:, None]).astype(np.float32), dtype=wp.vec3, device=device),
        neighbor_idx_wp,
    )
    assert np.allclose(oriented_wp.numpy(), outward_np, atol=1e-6)


@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parity("smooth_normals", "pymeshlab")
def test_smooth_normals_matches_pymeshlab(device: str, iterations: int) -> None:
    """
    Class A: MeshLab's ``apply_normal_point_cloud_smoothing(k, usedist=False)`` on the same normals.

    MeshLab searches its own ``k`` nearest (self included) and sums each neighbour's normal turned
    to the side of the point's own; the cloud has no exact ``k``-nearest ties, which the identical
    tables below confirm. Its filter runs one pass, so two iterations are compared against the
    filter applied twice. The noise is large enough that one pass moves every normal (non-vacuity).
    """
    knn = 10
    points_np = _fibonacci_sphere(1500)
    rng = np.random.default_rng(11)
    noisy_np = points_np + 0.4 * rng.standard_normal(points_np.shape)
    noisy_np *= np.where(rng.random(1500) < 0.5, -1.0, 1.0)[:, None]
    noisy_np /= np.linalg.norm(noisy_np, axis=1, keepdims=True)
    meshset_pml = points_to_pymeshlab(points_np, noisy_np)
    for _ in range(iterations):
        meshset_pml.apply_normal_point_cloud_smoothing(k=knn, usedist=False)
    smoothed_pml = np.asarray(meshset_pml.current_mesh().vertex_normal_matrix())
    assert np.abs(smoothed_pml - noisy_np).max(axis=1).min() > 1e-3

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn)
    neighbor_idx_np = neighbor_idx_wp.numpy()
    tree_np = scipy.spatial.cKDTree(points_np)
    assert np.array_equal(np.sort(neighbor_idx_np, 1), np.sort(tree_np.query(points_np, knn)[1], 1))
    smoothed_wp = od.smooth_normals(
        wp.array(noisy_np, dtype=wp.vec3, device=device), neighbor_idx_wp, iterations
    )
    assert np.allclose(smoothed_wp.numpy(), smoothed_pml, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mu", [None, -0.53], ids=["laplacian", "taubin"])
@pytest.mark.parity("smooth_points", "open3d")
def test_smooth_points_matches_open3d(device: str, mu: float | None) -> None:
    """
    Class A: Open3D's ``smooth_laplacian`` / ``smooth_taubin`` with fixed neighbourhoods.

    Open3D searches ``knn + 1`` nearest and drops the point itself; ordito's table is the
    self-query of width ``knn + 1``, whose own entry the step skips. The cloud is a noisy sphere
    with no exact ties, so the two tables agree, and three iterations move every point by far more
    than the tolerance (non-vacuity).
    """
    knn = 10
    rng = np.random.default_rng(5)
    points_np = (_fibonacci_sphere(2000) + 0.02 * rng.standard_normal((2000, 3))).astype(np.float32)
    pcd = points_to_open3d(points_np.astype(np.float64))
    if mu is None:
        smoothed_o3d = np.asarray(pcd.smooth_laplacian(3, 0.5, knn, True).points)
    else:
        smoothed_o3d = np.asarray(pcd.smooth_taubin(3, 0.5, mu, knn, True).points)
    assert np.linalg.norm(smoothed_o3d - points_np, axis=1).min() > 1e-4

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn + 1)
    smoothed_wp = od.smooth_points(points_wp, neighbor_idx_wp, 3, 0.5, mu=mu)
    assert np.allclose(smoothed_wp.numpy(), smoothed_o3d, rtol=1e-5, atol=1e-5)


def _noisy_fibonacci_sphere(n: int = 3000, noise: float = 0.02, seed: int = 0) -> np.ndarray:
    """``_fibonacci_sphere(n)`` displaced by Gaussian noise, rounded to ``float32``."""
    rng = np.random.default_rng(seed)
    return (_fibonacci_sphere(n) + noise * rng.standard_normal((n, 3))).astype(np.float32)


@pytest.mark.parametrize("radius", [None, 0.12], ids=["knn", "hybrid"])
@pytest.mark.parity("smooth_points_mls", "open3d")
def test_smooth_points_mls_matches_open3d(device: str, radius: float | None) -> None:
    """
    Class A: Open3D's ``smooth_mls`` positions, and its normals once oriented as it orients them.

    Without ``radius`` Open3D searches ``KDTreeSearchParamKNN`` and weighs every entry equally;
    with one it searches by radius with a ``max_nn`` cap (``query_nearest(max_radius=)``) and
    weighs by ``exp(-d**2 / radius**2)``. Open3D then orients the plane normals by
    ``orient_normals_consistent_tangent_plane(30)`` over the projected cloud, which
    ``orient_normals`` over that cloud's 30 nearest reproduces. The median point moves a hundred
    times the tolerance (non-vacuity); the noisy sphere has no exact ``k``-nearest ties.
    """
    points_np = _noisy_fibonacci_sphere()
    radial_np = points_np / np.linalg.norm(points_np, axis=1, keepdims=True)
    pcd = points_to_open3d(points_np.astype(np.float64), radial_np.astype(np.float64))
    if radius is None:
        search = o3d.geometry.KDTreeSearchParamKNN(knn=20)
    else:
        search = o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
    smoothed_o3d = pcd.smooth_mls(search)
    points_o3d = np.asarray(smoothed_o3d.points)
    assert np.median(np.linalg.norm(points_o3d - points_np, axis=1)) > 1e-3

    points_wp = points_to_warp(points_np, device)
    if radius is None:
        neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=20)
    else:
        neighbor_idx_wp, _ = od_neighbors.query_nearest(
            points_wp, points_wp, k=30, max_radius=radius
        )
    smoothed_wp, normals_wp = od.smooth_points_mls(points_wp, neighbor_idx_wp, radius)
    assert np.allclose(smoothed_wp.numpy(), points_o3d, rtol=1e-5, atol=1e-5)
    orient_idx_wp, _ = od_neighbors.query_nearest(smoothed_wp, smoothed_wp, k=30)
    oriented_wp = od.orient_normals(smoothed_wp, normals_wp, orient_idx_wp)
    assert np.allclose(oriented_wp.numpy(), np.asarray(smoothed_o3d.normals), atol=1e-5)


@pytest.mark.parity("smooth_points_bilateral", "open3d")
def test_smooth_points_bilateral_matches_open3d(device: str) -> None:
    """
    Class A: Open3D's ``smooth_bilateral`` on the same ``k``-nearest rows and normals.

    The range scale is below the noise, so the range weight matters: the same call with an
    enormous ``sigma_r`` (the spatial weight alone) moves the points differently by far more than
    the tolerance, which a filter dropping the range term would not tell apart otherwise.
    """
    points_np = _noisy_fibonacci_sphere()
    radial_np = points_np / np.linalg.norm(points_np, axis=1, keepdims=True)
    pcd = points_to_open3d(points_np.astype(np.float64), radial_np.astype(np.float64))
    search = o3d.geometry.KDTreeSearchParamKNN(knn=20)
    points_o3d = np.asarray(pcd.smooth_bilateral(search, 0.05, 0.02).points)
    spatial_o3d = np.asarray(pcd.smooth_bilateral(search, 0.05, 1e3).points)
    assert np.abs(points_o3d - spatial_o3d).max() > 1e-3

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=20)
    smoothed_wp = od.smooth_points_bilateral(
        points_wp, points_to_warp(radial_np, device), neighbor_idx_wp, 0.05, 0.02
    )
    assert np.allclose(smoothed_wp.numpy(), points_o3d, rtol=1e-5, atol=1e-5)


def _anisotropic_sheet(n_side: int = 40, seed: int = 4) -> np.ndarray:
    """
    Build a jittered ``n_side x n_side`` grid on a bent sheet, spaced 1 by 0.45 before bending.

    Every k-nearest neighbourhood spreads about twice as far along ``x`` as along ``y`` and bends
    out of plane, so its covariance has three well-separated eigenvalues and each principal axis is
    well conditioned; the jitter breaks the grid's distance ties.
    """
    x, y = np.meshgrid(np.arange(n_side, dtype=np.float64), 0.45 * np.arange(n_side))
    jitter = 0.05 * np.random.default_rng(seed).standard_normal((2, n_side, n_side))
    x, y = x + jitter[0], y + jitter[1]
    return np.c_[x.ravel(), y.ravel(), 0.02 * (x.ravel() - n_side / 2) ** 2].astype(np.float32)


@pytest.mark.parity("point_covariances", "open3d")
def test_point_covariances_matches_open3d(device: str) -> None:
    """
    Class A: Open3D's ``estimate_covariances`` over the same ``k``-nearest neighbourhoods.

    Both divide the scatter by the count, the point itself included. A planted pair far off the
    sheet has a two-point neighbourhood when ``k`` is capped by ``max_radius``, which both give
    the identity (Open3D below three points): the fallback is compared too.
    """
    knn = 12
    points_np = _anisotropic_sheet()
    pcd = points_to_open3d(points_np.astype(np.float64))
    pcd.estimate_covariances(o3d.geometry.KDTreeSearchParamKNN(knn=knn))
    covariances_o3d = np.asarray(pcd.covariances)
    assert np.ptp(covariances_o3d[:, 0, 0]) > 1e-2  # non-vacuity: the neighbourhoods differ

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn)
    covariances_wp = od.point_covariances(points_wp, neighbor_idx_wp)
    assert np.allclose(covariances_wp.numpy(), covariances_o3d, rtol=1e-5, atol=1e-5)

    pair_np = np.vstack([points_np, [[100.0, 0.0, 0.0], [100.5, 0.0, 0.0]]]).astype(np.float32)
    pair_o3d = points_to_open3d(pair_np.astype(np.float64))
    pair_o3d.estimate_covariances(o3d.geometry.KDTreeSearchParamHybrid(radius=2.0, max_nn=knn))
    pair_wp = points_to_warp(pair_np, device)
    pair_idx_wp, _ = od_neighbors.query_nearest(pair_wp, pair_wp, k=knn, max_radius=2.0)
    pair_covariances_wp = od.point_covariances(pair_wp, pair_idx_wp).numpy()
    assert np.allclose(pair_covariances_wp[-2:], np.eye(3))
    assert np.allclose(pair_covariances_wp, np.asarray(pair_o3d.covariances), atol=1e-5)


@pytest.mark.parity("point_frames", "pytorch3d")
def test_point_frames_matches_pytorch3d(device: str) -> None:
    """
    Class B (column order): pytorch3d's ``estimate_pointcloud_local_coord_frames``, signs included.

    pytorch3d returns the eigenvalues ascending and the frame's columns as
    ``(normal, normal x major, major)``, the normal and major axes signed by the SHOT rule; ordito's
    rows are the same three vectors widest first, so the named transform reverses the column order.
    On the anisotropic sheet every eigenvalue gap is wide, so each axis is well conditioned, and
    both signed axes take both signs over the cloud (non-vacuity of the sign rule).
    """
    knn = 12
    points_np = _anisotropic_sheet()
    curvatures_p3d, frames_p3d = p3d_ops.estimate_pointcloud_local_coord_frames(
        points_to_torch(points_np, "cpu"), neighborhood_size=knn
    )
    columns_np = frames_p3d[0].numpy()[:, :, ::-1]
    assert np.unique(np.sign(columns_np[:, 2, 2])).shape[0] == 2

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn)
    frames_wp, eigenvalues_wp = od.point_frames(points_wp, neighbor_idx_wp)
    assert np.allclose(frames_wp.numpy(), columns_np.transpose(0, 2, 1), rtol=1e-5, atol=1e-5)
    assert np.allclose(
        eigenvalues_wp.numpy(), curvatures_p3d[0].numpy()[:, ::-1], rtol=1e-5, atol=1e-5
    )
    assert np.allclose(np.linalg.det(frames_wp.numpy()), 1.0, atol=1e-5)


@pytest.mark.parametrize("scale", [1e-5, 1e-2, 1.0, 1e4])
def test_fits_hold_at_any_scale(device: str, scale: float) -> None:
    """
    Class A up to sign: every covariance fit of a scaled cloud against ``numpy.linalg.eigh``.

    A curved sheet, so the weakest axis is the hard one, scaled to a tenth of a millimetre in metres
    and up: ``wp.svd3`` ignores a pivot below an absolute ``1e-6``, which left the normals of a
    cloud a hundredth of a unit across at random. Non-vacuity: the normals turn over the sheet.
    """
    rng = np.random.default_rng(4)
    flat = rng.uniform(-1.0, 1.0, (600, 2))
    height = 0.3 * np.sin(2.0 * flat[:, 0]) + 0.2 * flat[:, 1] ** 2
    points_np = (np.c_[flat, height] * scale).astype(np.float32)
    _, idx_np = scipy.spatial.cKDTree(points_np).query(points_np, k=12)
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp = odt.as_array2d(
        wp.array(np.asarray(idx_np, dtype=np.int32), device=device), wp.int32
    )

    offsets_np = points_np[idx_np].astype(np.float64)
    offsets_np -= offsets_np.mean(axis=1, keepdims=True)
    _, axes_np = np.linalg.eigh(np.einsum("nki,nkj->nij", offsets_np, offsets_np))
    normals_np = axes_np[:, :, 0]
    assert np.ptp(np.abs(normals_np[:, 2])) > 0.1
    fitted = {
        "estimate_normals": od.estimate_normals(points_wp, neighbor_idx_wp).numpy(),
        "point_frames": od.point_frames(points_wp, neighbor_idx_wp)[0].numpy()[:, 2],
        "smooth_points_mls": od.smooth_points_mls(points_wp, neighbor_idx_wp)[1].numpy(),
    }
    for name, normals in fitted.items():
        assert np.allclose(np.abs(np.sum(normals * normals_np, axis=1)), 1.0, atol=1e-5), name

    centred_np = points_np.astype(np.float64) - points_np.astype(np.float64).mean(axis=0)
    _, cloud_axes_np = np.linalg.eigh(centred_np.T @ centred_np)
    normal_wp, _ = od.fit_plane(points_wp)
    assert np.isclose(abs(np.dot(np.array(normal_wp), cloud_axes_np[:, 0])), 1.0, atol=1e-5)
    rotation_np = np.array(od.principal_axes(points_wp)[0]).reshape(3, 3)
    alignment_np = np.abs(np.sum(rotation_np * cloud_axes_np[:, ::-1].T, axis=1))
    assert np.allclose(alignment_np, 1.0, atol=1e-5)


# A kernel only to reach the helper; kernel scope is untyped to basedpyright.
@wp.kernel(module="unique")  # pyright: ignore[reportUntypedFunctionDecorator]
def _symmetric_eigen(
    matrices: wp.array[wp.mat33d], out_vectors: wp.array[wp.mat33d], out_values: wp.array[wp.vec3d]
) -> None:
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    vectors, values = kernel_predicates.symmetric_eigen(matrices[i])
    out_vectors[i] = vectors  # pyright: ignore[reportIndexIssue]
    out_values[i] = values  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize(
    "spectrum",
    [
        "generic",
        "sheet",
        "line",
        "nearly_equal",
        "equal",
        "rank_one",
        "zero",
        "indefinite",
        "tiny",
        "below_float32",
        "above_float32",
    ],
)
def test_symmetric_eigen_matches_numpy(device: str, spectrum: str) -> None:
    """
    Class A on the values; Class C on the vectors, by the residual ``A V - V diag(d)``.

    ``kernels/predicates.symmetric_eigen`` in ``float64`` over 2 000 random frames a spectrum,
    against ``numpy.linalg.eigvalsh``. An eigenvector of near-equal values is not determined, so
    the vectors are held to their defining equation and to orthonormality instead, which excludes
    a wrong pairing or an unconverged rotation; swapping two columns fails it at 1e-1. Measured
    residual 2e-10 of the largest entry, values 1e-11, orthonormality 5e-7.
    """
    rng = np.random.default_rng(11)
    n = 2000
    frames_np = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    uniform = rng.random((n, 3))
    spectra = {
        "generic": uniform,
        "sheet": uniform * [1.0, 1.0, 1e-5],
        "line": np.c_[np.ones(n), 1e-6 * uniform[:, :2]],
        "nearly_equal": 1.0 + uniform * [1.0, 1e-7, 1e-7],
        "equal": np.ones((n, 3)),
        "rank_one": np.c_[np.ones(n), np.zeros((n, 2))],
        "zero": np.zeros((n, 3)),
        "indefinite": uniform - 0.5,
        "tiny": 1e-20 * uniform,
        # Out of ``float32``'s range, where the scale is no power of two.
        "below_float32": 1e-60 * uniform,
        "above_float32": 1e60 * uniform,
    }
    matrices_np = np.einsum("nij,nj,nkj->nik", frames_np, spectra[spectrum], frames_np)
    matrices_np = 0.5 * (matrices_np + matrices_np.transpose(0, 2, 1))
    vectors_wp = wp.empty(n, dtype=wp.mat33d, device=device)
    values_wp = wp.empty(n, dtype=wp.vec3d, device=device)
    matrices_wp = wp.array(matrices_np, dtype=wp.mat33d, device=device)
    wp.launch(_symmetric_eigen, dim=n, inputs=[matrices_wp, vectors_wp, values_wp], device=device)
    vectors_np = vectors_wp.numpy()
    values_np = values_wp.numpy()
    size = np.abs(matrices_np).max() or 1.0
    assert np.allclose(
        values_np / size, np.linalg.eigvalsh(matrices_np)[:, ::-1] / size, rtol=0.0, atol=1e-9
    )
    residual_np = matrices_np @ vectors_np - vectors_np * values_np[:, None, :]
    assert np.abs(residual_np).max() < 1e-8 * size
    gram_np = vectors_np.transpose(0, 2, 1) @ vectors_np
    assert np.allclose(gram_np, np.eye(3), rtol=0.0, atol=2e-6)


def _local_triangulation_pp(points_np: np.ndarray) -> np.ndarray:
    """potpourri3d's local triangulation as ``(n_triangles, 3)`` rows, its padding dropped."""
    padded = pp3d.PointCloudLocalTriangulation(points_np).get_local_triangulation()
    rows = padded.reshape(-1, 3)
    return rows[rows[:, 0] >= 0]


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parity("local_triangulation", "potpourri3d")
def test_local_triangulation_matches_potpourri3d(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A given potpourri3d's normals, Class B (each triangle's winding) with ordito's own.

    ``potpourri3d.PointCloudLocalTriangulation`` on the mesh's vertices, ``k = 30``. The reference
    signs each normal by its SVD; handed those normals
    (``PointCloudHeatSolver.get_tangent_frames``), ordito builds the same frames, sorts the same
    angles and drops the same neighbours, so its buffer is the reference's rows with the padding
    dropped, in the same order. With its own normals a point whose normal points the other way
    winds its star the other way, so each triangle is compared with its corners sorted (the named
    transform), as a multiset of rows.

    Non-vacuity: every point has a star, and with its own normals ordito winds some star
    differently from the reference (the sign rules disagree somewhere), so the transform matters.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    points_np = np.ascontiguousarray(mesh_wp.points.numpy(), dtype=np.float64)
    rows_pp = _local_triangulation_pp(points_np)
    assert np.unique(rows_pp[:, 0]).shape[0] == points_np.shape[0]
    _, _, normals_pp = pp3d.PointCloudHeatSolver(points_np).get_tangent_frames()
    neighbor_idx_wp, _ = od_neighbors.query_nearest(mesh_wp.points, mesh_wp.points, k=31)
    given_wp = od.local_triangulation(
        mesh_wp.points, neighbor_idx_wp, points_to_warp(normals_pp, mesh_wp.device)
    )
    assert np.array_equal(given_wp.numpy().reshape(-1, 3), rows_pp)
    estimated_np = od.local_triangulation(mesh_wp.points, neighbor_idx_wp).numpy().reshape(-1, 3)
    assert not np.array_equal(estimated_np, rows_pp)
    assert np.array_equal(
        lexsort_rows(np.sort(estimated_np, axis=1)), lexsort_rows(np.sort(rows_pp, axis=1))
    )


@pytest.mark.parametrize("mesh_name", MESHES)
@pytest.mark.parametrize("given_normals", [False, True])
def test_local_triangulation_takes_the_frames_it_would_form(
    request: pytest.FixtureRequest, mesh_name: str, given_normals: bool
) -> None:
    """
    Ordito against ordito: the stars built in given frames are those built in the estimated ones.

    ``PointCloudHeatSolver`` forms each point's ``float64`` frame and hands it to
    ``local_triangulation(frames=)``; that must give the stars the function forms from its own
    frames, which the potpourri3d comparison above pins, both with the normals estimated and
    given. Non-vacuity: every point has a star.
    """
    _, mesh_wp = request.getfixturevalue(mesh_name)
    points_wp = mesh_wp.points
    normals_wp = None
    if given_normals:
        normals_wp = points_to_warp(
            np.asarray(mesh_wp.points.numpy(), dtype=np.float64) - 0.5, points_wp.device
        )
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=31)
    solver = od_heat.PointCloudHeatSolver(points_wp, normals=normals_wp)
    frames_wp = solver._frames64  # pyright: ignore[reportPrivateUsage]
    framed_np = od.local_triangulation(points_wp, neighbor_idx_wp, frames=frames_wp).numpy()
    own_np = od.local_triangulation(points_wp, neighbor_idx_wp, normals_wp).numpy()
    assert np.unique(framed_np.reshape(-1, 3)[:, 0]).shape[0] == points_wp.shape[0]
    assert np.array_equal(framed_np, own_np)


@wp.kernel(module="unique")  # pyright: ignore[reportUntypedFunctionDecorator]
def _offset_product_sums(
    a: wp.array[wp.float32], b: wp.array[wp.float32], out_sums: wp.array[wp.float64]
) -> None:
    row = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    first = row * 40
    total = wp.float64(0.0)
    for j in range(40):
        i = first + j  # pyright: ignore[reportOperatorIssue]
        total = kernel_predicates.add_offset_product(total, a[i], a[first], b[i], b[first])
    out_sums[row] = kernel_predicates.product_sum_value(total)  # pyright: ignore[reportIndexIssue]


def test_offset_products_sum_far_below_float32(device: str) -> None:
    """
    Not a library comparison: ``predicates.add_offset_product`` against exact rational sums.

    The frames' scatter is carried in pairs of ``float32`` on CUDA. Over scales of ``1e-7`` to
    ``1e7`` and origins up to a thousand spreads away, a sum of 40 products stays within
    ``2**-42`` of the terms' absolute sum (``2**-44.6`` measured); plain ``float32`` is ``2**-22``.
    """
    rng = np.random.default_rng(0)
    scales = 10.0 ** rng.uniform(-7.0, 7.0, size=(200, 1, 1))
    shifts = rng.normal(size=(200, 1, 2)) * 10.0 ** rng.uniform(-2.0, 3.0, size=(200, 1, 1))
    pairs_np = ((rng.normal(size=(200, 40, 2)) + shifts) * scales).astype(np.float32)
    sums_wp = warp_empty(200, wp.float64, device)
    wp.launch(
        _offset_product_sums,
        dim=200,
        inputs=[
            wp.array(pairs_np[..., 0].ravel(), dtype=wp.float32, device=device),
            wp.array(pairs_np[..., 1].ravel(), dtype=wp.float32, device=device),
        ],
        outputs=[sums_wp],
        device=device,
    )
    for row_np, value in zip(pairs_np, sums_wp.numpy().tolist(), strict=True):
        exact = [[Fraction(x) for x in pair] for pair in row_np.tolist()]
        terms = [(a - exact[0][0]) * (b - exact[0][1]) for a, b in exact]
        assert abs(Fraction(value) - sum(terms)) <= sum(map(abs, terms)) / 2**42


def test_local_triangulation_skips_a_point_on_its_neighbours(device: str) -> None:
    """
    Not a library comparison: a point whose neighbours all lie on it has no star.

    Forty copies of one point beside a grid: each copy's thirty neighbours are copies, so its
    neighbourhood has no extent and no triangles, as geometry-central leaves it; every grid point
    keeps a star whose triangles all start at it.
    """
    grid = np.stack(np.meshgrid(np.arange(10.0), np.arange(10.0)), axis=-1).reshape(-1, 2)
    points_np = np.concatenate([np.c_[grid, np.zeros(100)], np.full((40, 3), 50.0)])
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=31)
    rows_np = od.local_triangulation(points_wp, neighbor_idx_wp).numpy().reshape(-1, 3)
    owners_np = np.unique(rows_np[:, 0])
    assert np.array_equal(owners_np, np.arange(100))
    assert (rows_np < 100).all()


@pytest.mark.parametrize("cloud", ["noise", "sheet", "grid", "jittered_grid", "duplicated"])
@pytest.mark.parametrize("width", [9, 31])
def test_local_triangulation_warps_build_the_threads_stars(
    device: str, monkeypatch: pytest.MonkeyPatch, cloud: str, width: int
) -> None:
    """
    Ordito against ordito: a star built by a warp is the one a thread builds, triangle by triangle.

    The warp drops every neighbour certain to leave at once and sorts by ``float32`` angles where
    no two are close; the thread, which the potpourri3d comparison pins, drops one after another
    in ``float64``. A flat grid (cocircular neighbours, several on one ray), one jittered below the
    ``float32`` tests' bounds and a cloud holding every point twice send the warp to its exact
    paths. The CPU device has the thread's kernel alone.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU device builds every star in a thread")
    rng = np.random.default_rng(9)
    grid = np.stack(np.meshgrid(np.arange(30.0), np.arange(30.0)), axis=-1).reshape(-1, 2)
    flat = np.c_[grid, np.zeros(grid.shape[0])]
    noise = rng.random((900, 3))
    clouds = {
        "noise": noise,
        "sheet": np.c_[noise[:, :2], 0.05 * np.sin(6.0 * noise[:, 0])],
        "grid": flat,
        "jittered_grid": flat + 1e-6 * rng.normal(size=flat.shape),
        "duplicated": np.concatenate([noise[:450], noise[:450]]),
    }
    points_np = clouds[cloud].astype(np.float32)
    _, idx_np = scipy.spatial.cKDTree(points_np).query(points_np, k=width)
    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp = odt.as_array2d(
        wp.array(np.asarray(idx_np, dtype=np.int32), device=device), wp.int32
    )
    by_warps = od.local_triangulation(points_wp, neighbor_idx_wp).numpy()
    monkeypatch.setattr(od, "_WARP_STAR_POINTS", 0)
    by_threads = od.local_triangulation(points_wp, neighbor_idx_wp).numpy()
    assert by_warps.size > 3 * points_np.shape[0]
    assert np.array_equal(by_warps, by_threads)


def test_local_triangulation_refuses_a_wide_table(device: str) -> None:
    """
    Not a library comparison: a table wider than the stars' scratch, or misfit normals, raise.

    A star's rows hold 64 neighbours, so a 66-column table is refused rather than truncated; a
    normal table must hold one normal per point; frames carry their own normals, so both at once
    are refused, and frames must have three rows a point.
    """
    points_wp = points_to_warp(_random_points(100, 0), device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=66)
    with pytest.raises(ValueError, match="at most 65 columns"):
        od.local_triangulation(points_wp, neighbor_idx_wp)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=31)
    with pytest.raises(ValueError, match="normals"):
        od.local_triangulation(points_wp, neighbor_idx_wp, points_to_warp(np.ones((3, 3)), device))
    frames_wp = odt.as_array2d(wp.zeros((100, 3), dtype=wp.vec3d, device=device), wp.vec3d)
    with pytest.raises(ValueError, match="not both"):
        od.local_triangulation(points_wp, neighbor_idx_wp, points_wp, frames=frames_wp)
    narrow_wp = odt.as_array2d(wp.zeros((100, 2), dtype=wp.vec3d, device=device), wp.vec3d)
    with pytest.raises(ValueError, match="frames"):
        od.local_triangulation(points_wp, neighbor_idx_wp, frames=narrow_wp)


@pytest.mark.parametrize("width", [1, 2, 7])
def test_local_triangulation_needs_two_neighbours_a_star(device: str, width: int) -> None:
    """
    Not a library comparison: a star's triangle spans two of its neighbours.

    A table of the point alone, or of the point and one neighbour, leaves every star without a
    triangle, so the list is empty; with six neighbours a point the sphere's stars triangulate
    (the non-vacuity arm).
    """
    points_np = _fibonacci_sphere(200)
    points_wp = points_to_warp(points_np, device)
    _, idx_np = scipy.spatial.cKDTree(points_np).query(points_np, k=width)
    neighbor_idx_wp = odt.as_array2d(
        wp.array(np.asarray(idx_np, dtype=np.int32).reshape(200, width), device=device), wp.int32
    )
    faces_np = od.local_triangulation(points_wp, neighbor_idx_wp, points_wp).numpy()
    if width < 3:
        assert faces_np.size == 0
    else:
        assert faces_np.size > 0


@pytest.mark.parametrize("max_gap", [math.pi / 2.0, 0.75 * math.pi])
@pytest.mark.parametrize("knn", [30, 48, 70])
@pytest.mark.parity("point_boundary_mask", "open3d")
def test_point_boundary_mask_matches_open3d(device: str, max_gap: float, knn: int) -> None:
    """
    Class A: Open3D's tensor ``compute_boundary_points`` on the same hybrid neighbourhoods.

    A spherical cap, its normals radial: Open3D's ``radius`` and ``max_nn`` are the table's
    ``max_radius`` and ``k``. The threshold is swept across two values that flag different rims,
    and both answers are mixed (non-vacuity). Open3D's ``float32`` tensors sort true ``atan2``
    angles where ordito marks the sectors they fall in; no gap here lies within rounding of either
    threshold. The radius keeps every row under ~20 entries, so the three widths have one answer.
    """
    radius = 0.12
    sphere_np = _fibonacci_sphere(4000)
    cap_np = sphere_np[sphere_np[:, 2] > 0.2].astype(np.float32)
    normals_np = cap_np / np.linalg.norm(cap_np, axis=1, keepdims=True)
    # The stub drops the dtype and device defaults.
    cloud_o3d = o3d.t.geometry.PointCloud(o3d.core.Tensor(cap_np))  # pyright: ignore[reportCallIssue]
    cloud_o3d.point.normals = o3d.core.Tensor(normals_np)  # pyright: ignore[reportCallIssue]
    _boundary_o3d, mask_o3d = cloud_o3d.compute_boundary_points(radius, knn, math.degrees(max_gap))
    boundary_o3d = mask_o3d.numpy()
    assert 0 < boundary_o3d.sum() < boundary_o3d.shape[0] // 4

    points_wp = points_to_warp(cap_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=knn, max_radius=radius)
    boundary_wp = od.point_boundary_mask(
        points_wp, wp.array(normals_np, dtype=wp.vec3, device=device), neighbor_idx_wp, max_gap
    )
    assert np.array_equal(boundary_wp.numpy(), boundary_o3d)


@pytest.mark.parametrize("width", [1, 3, 8, 21, 70])
@pytest.mark.parametrize(
    "max_gap", [-1.0, 0.0, 0.05, 0.12, 0.3, math.pi / 2.0, 2.0, 3.0, 6.0, 6.25, 6.4, math.inf]
)
def test_point_boundary_mask_matches_sorted_angles(device: str, max_gap: float, width: int) -> None:
    """
    Class A: NumPy's sorted angles over tables with holes, at thresholds of any width.

    The points lie in the plane ``z = 0``, so the angles are ``arctan2``'s. The thresholds run from
    under the narrowest gap a row of 70 can have, where every angle of a row is measured, to past a
    full turn, which no gap exceeds; a row of one neighbour has a gap of a full turn, an empty row
    none. Rows whose widest gap lies within rounding of the threshold are left out of the
    comparison (none is, at these seeds, but at ``0``).
    """
    rng = np.random.default_rng(11)
    n = 600
    points_np = np.c_[rng.random((n, 2)), np.zeros(n)].astype(np.float32)
    table_np = rng.integers(0, n, size=(n, width)).astype(np.int32)
    table_np[rng.random(table_np.shape) < 0.25] = -1
    table_np[5] = -1
    # Neighbours crowded to one side, so wide gaps occur in wide tables too.
    table_np[::3] = np.where(
        points_np[table_np[::3], 0] > points_np[::3, None, 0], table_np[::3], -1
    )
    widest_np = np.full(n, -np.inf)
    for v in range(n):
        row = table_np[v][(table_np[v] >= 0) & (table_np[v] != v)]
        if row.size > 0:
            offset = points_np[row] - points_np[v]
            angles = np.sort(np.arctan2(offset[:, 1], offset[:, 0]).astype(np.float64))
            widest_np[v] = np.diff(angles, append=angles[0] + 2.0 * np.pi).max()
    decided = np.abs(widest_np - max_gap) > 1e-5 if math.isfinite(max_gap) else np.ones(n, bool)
    assert decided.sum() > 0.95 * n

    points_wp = points_to_warp(points_np, device)
    normals_wp = wp.full(n, wp.vec3(0.0, 0.0, 2.0), dtype=wp.vec3, device=device)
    mask_wp = od.point_boundary_mask(
        points_wp, normals_wp, odt.as_array2d(wp.array(table_np, device=device), wp.int32), max_gap
    )
    assert np.array_equal(mask_wp.numpy()[decided], (widest_np > max_gap)[decided])


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("orient_rows", "neighbor_idx"),
        ("orient_normals", "normals"),
        ("smooth_normals_iterations", "iterations"),
        ("smooth_points_iterations", "iterations"),
        ("mls_radius", "radius"),
        ("bilateral_sigma", "sigma"),
        ("bilateral_normals", "normals"),
        ("covariance_rows", "neighbor_idx"),
        ("frame_rows", "neighbor_idx"),
        ("boundary_normals", "normals"),
    ],
)
def test_neighborhood_functions_reject_invalid_arguments(
    device: str, case: str, match: str
) -> None:
    """Not a parity assert: each documented ``ValueError`` is raised."""
    points_np = _fibonacci_sphere(50).astype(np.float32)
    points_wp = points_to_warp(points_np, device)
    normals_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, _ = od_neighbors.query_nearest(points_wp, points_wp, k=6)
    short_idx_wp, _ = od_neighbors.query_nearest(
        points_wp, points_to_warp(points_np[:10], device), k=6
    )
    calls = {
        "orient_rows": lambda: od.orient_normals(points_wp, normals_wp, short_idx_wp),
        "orient_normals": lambda: od.orient_normals(
            points_wp, points_to_warp(points_np[:10], device), neighbor_idx_wp
        ),
        "smooth_normals_iterations": lambda: od.smooth_normals(normals_wp, neighbor_idx_wp, 0),
        "smooth_points_iterations": lambda: od.smooth_points(points_wp, neighbor_idx_wp, 0),
        "mls_radius": lambda: od.smooth_points_mls(points_wp, neighbor_idx_wp, 0.0),
        "bilateral_sigma": lambda: od.smooth_points_bilateral(
            points_wp, normals_wp, neighbor_idx_wp, 0.1, 0.0
        ),
        "bilateral_normals": lambda: od.smooth_points_bilateral(
            points_wp, points_to_warp(points_np[:10], device), neighbor_idx_wp, 0.1, 0.1
        ),
        "covariance_rows": lambda: od.point_covariances(points_wp, short_idx_wp),
        "frame_rows": lambda: od.point_frames(points_wp, short_idx_wp),
        "boundary_normals": lambda: od.point_boundary_mask(
            points_wp, points_to_warp(points_np[:10], device), neighbor_idx_wp
        ),
    }
    with pytest.raises(ValueError, match=match):
        calls[case]()


@pytest.mark.parametrize(
    "function",
    [
        "orient_normals",
        "smooth_normals",
        "smooth_points",
        "smooth_points_mls",
        "smooth_points_bilateral",
        "point_covariances",
        "point_frames",
        "local_triangulation",
        "point_boundary_mask",
    ],
)
def test_neighborhood_functions_of_an_empty_cloud_are_empty(device: str, function: str) -> None:
    """
    Not a library comparison: an empty cloud and its empty table have nothing to answer.

    Every per-point output is empty, as is the triangle list, rather than a launch over no rows
    reading the table out of bounds.
    """
    points_wp = warp_empty(0, wp.vec3, device)
    neighbor_idx_wp = odt.as_array2d(wp.zeros((0, 6), dtype=wp.int32, device=device), wp.int32)
    calls: dict[str, Callable[[], object]] = {
        "orient_normals": lambda: od.orient_normals(points_wp, points_wp, neighbor_idx_wp),
        "smooth_normals": lambda: od.smooth_normals(points_wp, neighbor_idx_wp, 2),
        "smooth_points": lambda: od.smooth_points(points_wp, neighbor_idx_wp, 2),
        "smooth_points_mls": lambda: od.smooth_points_mls(points_wp, neighbor_idx_wp),
        "smooth_points_bilateral": lambda: od.smooth_points_bilateral(
            points_wp, points_wp, neighbor_idx_wp, 0.1, 0.1
        ),
        "point_covariances": lambda: od.point_covariances(points_wp, neighbor_idx_wp),
        "point_frames": lambda: od.point_frames(points_wp, neighbor_idx_wp),
        "local_triangulation": lambda: od.local_triangulation(points_wp, neighbor_idx_wp),
        "point_boundary_mask": lambda: od.point_boundary_mask(
            points_wp, points_wp, neighbor_idx_wp
        ),
    }
    result = calls[function]()
    outputs = result if isinstance(result, tuple) else (result,)
    for output in cast("tuple[wp.array[wp.vec3], ...]", outputs):
        assert output.size == 0


def _cloud_with_outliers(seed: int = 3, n_inliers: int = 400, n_outliers: int = 15) -> np.ndarray:
    """Build a tight Gaussian blob plus far stragglers, which land last in the array."""
    rng = np.random.default_rng(seed)
    return np.vstack([rng.normal(size=(n_inliers, 3)), rng.normal(scale=6.0, size=(n_outliers, 3))])


def _loop_reference(points_np: np.ndarray, k: int, scale: float = 3.0) -> np.ndarray:
    """LoOP scores (Kriegel et al.) via scipy, the float64 oracle for the Warp implementation."""
    from scipy.spatial import cKDTree
    from scipy.special import erf

    distance_np, idx_np = cKDTree(points_np).query(points_np, k=k)
    sigma_np = np.sqrt(np.mean(distance_np**2, axis=1))
    plof_np = sigma_np / sigma_np[idx_np].mean(axis=1) - 1.0
    normalizer = scale * np.sqrt((plof_np**2).mean())
    return np.maximum(0.0, erf(plof_np / (normalizer * np.sqrt(2.0))))


def _vcg_loop_score(probability_np: np.ndarray, scale: float = 3.0) -> np.ndarray:
    """
    Re-score LoOP probabilities the way VCG's ``OutlierRemoval::ComputeLoOPScore`` does.

    ``probability = erf(plof / (scale * rms * sqrt(2)))`` is inverted to ``v = plof / (rms *
    sqrt(2))``, which VCG feeds, with no ``scale``, to the Abramowitz-Stegun ``erf`` polynomial
    with its fourth power missing: ``1 - 1 / (1 + a1 v + a2 v^2 + a3 v^3 + a4 v^4)``. A zero
    probability is a non-positive PLOF, which VCG clamps to zero too.
    """
    from scipy.special import erfinv

    value_np = scale * erfinv(probability_np.astype(np.float64))
    denominator_np = (
        1.0 + 0.278393 * value_np + 0.230389 * value_np**2 + 0.000972 * value_np**3
    ) + 0.078108 * value_np**4
    return np.where(probability_np > 0.0, np.maximum(0.0, 1.0 - 1.0 / denominator_np), 0.0)


@pytest.mark.parity("outlier_probability", "pymeshlab")
def test_outlier_probability_ranks_the_planted_outliers(device: str) -> None:
    """
    Class A against a float64 scipy port of LoOP; Class B against MeshLab's per-vertex score.

    The scores match the [`_loop_reference`] oracle element-wise (measured 2.6e-07), and the 15
    planted outliers must then score highest.

    ``compute_selection_point_cloud_outliers`` leaves its score on the mesh as the
    ``outlierScore`` vertex attribute, so MeshLab is compared per point rather than as a selected
    set. The named transform is [`_vcg_loop_score`]: VCG's ``ComputeLoOPScore`` computes the same
    ``sigma`` and PLOF over the same self-inclusive ``k`` nearest neighbours, but normalizes without
    LoOP's ``lambda = 3`` and replaces ``erf`` by an Abramowitz-Stegun polynomial missing its fourth
    power -- a defect in VCG, not a convention, so ordito keeps the published formula. Re-scored
    that way, ordito's probabilities equal MeshLab's attribute to **3.2e-07** (both devices),
    against the ``1e-5`` bound; a float64 scipy PLOF under the same transform reproduces it to
    7.8e-09. The diagnosis was re-measured against the attribute on three seeds: the recorded
    VCG form matches to 1.2e-09-1.7e-08, while the published score (0.076-0.080 off), ``erf``
    without ``lambda`` (0.47), the complete fourth-power polynomial without ``lambda`` (0.47) and
    the defective polynomial *with* ``lambda`` (0.54) all miss. The selection at ``propthreshold``
    then follows exactly, and holds points the
    published score keeps below 0.8 (the two scales differ), which is the non-vacuity check on the
    transform.
    """
    k = 32
    n_inliers, n_outliers = 400, 15
    points_np = _cloud_with_outliers(n_inliers=n_inliers, n_outliers=n_outliers)

    points_wp = points_to_warp(points_np, device)
    neighbor_idx_wp, neighbor_distance_wp = od_neighbors.query_nearest(
        points_wp, points_wp, k=k, backend="bvh"
    )
    probability_np = od.outlier_probability(neighbor_idx_wp, neighbor_distance_wp).numpy()
    assert np.allclose(probability_np, _loop_reference(points_np, k), rtol=1e-5, atol=1e-5)
    ranked = np.argsort(-probability_np)
    assert set(ranked[:n_outliers].tolist()) == set(range(n_inliers, n_inliers + n_outliers))

    meshset_pml = ml.MeshSet()
    meshset_pml.add_mesh(ml.Mesh(np.ascontiguousarray(points_np, dtype=np.float64)))
    meshset_pml.compute_selection_point_cloud_outliers(propthreshold=0.8, knearest=k)
    mesh_pml = meshset_pml.current_mesh()
    score_pml = mesh_pml.vertex_custom_scalar_attribute_array("outlierScore")
    selected_pml = mesh_pml.vertex_selection_array()

    rescored_np = _vcg_loop_score(probability_np)
    assert 0 < int((score_pml > 0.0).sum()) < points_np.shape[0]  # non-vacuity: a real split
    assert np.allclose(rescored_np, score_pml, rtol=1e-5, atol=1e-5)
    assert np.array_equal(selected_pml, rescored_np > 0.8)
    assert (selected_pml & (probability_np <= 0.8)).any()  # the two scales differ


@pytest.mark.parity("statistical_outlier_mask", "open3d")
def test_statistical_outlier_mask_matches_open3d(device: str) -> None:
    """
    Class B (mask inversion): Open3D returns the indices it *keeps*, so they are inverted.

    Both sides use the same ``k`` and ``std_ratio`` and the same planted cloud, so the
    comparison is exact on the mask -- the transform is only that Open3D reports the
    complement.
    """
    k, std_ratio = 20, 2.0
    points_np = _cloud_with_outliers()

    pcd = points_to_open3d(points_np)
    _kept, keep_indices = pcd.remove_statistical_outlier(nb_neighbors=k, std_ratio=std_ratio)
    outlier_o3d = np.ones(points_np.shape[0], dtype=bool)
    outlier_o3d[np.asarray(keep_indices)] = False

    points_wp = points_to_warp(points_np, device)
    _idx, neighbor_distance_wp = od_neighbors.query_nearest(
        points_wp, points_wp, k=k, backend="bvh"
    )
    outlier_wp = od.statistical_outlier_mask(neighbor_distance_wp, std_ratio=std_ratio)
    assert np.array_equal(outlier_wp.numpy().astype(bool), outlier_o3d)


@pytest.mark.parity(
    "statistical_outlier_mask",
    "meshlib",
    benchmarked=False,
    reason="findOutliers is a different criterion, not a different tuning: its four modes are "
    "connectivity- and normal-based (SmallComponents, WeaklyConnected, FarSurface, AwayNormal) "
    "where statistical_outlier_mask is a z-score on the k-NN mean distance, and it takes a radius "
    "where ordito takes a neighbour count. Timing them against each other would price two "
    "different questions -- measured on a planted cloud, SmallComponents flags 26 points to "
    "ordito's 13 while both contain all 15 planted outliers. open3d's remove_statistical_outlier "
    "is the same z-score and carries the timed row; the comparison here is what MeshLib can still "
    "say about the answer.",
)
def test_statistical_outlier_mask_matches_meshlib(device: str) -> None:
    """
    Class C (recall and containment): MeshLib's criterion is stricter, and strictly wider.

    ``findOutliers`` with ``OutlierTypeMask.SmallComponents`` labels a point an outlier when its
    connected component under a radius graph is small, which is a different question from a z-score
    on the k-NN mean distance -- so there is no correspondence to compare and the statistic is what
    each finds. On the planted cloud MeshLib finds **all 15** seeded outliers and ordito **13** of
    them (the z-score misses rows 404 and 406, as Open3D's identical rule does), and ordito's 13
    flagged points are a **subset** of MeshLib's 26: it is the more conservative of the two, with
    zero false positives against MeshLib's 11. Both devices measure the same sets.

    **Bug class excluded:** a detector that flags the wrong points, or flags on the wrong scale --
    containment is what a looser threshold cannot fake, since a mask that grew arbitrarily would
    break the subset relation in the other direction. **Mutation probe, measured:** shuffling
    ordito's mask drops the element-wise agreement from 0.969 to 0.906 -- too thin a margin to
    assert on, which is exactly why the assert is recall plus containment rather than agreement.

    **The default mask is unusable and crashes**: ``FindOutliersParams.mask`` defaults to ``All``,
    which includes ``AwayNormal``, and that criterion **segfaults** on a cloud carrying no normals
    -- no exception, no traceback. The mode is always set explicitly here.
    """
    k, std_ratio = 20, 2.0
    points_np = _cloud_with_outliers()
    n_outliers = 15
    planted_np = np.zeros(points_np.shape[0], dtype=bool)
    planted_np[-n_outliers:] = True

    points_wp = points_to_warp(points_np, device)
    _idx_wp, neighbor_distance_wp = od_neighbors.query_nearest(
        points_wp, points_wp, k=k, backend="bvh"
    )
    outlier_wp = od.statistical_outlier_mask(neighbor_distance_wp, std_ratio=std_ratio).numpy()

    cloud_ml = points_to_meshlib(points_np)
    params_ml = mm.FindOutliersParams()
    params_ml.radius = 1.0
    params_ml.mask = mm.OutlierTypeMask.SmallComponents  # ``All`` segfaults without normals
    outlier_ml = meshlib_bitset_to_numpy(mm.findOutliers(cloud_ml, params_ml), points_np.shape[0])

    assert (
        outlier_ml.sum() < 0.1 * points_np.shape[0]
    )  # non-vacuity: not "everything is an outlier"
    assert (outlier_ml & planted_np).sum() == n_outliers  # the reference found every planted one
    assert (outlier_wp & planted_np).sum() >= n_outliers - 2
    assert not (outlier_wp & ~planted_np).any()  # and no false positive
    assert (outlier_wp & ~outlier_ml).sum() == 0  # ordito's set is contained in MeshLib's


def test_statistical_outlier_mask_flags_coincident_and_empty_rows_below_two_counted(
    device: str,
) -> None:
    """
    Not a library comparison: the docstring's own guarantee, at the input it used to skip.

    The docstring promises "a point with an empty or fully coincident neighbourhood is marked as
    an outlier" unconditionally, but the ``counted < 2`` early return (guarding the cloud
    deviation's ``ddof=1`` division) used to return an all-``False`` mask whenever at most one row
    in the whole cloud had any finite neighbour distance -- silently dropping that guarantee
    instead of applying the two-thirds of ``is_statistical_outlier``'s predicate
    (``count == 0 or mean_distance <= 0.0``) that needs no cloud statistic at all. Three rows here:
    one fully coincident (every neighbour at distance 0), two fully empty (every slot ``inf``) --
    every one of the three must read ``True``.
    """
    neighbor_distance_wp = odt.as_array2d(
        wp.array(np.array([[0.0], [np.inf], [np.inf]], dtype=np.float32), device=device), wp.float32
    )
    outlier_wp = od.statistical_outlier_mask(neighbor_distance_wp).numpy()
    assert np.array_equal(outlier_wp, np.array([True, True, True]))


@pytest.mark.parity("radius_outlier_mask", "open3d")
def test_radius_outlier_mask_matches_open3d(device: str) -> None:
    """
    Class B (reference entry point): Open3D's own rule, evaluated through its tree *serially*.

    ``remove_radius_outlier`` is the obvious oracle and it is **nondeterministic**: it shares one
    ``KDTreeFlann`` across an OpenMP loop whose radius search is not thread-safe under that sharing,
    and eight repetitions of a 500-point cloud returned three distinct keep sets (43 / 44 / 45
    points), differing by one or two points each. So the comparison goes through the same tree one
    query at a time and applies the filter's own published rule -- ``count > nb_points``, self
    counted -- which reproduces this function's mask **exactly** here. That is the named transform.

    Parametrized over three thresholds so the mask is neither all-``True`` nor all-``False``, which
    a constant answer would otherwise pass, and the counts themselves are cross-checked against the
    same tree so a wrong count cannot cancel against a wrong comparison.
    """
    radius = 0.15
    rng = np.random.default_rng(0)
    points_np = rng.random((500, 3)).astype(np.float32).astype(np.float64)

    cloud_o3d = points_to_open3d(points_np)
    tree_o3d = o3d.geometry.KDTreeFlann(cloud_o3d)
    count_o3d = np.array(
        [tree_o3d.search_radius_vector_3d(cloud_o3d.points[i], radius)[0] for i in range(500)]
    )

    points_wp = points_to_warp(points_np, device)
    count_wp = od_neighbors.query_ball_count(points_wp, points_wp, radius)
    assert np.array_equal(count_wp.numpy(), count_o3d)

    grid_wp = od_neighbors.hashgrid_from_points(points_wp, radius)
    for min_neighbors in (3, 6, 12):
        outlier_o3d = count_o3d <= min_neighbors
        # non-vacuity: this threshold splits the cloud rather than condemning or sparing all of it
        assert 0 < outlier_o3d.sum() < 500
        outlier_wp = od.radius_outlier_mask(points_wp, radius, min_neighbors)
        assert np.array_equal(outlier_wp.numpy().astype(bool), outlier_o3d)
        # A caller's grid, built once for the sweep, gives the same mask.
        gridded_wp = od.radius_outlier_mask(points_wp, radius, min_neighbors, grid=grid_wp)
        assert np.array_equal(gridded_wp.numpy().astype(bool), outlier_o3d)


def _scan_with_outliers(seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a noisy unit-sphere scan with each kind of outlier ``findOutliers`` looks for.

    Spikes pushed off the surface along their normals (both sides), stray clusters of 3, 12 and 25
    points and 20 scattered points; 40 normals flipped and 40 random. The sphere's spacing is
    about 0.06, so a radius of 0.1 holds a few neighbours a point.
    """
    rng = np.random.default_rng(seed)
    sphere_np = od_creation.icosphere(subdivisions=4)[0].numpy().astype(np.float64)
    normals_np = sphere_np / np.linalg.norm(sphere_np, axis=1, keepdims=True)
    points_np = sphere_np + rng.normal(scale=0.003, size=sphere_np.shape)
    spikes = rng.choice(len(points_np), 30, replace=False)
    points_np[spikes] += normals_np[spikes] * rng.uniform(-0.08, 0.08, size=(30, 1))
    normals_np[rng.choice(len(points_np), 40, replace=False)] *= -1.0
    normals_np[rng.choice(len(points_np), 40, replace=False)] = rng.normal(size=(40, 3))
    clusters_np = np.vstack(
        [
            np.asarray(center) + rng.normal(scale=0.02, size=(size, 3))
            for center, size in (
                ([2.0, 0.0, 0.0], 3),
                ([0.0, 2.2, 0.0], 12),
                ([0.0, 0.0, -2.0], 25),
            )
        ]
    )
    points_np = np.vstack([points_np, clusters_np, rng.normal(scale=3.0, size=(20, 3))])
    normals_np = np.vstack([normals_np, rng.normal(size=(len(clusters_np) + 20, 3))])
    normals_np /= np.linalg.norm(normals_np, axis=1, keepdims=True)
    return points_np.astype(np.float32), normals_np.astype(np.float32)


def _find_outliers_meshlib(
    points_np: np.ndarray,
    normals_np: np.ndarray,
    radius: float,
    mask: mm.OutlierTypeMask,
    **finder: float,
) -> np.ndarray:
    """``findOutliers`` for one criterion, its ``OutlierParams`` set from ``finder``."""
    cloud_ml = points_to_meshlib(points_np, normals_np)
    params_ml = mm.FindOutliersParams()
    params_ml.radius = radius
    params_ml.mask = mask
    for name, value in finder.items():
        setattr(params_ml.finderParams, name, value)
    return meshlib_bitset_to_numpy(mm.findOutliers(cloud_ml, params_ml), points_np.shape[0])


@pytest.mark.parametrize("max_neighbors", [3, 5])
@pytest.mark.parity(
    "radius_outlier_mask",
    "meshlib",
    benchmarked=False,
    reason=(
        "findOutliers runs every criterion's ball query in one prepare pass, so a "
        "WeaklyConnected row would time a search shared with criteria radius_outlier_mask does "
        "not compute; its own groups (cluster_outlier_mask, plane_outlier_mask, "
        "normal_outlier_mask) carry the timed rows"
    ),
)
def test_radius_outlier_mask_matches_meshlib(device: str, max_neighbors: int) -> None:
    """
    Class A: MeshLib's ``WeaklyConnected`` criterion is this mask at ``min_neighbors - 1``.

    ``findOutliers`` flags a point with at most ``maxNeighbors`` *other* points in its inclusive
    ball; this function counts the point itself, so ``min_neighbors = maxNeighbors + 1``.
    """
    points_np, normals_np = _scan_with_outliers()
    outlier_ml = _find_outliers_meshlib(
        points_np, normals_np, 0.1, mm.OutlierTypeMask.WeaklyConnected, maxNeighbors=max_neighbors
    )
    assert 0 < outlier_ml.sum() < 0.5 * points_np.shape[0]  # non-vacuity
    outlier_wp = od.radius_outlier_mask(points_to_warp(points_np, device), 0.1, max_neighbors + 1)
    assert np.array_equal(outlier_wp.numpy(), outlier_ml)


@pytest.mark.parametrize("max_cluster_size", [5, 20])
@pytest.mark.parity("cluster_outlier_mask", "meshlib")
def test_cluster_outlier_mask_matches_meshlib(device: str, max_cluster_size: int) -> None:
    """
    Class A: MeshLib's ``SmallComponents`` criterion, the same radius-graph clusters.

    The planted clusters of 3, 12 and 25 points sit on either side of the two sizes, so each size
    flags a different set.
    """
    points_np, normals_np = _scan_with_outliers()
    outlier_ml = _find_outliers_meshlib(
        points_np,
        normals_np,
        0.1,
        mm.OutlierTypeMask.SmallComponents,
        maxClusterSize=max_cluster_size,
    )
    assert 0 < outlier_ml.sum() < 100  # non-vacuity: the stragglers, not the sphere
    outlier_wp = od.cluster_outlier_mask(points_to_warp(points_np, device), 0.1, max_cluster_size)
    assert np.array_equal(outlier_wp.numpy(), outlier_ml)


@pytest.mark.parametrize("max_cluster_size", [5, 20])
@pytest.mark.parity("cluster_outlier_mask", "open3d")
def test_cluster_outlier_mask_matches_open3d(device: str, max_cluster_size: int) -> None:
    """
    Class B (labels to sizes to a mask): Open3D's ``cluster_dbscan`` at ``min_points=1``.

    With ``min_points=1`` every point is a core point, so DBSCAN's clusters are exactly the
    connected components of the radius graph. The named transform reads each point's cluster size
    off the labels and flags it at most ``max_cluster_size``. The planted clusters of 3, 12 and 25
    points sit on either side of the two sizes, so each size flags a different set.

    Open3D's radius search is exclusive at exactly ``eps`` where ordito's link is inclusive; no
    pair of this cloud lies within ``1e-5`` of the radius (measured 7.5e-6 off it at the closest),
    so the comparison does not depend on it, and the tie itself is pinned below.
    """
    points_np, _normals_np = _scan_with_outliers()
    labels_o3d = np.asarray(
        points_to_open3d(points_np.astype(np.float64)).cluster_dbscan(eps=0.1, min_points=1)
    )
    assert labels_o3d.min() == 0  # min_points=1 leaves no noise label
    outlier_o3d = np.bincount(labels_o3d)[labels_o3d] <= max_cluster_size
    assert 0 < outlier_o3d.sum() < 100  # non-vacuity: the stragglers, not the sphere
    outlier_wp = od.cluster_outlier_mask(points_to_warp(points_np, device), 0.1, max_cluster_size)
    assert np.array_equal(outlier_wp.numpy(), outlier_o3d)

    # At a pair exactly ``radius`` apart the two rules part: ordito links it, Open3D does not.
    pair_np = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [5.0, 0.0, 0.0]])
    pair_labels_o3d = np.asarray(points_to_open3d(pair_np).cluster_dbscan(eps=1.0, min_points=1))
    assert np.unique(pair_labels_o3d).shape[0] == 3
    pair_wp = od.cluster_outlier_mask(points_to_warp(pair_np, device), 1.0, 1)
    assert pair_wp.numpy().tolist() == [False, False, True]


@pytest.mark.parametrize("min_height", [0.1, 0.3])
@pytest.mark.parity("plane_outlier_mask", "meshlib")
def test_plane_outlier_mask_matches_meshlib(device: str, min_height: float) -> None:
    """
    Class A: MeshLib's ``FarSurface`` criterion under ``method="meshlib"``.

    MeshLib flags a point whose *signed* distance to its neighbours' plane exceeds
    ``minHeight * radius``, the plane's normal being its covariance eigenvector as its solver signs
    it, so only one side of each plane is flagged; ``method="meshlib"`` reproduces that sign. The
    default, which flags both sides, holds MeshLib's set and more (the spikes go both ways).
    """
    radius = 0.1
    points_np, normals_np = _scan_with_outliers()
    outlier_ml = _find_outliers_meshlib(
        points_np, normals_np, radius, mm.OutlierTypeMask.FarSurface, minHeight=min_height
    )
    assert outlier_ml.sum() > 0  # non-vacuity
    points_wp = points_to_warp(points_np, device)
    one_sided_wp = od.plane_outlier_mask(
        points_wp, radius, min_height * radius, method="meshlib"
    ).numpy()
    assert np.array_equal(one_sided_wp, outlier_ml)
    both_sides_wp = od.plane_outlier_mask(points_wp, radius, min_height * radius).numpy()
    assert not (outlier_ml & ~both_sides_wp).any()
    assert both_sides_wp.sum() > outlier_ml.sum()


@pytest.mark.parametrize("min_angle", [0.5, math.pi / 3.0, 2.0])
@pytest.mark.parity("normal_outlier_mask", "meshlib")
def test_normal_outlier_mask_matches_meshlib(device: str, min_angle: float) -> None:
    """
    Class A: MeshLib's ``AwayNormal`` criterion, the same angle to the neighbours' normal sum.

    The flipped and random normals are flagged at every angle; the three angles move the
    borderline ones of the scattered points, so each flags a different set.
    """
    points_np, normals_np = _scan_with_outliers()
    outlier_ml = _find_outliers_meshlib(
        points_np, normals_np, 0.1, mm.OutlierTypeMask.AwayNormal, minAngle=min_angle
    )
    assert 0 < outlier_ml.sum() < 0.5 * points_np.shape[0]  # non-vacuity
    points_wp = points_to_warp(points_np, device)
    normals_wp = points_to_warp(normals_np, device)
    outlier_wp = od.normal_outlier_mask(points_wp, normals_wp, 0.1, min_angle)
    assert np.array_equal(outlier_wp.numpy(), outlier_ml)
    # A caller's grid, of any cell width, gives the same mask.
    grid_wp = od_neighbors.hashgrid_from_points(points_wp, 0.1)
    gridded_wp = od.normal_outlier_mask(points_wp, normals_wp, 0.1, min_angle, grid=grid_wp)
    assert np.array_equal(gridded_wp.numpy(), outlier_ml)


@pytest.mark.parametrize("function", ["radius", "cluster", "plane", "normal"])
@pytest.mark.parametrize("radius", [0.02, 0.06])
def test_ball_outlier_masks_by_warps(
    device: str, function: str, radius: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the masks read off a warp's balls together are the walks' exactly.

    The walks are the MeshLib and Open3D comparisons' above, whose clouds are too small for the
    warps. The cloud is a noisy cylinder with a dense clump, a sparse half and strays, so balls
    hold from one point to hundreds; every mask flags some points and spares some.
    """
    rng = np.random.default_rng(5)
    n = 9_001
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    height = np.where(rng.random(n) < 0.8, rng.uniform(0.0, 0.7, n), rng.uniform(0.7, 4.0, n))
    normals_np = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], axis=1)
    points_np = 0.4 * normals_np + np.stack([np.zeros(n), np.zeros(n), height], axis=1)
    points_np[:600] = rng.normal([0.4, 0.0, 0.3], 0.01, size=(600, 3))
    points_np += rng.normal(scale=0.004, size=points_np.shape)
    normals_np += rng.normal(scale=0.3, size=normals_np.shape)
    points = points_to_warp(points_np.astype(np.float32), device)
    normals = points_to_warp(normals_np.astype(np.float32), device)
    calls: dict[str, Callable[[], wp.array[wp.bool]]] = {
        "radius": lambda: od.radius_outlier_mask(points, radius, 6),
        "cluster": lambda: od.cluster_outlier_mask(points, radius, 2),
        "plane": lambda: od.plane_outlier_mask(points, radius, 0.003),
        "normal": lambda: od.normal_outlier_mask(points, normals, radius, 0.5),
    }
    by_warps_np, by_walks_np = by_warps_and_by_walks(monkeypatch, calls[function])
    assert np.array_equal(by_warps_np, by_walks_np)
    assert 0 < by_walks_np.sum() < n


@pytest.mark.parametrize(
    ("case", "match"),
    [
        ("cluster_radius", "radius"),
        ("cluster_size", "max_cluster_size"),
        ("plane_height", "height"),
        ("plane_method", "method"),
        ("normal_count", "normals"),
    ],
)
def test_ball_outlier_masks_reject_invalid_arguments(device: str, case: str, match: str) -> None:
    """Not a parity assert: each documented ``ValueError`` is raised."""
    points_np, normals_np = _scan_with_outliers()
    points_wp = points_to_warp(points_np, device)
    calls = {
        "cluster_radius": lambda: od.cluster_outlier_mask(points_wp, 0.0),
        "cluster_size": lambda: od.cluster_outlier_mask(points_wp, 0.1, 0),
        "plane_height": lambda: od.plane_outlier_mask(points_wp, 0.1, -1.0),
        "plane_method": lambda: od.plane_outlier_mask(
            points_wp, 0.1, 0.03, method=cast("Literal['unsigned']", "vtk")
        ),
        "normal_count": lambda: od.normal_outlier_mask(
            points_wp, points_to_warp(normals_np[:10], device), 0.1
        ),
    }
    with pytest.raises(ValueError, match=match):
        calls[case]()


@pytest.mark.parametrize(
    "function",
    ["radius_outlier_mask", "cluster_outlier_mask", "plane_outlier_mask", "normal_outlier_mask"],
)
def test_ball_outlier_masks_of_an_empty_cloud_are_empty(device: str, function: str) -> None:
    """Not a library comparison: an empty cloud has no point to flag or label."""
    points_wp = warp_empty(0, wp.vec3, device)
    calls: dict[str, Callable[[], wp.array[wp.bool] | wp.array[wp.int32]]] = {
        "radius_outlier_mask": lambda: od.radius_outlier_mask(points_wp, 0.1, 2),
        "cluster_outlier_mask": lambda: od.cluster_outlier_mask(points_wp, 0.1),
        "plane_outlier_mask": lambda: od.plane_outlier_mask(points_wp, 0.1, 0.01),
        "normal_outlier_mask": lambda: od.normal_outlier_mask(points_wp, points_wp, 0.1),
    }
    assert calls[function]().size == 0


@pytest.mark.parity(
    "point_finite_mask",
    "open3d",
    benchmarked=False,
    reason="open3d's remove_non_finite_points returns the surviving cloud rather than a mask, so "
    "its side of the point_finite_mask group would be timing the copy out of the cloud, not the "
    "predicate; the group times ordito alone. The comparison is what open3d can still say about "
    "the answer, and it is exact.",
)
def test_point_finite_mask_matches_open3d(device: str) -> None:
    """
    Class B (mask against a kept subset): ``remove_non_finite_points`` returns the surviving cloud.

    The transform is the only one available -- Open3D hands back points, not a mask -- so the kept
    positions are compared against the rows this mask selects, in order. One ``NaN`` and both
    infinities are planted, in each of the three coordinate slots, since a predicate testing only
    ``point[0]`` would pass a single-column probe.
    """
    rng = np.random.default_rng(4)
    points_np = rng.random((40, 3))
    points_np[3, 1] = np.nan
    points_np[7, 0] = np.inf
    points_np[11, 2] = -np.inf
    points_np[19, 2] = np.nan

    kept_o3d = np.asarray(points_to_open3d(points_np).remove_non_finite_points().points)

    points_wp = points_to_warp(points_np, device)
    finite_wp = od.point_finite_mask(points_wp).numpy().astype(bool)

    assert kept_o3d.shape[0] == 36  # non-vacuity: the reference dropped exactly the four planted
    assert np.array_equal(np.flatnonzero(~finite_wp), np.array([3, 7, 11, 19]))
    assert np.allclose(points_np[finite_wp], kept_o3d, rtol=1e-5, atol=1e-5)

    empty_wp = wp.array(np.zeros((0, 3), dtype=np.float32), dtype=wp.vec3, device=device)
    assert od.point_finite_mask(empty_wp).shape == (0,)


@pytest.mark.parity("point_duplicate_mask", "open3d", "meshlib")
def test_point_duplicate_mask_matches_open3d_and_meshlib(device: str) -> None:
    """
    Class B against both references, each a different readout of the same first-occurrence rule.

    **Open3D (mask against a kept subset)**: ``remove_duplicated_points`` returns the deduplicated
    cloud, so the comparison is its rows against the rows the complement of this mask selects --
    which also pins the *first-occurrence* rule, since keeping the last occurrence instead would
    reorder the survivors. ``-0.0`` against ``+0.0`` is planted deliberately: IEEE-754 equality
    holds between them, so the reference merges them and a raw bit-pattern key would not.

    **MeshLib (a representative map against a mask)**: ``map != index`` is exactly this mask.
    ``findSmallestCloseVertices(cloud, 0.0)`` sends every point to the **smallest-indexed** point
    within ``closeDist``, itself when it is the first of its class -- so the two conventions line
    up without a choice being made: the entries it moves are precisely the repeats this flags, and
    the first-occurrence rule is the same one. The ``-0.0`` row is merged with ``+0.0`` there too,
    because their distance is zero.

    ``closeDist=0.0`` is an exact-equality request rather than a degenerate tolerance -- MeshLib's
    test is inclusive at the radius, so a zero radius matches coincident points and nothing else,
    which is what makes it the *same* question ``remove_duplicated_points`` answers rather than
    ``grouping.unique_rows``' bucketed one. ``findCloseVertices`` is the same search returning a
    bitset, but that one flags **both** members of a coincident pair (40 against 20 on a planted
    cloud) and so is not this mask.
    """
    rng = np.random.default_rng(0)
    base_np = rng.random((20, 3)).astype(np.float32)
    points_np = np.concatenate(
        [
            base_np,
            base_np[:5],
            base_np[10:15],
            np.array([[-0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        ]
    )

    kept_o3d = np.asarray(
        points_to_open3d(points_np).remove_duplicated_points().points, dtype=np.float32
    )
    representative_ml = meshlib_indices_to_numpy(
        # MeshLib's stub omits ``VertId.__index__``, which it implements at runtime.
        mm.findSmallestCloseVertices(points_to_meshlib(points_np), 0.0)  # pyright: ignore[reportArgumentType]
    )
    duplicate_ml = representative_ml != np.arange(points_np.shape[0])

    points_wp = points_to_warp(points_np, device)
    duplicate_wp = od.point_duplicate_mask(points_wp).numpy().astype(bool)

    # non-vacuity: 10 repeats plus the second zero row, so both the mask and its complement matter
    assert duplicate_wp.sum() == 11
    assert kept_o3d.shape[0] == 21
    assert duplicate_ml.sum() == 11
    assert np.array_equal(points_np[~duplicate_wp], kept_o3d)
    assert np.array_equal(duplicate_wp, duplicate_ml)


def test_point_duplicate_mask_separates_one_ulp(device: str) -> None:
    """
    Not a library comparison: the guard on the *load-bearing* trick, which no reference can see.

    Open3D works in ``float64``, so a ``float32``-adjacent pair is two distinct positions to it
    whatever this function does — the comparison above cannot tell an exact key from a bucketed one.
    Two coordinates one ULP apart must land in different classes, which is what distinguishes the
    bit-reinterpretation key from ``grouping.unique_rows``' relative bucket: that one merges
    anything within ~2.4e-4 relative and would call all three rows here duplicates.
    """
    one = np.float32(1.0)
    next_one = np.nextafter(one, np.float32(2.0))
    assert one != next_one
    points_np = np.array([[one, 0.0, 0.0], [next_one, 0.0, 0.0], [one, 0.0, 0.0]], dtype=np.float32)

    points_wp = points_to_warp(points_np, device)
    duplicate_wp = od.point_duplicate_mask(points_wp).numpy().astype(bool)

    # row 1 is one ULP away and is its own position; row 2 repeats row 0 exactly
    assert np.array_equal(duplicate_wp, np.array([False, False, True]))

    _unique_bucketed = od_grouping.unique_rows(points_wp)
    assert _unique_bucketed.size == 1  # the bucketed key merges all three


def _position_hash_slot_np(points_np: np.ndarray, mask: int) -> np.ndarray:
    """``kernels.points.position_hash_slot`` in NumPy, to construct colliding positions."""
    bits = points_np.view(np.uint32).astype(np.uint64)
    bits[points_np == 0.0] = 0  # the two zeros fold together
    mult = np.uint64(11400714819323198485)
    with np.errstate(over="ignore"):
        key = ((bits[:, 0] << np.uint64(32)) | bits[:, 1]) ^ (bits[:, 2] * mult)
        h = key * mult
    h ^= h >> np.uint64(32)
    return (h & np.uint64(mask)).astype(np.int64)


def test_point_duplicate_mask_distinct_points_sharing_a_slot(device: str) -> None:
    """
    Not a library comparison: a hash collision between *distinct* positions is not a duplicate.

    The table stores point indices and compares a candidate's bits against the prober's own, so
    two positions landing on one home slot must stay two classes. Four points make an eight-slot
    table; the first two are distinct positions chosen to share a home slot (asserted through a
    NumPy transcription of the hash, so the fixture cannot silently stop colliding), the last two
    repeat them. A mask that trusted the slot would flag rows 1 and 3 alike.
    """
    rng = np.random.default_rng(7)
    candidates_np = rng.random((64, 3)).astype(np.float32)
    slots_np = _position_hash_slot_np(candidates_np, 7)
    first = 0
    second = int(np.flatnonzero(slots_np[1:] == slots_np[first])[0]) + 1
    points_np = candidates_np[[first, second, first, second]]
    assert _position_hash_slot_np(points_np[:2], 7).tolist() == [slots_np[first]] * 2
    assert not np.array_equal(points_np[0], points_np[1])

    duplicate_wp = od.point_duplicate_mask(points_to_warp(points_np, device)).numpy()

    assert np.array_equal(duplicate_wp, np.array([False, False, True, True]))


@pytest.mark.parametrize("n_points", [500, 8000], ids=["small_block", "large_block"])
@pytest.mark.parity("farthest_point_sample", "open3d")
def test_farthest_point_sample_matches_open3d(device: str, n_points: int) -> None:
    """
    Class A (`od.equality.points_allclose`): the same points as ``farthest_point_down_sample``.

    Open3D returns the selected points through ``SelectByIndex``, which emits them in ascending
    index order, so its sequence is not recoverable and only the selected set is comparable: the
    two point sets must be equal up to order, exactly (``SelectByIndex`` copies), and the match is
    a bijection, so a repeated selection cannot hide. The reference's order is asserted ascending,
    which is why order is all that is discarded. The sequence is pinned separately below, against a
    transcription of its own loop. The 8 000-point cloud runs the sweep in the widest block
    (``kernels.points.FARTHEST_BLOCK_LARGE_FROM``).
    """
    rng = np.random.default_rng(0)
    points_np = rng.random((n_points, 3)).astype(np.float32).astype(np.float64)
    cloud_o3d = points_to_open3d(points_np)

    points_wp = points_to_warp(points_np, device)
    for count in (1, 4, 32, 64):
        selected_o3d = np.asarray(cloud_o3d.farthest_point_down_sample(count).points)
        distance_o3d, index_o3d = scipy.spatial.cKDTree(points_np).query(selected_o3d)
        assert np.max(distance_o3d) == 0.0
        # non-vacuity: the reference really returned `count` distinct points, in index order
        assert np.unique(index_o3d).size == count
        assert np.all(np.diff(index_o3d) > 0)

        index_wp = od.farthest_point_sample(points_wp, count).numpy()
        assert od_equality.points_allclose(
            points_to_warp(points_np[index_wp], device),
            points_to_warp(selected_o3d, device),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parity("farthest_point_sample", "pytorch3d")
def test_farthest_point_sample_matches_pytorch3d(device: str) -> None:
    """
    Class A: the greedy **index sequence**, byte-identical, not merely the selected set.

    A strictly stronger oracle than the open3d one above, and worth having for exactly that reason:
    open3d routes every selection through ``SelectByIndex``, which emits survivors in ascending
    index order and destroys the greedy order, so that comparison can only assert set equality.
    pytorch3d returns the indices in the order it picked them. Both libraries and ordito resolve
    an arg-max tie to the lowest index, which is what makes an exact sequence comparison legitimate
    on a cloud that happens to tie.

    ``random_start_point=False`` pins pytorch3d's start to index 0, which is ordito's default.
    """
    rng = np.random.default_rng(7)
    points_np = rng.normal(size=(500, 3)).astype(np.float32)
    _, indices_p3d = p3d_ops.sample_farthest_points(
        points_to_torch(points_np, device), K=8, random_start_point=False
    )
    indices_wp = od.farthest_point_sample(points_to_warp(points_np, device), 8)

    assert indices_p3d.shape == (1, 8)
    assert np.unique(indices_p3d.cpu().numpy()).size == 8
    assert np.array_equal(indices_wp.numpy(), indices_p3d[0].cpu().numpy())


@pytest.mark.parity("farthest_point_sample", "pytorch3d")
def test_farthest_point_sample_rounds_match_pytorch3d(device: str) -> None:
    """
    Class A: the index sequence on a cloud large enough for the multi-block rounds on CUDA.

    ``20 000`` points and ``131`` samples pass both of ``kernels.points.FARTHEST_ROUNDS_FROM``'s
    gates, and ``131`` is not a multiple of ``FARTHEST_ROUNDS_PER_REPLAY``, so the last replayed
    body has an idle tail. The CPU device runs the one-block sweep, against the same reference.
    """
    count = 131
    rng = np.random.default_rng(11)
    points_np = rng.normal(size=(20_000, 3)).astype(np.float32)
    assert points_np.shape[0] >= kernel_points.FARTHEST_ROUNDS_FROM
    assert points_np.shape[0] * count >= kernel_points.FARTHEST_ROUNDS_FROM_WORK
    assert count % kernel_points.FARTHEST_ROUNDS_PER_REPLAY != 0
    _, indices_p3d = p3d_ops.sample_farthest_points(
        points_to_torch(points_np, device), K=count, random_start_point=False
    )
    indices_wp = od.farthest_point_sample(points_to_warp(points_np, device), count)

    assert np.unique(indices_p3d.cpu().numpy()).size == count
    assert np.array_equal(indices_wp.numpy(), indices_p3d[0].cpu().numpy())


def test_farthest_point_sample_rounds_match_one_block(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the multi-block rounds and the one-block sweep, from a non-zero start.

    pytorch3d starts at index 0 only, so this pins ``start`` on the rounds path against the
    one-block sweep, which the transcription below checks from any start. Raising the gate out of
    reach sends the same call to the one-block kernel.
    """
    start = 4_321
    rng = np.random.default_rng(12)
    points_wp = points_to_warp(rng.random((20_000, 3)).astype(np.float32), device)

    rounds_wp = od.farthest_point_sample(points_wp, 131, start=start).numpy()
    monkeypatch.setattr(kernel_points, "FARTHEST_ROUNDS_FROM", 1 << 40)
    one_block_wp = od.farthest_point_sample(points_wp, 131, start=start).numpy()

    assert rounds_wp[0] == start
    assert np.unique(rounds_wp).size == 131
    assert np.array_equal(rounds_wp, one_block_wp)


def _farthest_point_sequence(points_np: np.ndarray, count: int, start: int = 0) -> np.ndarray:
    """
    Open3D's ``FarthestPointDownSample`` loop transcribed, which is the only oracle for the order.

    Strict ``>`` on the running maximum, so the lowest index wins a tie — the convention the packed
    ``atomic_max`` key reproduces.
    """
    selected = []
    distances = np.full(points_np.shape[0], np.inf)
    farthest = start
    for _ in range(count):
        selected.append(farthest)
        squared = ((points_np - points_np[farthest]) ** 2).sum(axis=1)
        distances = np.minimum(distances, squared)
        farthest = int(np.argmax(distances))  # numpy argmax already breaks ties towards low indices
    return np.array(selected, dtype=np.int32)


def test_farthest_point_sample_sequence_and_coverage(device: str) -> None:
    """
    Class A against a transcription of the reference loop, plus the property no reference asserts.

    Two claims the set comparison above cannot make. First the **order**: entry 0 is ``start`` and
    each later entry is the arg-max, tie broken low — compared index for index against the NumPy
    port. Second **coverage monotonicity**: the distance from the cloud to the selected set can only
    shrink as the count grows, which is the defining property of the greedy choice and would break
    under an arg-*min* or a stale distance buffer.
    """
    start = 137
    rng = np.random.default_rng(2)
    points_np = rng.random((400, 3)).astype(np.float32)
    points_wp = points_to_warp(points_np, device)

    index_wp = od.farthest_point_sample(points_wp, 40, start=start).numpy()
    assert np.array_equal(
        index_wp, _farthest_point_sequence(points_np.astype(np.float64), 40, start)
    )

    radii = []
    for count in (4, 10, 40):
        chosen_np = points_np[od.farthest_point_sample(points_wp, count, start=start).numpy()]
        radii.append(
            float(
                np.linalg.norm(points_np[:, None, :] - chosen_np[None, :, :], axis=2)
                .min(axis=1)
                .max()
            )
        )
    assert radii[0] >= radii[1] >= radii[2]


@pytest.mark.parity("vector_angle", "trimesh")
def test_vector_angle(device: str) -> None:
    """
    Class B (input packing): ``trimesh.geometry.vector_angle`` wants the pairs as ``(n, 2, 3)``.

    The named transform is the reshape on the reference side; the values are compared directly.
    Unit vectors on both sides, so this is the angle formula alone rather than a normalization
    test.
    """
    rng = np.random.default_rng(42)
    n = 64
    vecs_a_np = rng.standard_normal((n, 3))
    vecs_a_np /= np.linalg.norm(vecs_a_np, axis=1, keepdims=True)
    vecs_b_np = rng.standard_normal((n, 3))
    vecs_b_np /= np.linalg.norm(vecs_b_np, axis=1, keepdims=True)

    pairs_np = np.stack([vecs_a_np, vecs_b_np], axis=1)
    angles_tm = tm_geometry.vector_angle(pairs_np)

    vecs_a_wp = points_to_warp(vecs_a_np, device)
    vecs_b_wp = points_to_warp(vecs_b_np, device)
    angles_wp = od.vector_angle(vecs_a_wp, vecs_b_wp)
    assert np.allclose(angles_wp.numpy(), angles_tm, rtol=1e-5, atol=1e-5)


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """Draw a random rotation, so no thin direction of a test cloud is a coordinate axis."""
    q_np, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    return q_np


def _hull_cloud(kind: str, n: int, seed: int) -> np.ndarray:
    """
    Build a ``float32`` cloud in general position for the exact hull, by distribution.

    The thin ones are the hard case for a hull: ``disk_*`` and ``slab_*`` are a unit disk and a
    unit square of thickness ``1e-6``, rotated and moved off the origin so the thinness
    is in no coordinate, and ``noisy_plane`` is a scanned flat patch, a plane with ``1e-5`` normal
    noise. At ``1e-6`` the thickness is two ``float32`` ulps of the coordinates.
    """
    rng = np.random.default_rng(seed)
    offset_np = np.array([3.0, -2.0, 5.0])
    if kind == "gaussian":
        points_np = rng.standard_normal((n, 3))
    elif kind == "sphere":
        points_np = rng.standard_normal((n, 3))
        points_np /= np.linalg.norm(points_np, axis=1, keepdims=True)
    elif kind.startswith("disk"):
        radius_np, angle_np = np.sqrt(rng.random(n)), 2.0 * np.pi * rng.random(n)
        thickness = float(kind.split("_")[1])
        points_np = np.column_stack(
            [
                radius_np * np.cos(angle_np),
                radius_np * np.sin(angle_np),
                thickness * (rng.random(n) - 0.5),
            ]
        )
        points_np = points_np @ _rotation(rng) + offset_np
    elif kind.startswith("slab"):
        thickness = float(kind.split("_")[1])
        points_np = np.column_stack([rng.random(n), rng.random(n), thickness * rng.random(n)])
        points_np = points_np @ _rotation(rng) + offset_np
    else:  # noisy_plane
        points_np = np.column_stack([2.0 * rng.random(n), rng.random(n), 1e-5 * rng.normal(size=n)])
        points_np = points_np @ _rotation(rng) + offset_np
    return points_np.astype(np.float32)


def _assert_convex_hull_of(points_np: np.ndarray, faces_np: np.ndarray) -> None:
    """
    Assert ``faces_np`` is the boundary of a convex polytope wound outward that holds every point.

    A closed 2-manifold (every directed edge once, its reverse present) of genus 0 with
    ``2 * n_vertices - 4`` faces, every face's plane leaving all points beneath it and every edge's
    far vertex beneath the face across. The plane tests run in ``float64`` on ``float32`` points,
    so their only error is ``float64`` rounding; the tolerance is a thousand times that.
    """
    triangles_np = faces_np.reshape(-1, 3).astype(np.int64)
    edges_np = triangles_np[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    keys_np = edges_np[:, 0] * len(points_np) + edges_np[:, 1]
    reverse_np = edges_np[:, 1] * len(points_np) + edges_np[:, 0]
    assert np.unique(keys_np).shape[0] == keys_np.shape[0]
    assert np.isin(reverse_np, keys_np).all()
    n_vertices = np.unique(triangles_np).shape[0]
    assert triangles_np.shape[0] == 2 * n_vertices - 4

    points64_np = points_np.astype(np.float64)
    corner_np = points64_np[triangles_np]
    normal_np = np.cross(corner_np[:, 1] - corner_np[:, 0], corner_np[:, 2] - corner_np[:, 0])
    normal_np /= np.linalg.norm(normal_np, axis=1, keepdims=True)
    scale = float(np.abs(points64_np).max())
    for start in range(0, len(points64_np), 4096):
        chunk_np = points64_np[start : start + 4096]
        height_np = np.einsum("pk,fk->pf", chunk_np, normal_np)
        height_np -= np.einsum("fk,fk->f", corner_np[:, 0], normal_np)[None]
        assert height_np.max() < 1e-13 * scale


@pytest.mark.parametrize("kind", ["gaussian", "sphere", "disk_1e-6", "slab_1e-6", "noisy_plane"])
@pytest.mark.parity("convex_hull", "scipy")
def test_convex_hull_matches_scipy(device: str, kind: str) -> None:
    """
    Class A on the vertex set, Class B on the faces, against [`scipy.spatial.ConvexHull`][].

    In general position the hull's triangulation is unique, so the faces must equal qhull's
    ``simplices`` as a set of triangles; the named transform is sorting each triangle's corners,
    because qhull winds its simplices arbitrarily. Ordito's winding is checked on its own, by the
    convexity invariants. The thin disks and slabs are the near-planar cases: at ``1e-6`` the cloud
    is two ``float32`` ulps thick, where a tolerance-based predicate either merges the two faces or
    flips their orientation, and an exact one must still find every rim vertex of both.
    """
    points_np = _hull_cloud(kind, 4000, seed=21)
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64))
    assert hull_scipy.vertices.shape[0] > 30

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy()
    assert set(np.unique(faces_np).tolist()) == set(hull_scipy.vertices.tolist())
    assert np.array_equal(
        lexsort_rows(np.sort(faces_np.reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(hull_scipy.simplices, axis=1)),
    )
    _assert_convex_hull_of(points_np, faces_np)


def test_convex_hull_of_a_large_far_cloud_matches_scipy(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A against [`scipy.spatial.ConvexHull`][], through the prefiltered path.

    From ``2**22`` points ``convex_hull`` drops the points ``convex_superset_mask`` certifies
    interior before growing; the gate is lowered here so a 300 k cloud takes that path, which must
    still find every hull vertex. The cloud sits ``1e3`` from the origin: the filter's plane test
    once rounded on raw coordinates there and dropped true hull vertices.
    """
    monkeypatch.setattr(od, "_HULL_PREFILTER_FROM", 1 << 18)
    points_np = (_cloud("ball", 300_000, seed=26) + 1e3).astype(np.float32)
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64))
    assert len(hull_scipy.vertices) > 1000

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy()
    assert set(np.unique(faces_np).tolist()) == set(hull_scipy.vertices.tolist())
    assert np.array_equal(
        lexsort_rows(np.sort(faces_np.reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(hull_scipy.simplices, axis=1)),
    )


def test_convex_hull_of_a_sphere_outgrowing_its_first_face_tables_matches_scipy(
    device: str,
) -> None:
    """
    Class A on the vertex set, Class B (sorted corners) on the faces, against qhull.

    The growth starts with tables for ``2**13`` faces; 6 000 points on a sphere are all hull
    vertices, so their ``2 * 6 000 - 4`` faces outgrow those tables mid-growth and the surface is
    copied into wider ones, which must lose no face, flag or dirty mark: the hull must still be
    qhull's, triangle for triangle.
    """
    points_np = _hull_cloud("sphere", 6000, seed=27)
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64))
    assert hull_scipy.simplices.shape[0] > 1 << 13  # non-vacuity: past the first tables

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy()
    assert set(np.unique(faces_np).tolist()) == set(hull_scipy.vertices.tolist())
    assert np.array_equal(
        lexsort_rows(np.sort(faces_np.reshape(-1, 3), axis=1)),
        lexsort_rows(np.sort(hull_scipy.simplices, axis=1)),
    )
    _assert_convex_hull_of(points_np, faces_np)


@pytest.mark.parity("convex_hull", "trimesh", "open3d", "pymeshlab")
def test_convex_hull_matches_the_qhull_mesh_wrappers(device: str) -> None:
    """
    Class A (`od.equality.meshes_allclose`): the hull mesh is trimesh's, Open3D's and MeshLab's.

    All three return the hull as a compacted mesh where ordito returns faces over the input cloud,
    so ordito's faces are read as the mesh over the points they name. On a cloud in general position
    the hull's triangulation is unique, and each wrapper's mesh must then be ordito's exactly, up to
    vertex numbering, face order and face rotation: the same vertices (qhull copies the
    coordinates), the same triangles and the same outward winding. They all run qhull, so this is
    three wrappers' bookkeeping checked against one answer.
    """
    points_np = _hull_cloud("gaussian", 2000, seed=22).astype(np.float64)

    mesh_tm = tm.PointCloud(points_np).convex_hull
    mesh_o3d, _kept = points_to_open3d(points_np).compute_convex_hull()
    meshset_pml = points_to_pymeshlab(points_np)
    meshset_pml.generate_convex_hull()
    hulls = {
        "trimesh": (mesh_tm.vertices, mesh_tm.faces),
        "open3d": (np.asarray(mesh_o3d.vertices), np.asarray(mesh_o3d.triangles)),
        "pymeshlab": (
            meshset_pml.current_mesh().vertex_matrix(),
            meshset_pml.current_mesh().face_matrix(),
        ),
    }

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy().reshape(-1, 3)
    used_np, hull_faces_np = np.unique(faces_np, return_inverse=True)
    assert len(used_np) > 20
    hull_vertices_wp, hull_faces_wp = numpy_to_warp(
        points_np[used_np], hull_faces_np.reshape(-1, 3), device
    )
    for name, (vertices_ref, faces_ref) in hulls.items():
        assert len(faces_ref) == 2 * len(vertices_ref) - 4, name  # non-vacuity: a closed hull
        vertices_ref_wp, faces_ref_wp = numpy_to_warp(vertices_ref, faces_ref, device)
        assert od_equality.meshes_allclose(
            hull_vertices_wp, hull_faces_wp, vertices_ref_wp, faces_ref_wp, rtol=0.0, atol=0.0
        ), name


@pytest.mark.parity("convex_hull", "meshlib", "pyvista")
def test_convex_hull_matches_meshlib_and_pyvista(device: str) -> None:
    """
    Class A (`od.equality.meshes_allclose`): the hull mesh is MeshLib's and VTK's.

    MeshLib's ``makeConvexHull(PointCloud)`` and pyvista's ``PolyData.convex_hull()`` both return
    the hull as a compacted mesh of copied points, where ordito returns faces over the input cloud,
    so ordito's faces are read as the mesh over the points they name. On a cloud in general
    position the triangulation is unique, and each mesh must be ordito's exactly up to vertex
    numbering, face order and face rotation, outward winding included. The cloud is
    ``float32``-exact, so MeshLib's ``float32`` copy of the points loses nothing. Neither runs
    qhull: MeshLib builds its own hull (``MRConvexHull.cpp``) and pyvista 0.49 calls VTK 9.7's
    ``vtkConvexHull`` (it falls back to scipy's qhull only below VTK 9.7), so these are two
    answers independent of the qhull wrappers above.
    """
    points_np = _hull_cloud("gaussian", 2000, seed=23).astype(np.float64)

    hull_ml = meshlib_to_trimesh(mm.makeConvexHull(points_to_meshlib(points_np)))
    hull_pv = pv.PolyData(points_np).convex_hull()
    assert hull_pv.is_all_triangles
    hulls = {
        "meshlib": (hull_ml.vertices, hull_ml.faces),
        "pyvista": (np.asarray(hull_pv.points), hull_pv.faces.reshape(-1, 4)[:, 1:]),
    }

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy().reshape(-1, 3)
    used_np, hull_faces_np = np.unique(faces_np, return_inverse=True)
    assert len(used_np) > 20
    hull_vertices_wp, hull_faces_wp = numpy_to_warp(
        points_np[used_np], hull_faces_np.reshape(-1, 3), device
    )
    for name, (vertices_ref, faces_ref) in hulls.items():
        assert len(faces_ref) == 2 * len(vertices_ref) - 4, name  # non-vacuity: a closed hull
        vertices_ref_wp, faces_ref_wp = numpy_to_warp(vertices_ref, faces_ref, device)
        assert od_equality.meshes_allclose(
            hull_vertices_wp, hull_faces_wp, vertices_ref_wp, faces_ref_wp, rtol=0.0, atol=0.0
        ), name


def _degenerate_hull_cloud(kind: str) -> np.ndarray:
    """
    Build a cloud whose hull facets hold many exactly coplanar, collinear or coincident points.

    The lattices put integer points on every facet and edge of a cube or an octahedron (the
    octahedron's facets lie on no coordinate plane); ``prism`` stacks 16 identical rings of 96
    points, so the side facets are vertical strips with 14 collinear points on each edge; the
    pyramid has 4 000 points on its base; ``duplicates`` repeats 40 points 50 times each.
    """
    rng = np.random.default_rng(23)
    if kind == "cube_lattice":
        grid_np = np.stack(np.meshgrid(*[np.arange(9)] * 3, indexing="ij"), -1).reshape(-1, 3)
        return grid_np.astype(np.float32)
    if kind == "octahedron_lattice":
        grid_np = np.stack(np.meshgrid(*[np.arange(-8, 9)] * 3, indexing="ij"), -1).reshape(-1, 3)
        return grid_np[np.abs(grid_np).sum(axis=1) <= 8].astype(np.float32)
    if kind == "prism":
        angle_np = 2.0 * np.pi * np.arange(96) / 96
        ring_np = np.column_stack([np.cos(angle_np), np.sin(angle_np)])
        return np.vstack(
            [np.column_stack([ring_np, np.full(96, z)]) for z in np.linspace(0.0, 1.0, 16)]
        ).astype(np.float32)
    if kind == "pyramid":
        base_np = np.column_stack([rng.random(4000), rng.random(4000), np.zeros(4000)])
        return np.vstack([base_np, [[0.5, 0.5, 1.0]]]).astype(np.float32)
    distinct_np = rng.standard_normal((40, 3))
    return distinct_np[rng.integers(0, 40, 2000)].astype(np.float32)


@pytest.mark.parametrize(
    "kind", ["cube_lattice", "octahedron_lattice", "prism", "pyramid", "duplicates"]
)
def test_convex_hull_degenerate_input_matches_scipy(device: str, kind: str) -> None:
    """
    Class B: the same hull vertex *positions* and volume as [`scipy.spatial.ConvexHull`][].

    Positions rather than indices are the named transform: of coincident points qhull and ordito
    may keep different copies. The faces are not compared -- a facet with more than three corners
    has many triangulations -- but they must still bound a convex polytope holding every point. A
    point lying exactly on a facet or an edge is never a vertex: on the lattices those are all but
    the corners, on the prism all but the top and bottom rings.
    """
    points_np = _degenerate_hull_cloud(kind)
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64))

    faces_np = od.convex_hull(points_to_warp(points_np, device)).numpy()
    vertices_np = np.unique(points_np[np.unique(faces_np)], axis=0)
    assert np.array_equal(vertices_np, np.unique(points_np[hull_scipy.vertices], axis=0))
    corner_np = points_np.astype(np.float64)[faces_np.reshape(-1, 3)]
    volume = np.einsum("ij,ij->", corner_np[:, 0], np.cross(corner_np[:, 1], corner_np[:, 2])) / 6
    assert np.isclose(volume, hull_scipy.volume, rtol=1e-6)
    _assert_convex_hull_of(points_np, faces_np)


@pytest.mark.parametrize(
    "kind", ["cube_lattice", "octahedron_lattice", "prism", "pyramid", "duplicates", "large ball"]
)
def test_hull_vertex_mask_is_the_hulls_vertices(
    device: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    Ordito against ordito: ``point_visible_mask``'s vertices are ``convex_hull``'s, facet for facet.

    The mask passes over the points on a facet or an edge where ``convex_hull`` rebuilds the
    surface without them, so the clouds are those that have such points, and one that goes through
    the filter of large clouds, whose survivors are numbered apart. Of coincident points the two
    may keep different copies, so positions are compared.
    """
    if kind == "large ball":
        monkeypatch.setattr(od, "_HULL_PREFILTER_FROM", 1)
        points_np = np.random.default_rng(5).standard_normal((3000, 3)).astype(np.float32)
    else:
        points_np = _degenerate_hull_cloud(kind)
    points_wp = points_to_warp(points_np, device)
    mask_np = od._hull_vertex_mask(points_wp).numpy()  # pyright: ignore[reportPrivateUsage]
    vertices_np = np.unique(od.convex_hull(points_wp).numpy())
    assert 0 < mask_np.sum() == vertices_np.size < points_np.shape[0]
    assert np.array_equal(
        np.unique(points_np[mask_np], axis=0), np.unique(points_np[vertices_np], axis=0)
    )


@pytest.mark.parity("convex_hull", "manifold3d")
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_convex_hull_matches_manifold3d(device: str, seed: int) -> None:
    """
    The compacted hull is Manifold's ``hull_points``, up to numbering.

    Class A through ``equality.meshes_allclose``: the same extreme points and triangles, where
    Manifold lays them out in Morton order and starts each face at QuickHull's corner. Clouds in
    general position, of 10 to 2 000 points and varied aspect.
    """
    rng = np.random.default_rng(seed)
    points_np = rng.normal(size=(int(rng.integers(10, 2000)), 3)) * rng.uniform(0.3, 3.0, 3)
    points_np = points_np.astype(np.float32)
    points = wp.array(points_np, dtype=wp.vec3, device=device)
    vertices, faces, _ = od_repair.remove_unreferenced_vertices(points, od.convex_hull(points))
    hull_m3 = m3.Manifold.hull_points(points_np.astype(np.float64)).to_mesh()
    assert len(hull_m3.vert_properties) < len(points_np)
    assert od_equality.meshes_allclose(
        vertices,
        faces,
        wp.array(np.array(hull_m3.vert_properties)[:, :3], dtype=wp.vec3, device=device),
        wp.array(np.array(hull_m3.tri_verts, dtype=np.int32).reshape(-1), device=device),
    )


def test_convex_hull_of_a_symmetric_cloud(device: str) -> None:
    """
    Class A: every icosphere vertex is a hull vertex, as qhull finds.

    A guard for the kernel point. The icosphere is symmetric under the coordinate mirrors, so the
    centroid of any tetrahedron of its vertices lies on mirror planes through dozens of input
    points, and every cone test against them ties. An unperturbed kernel point once split a face
    at a point exactly on its cone's boundary, and the surface dropped 98 hull vertices.
    """
    vertices_wp, _ = od_creation.icosphere(subdivisions=4, device=device)
    points_np = vertices_wp.numpy()
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64))
    assert len(hull_scipy.vertices) == len(points_np)

    faces_np = od.convex_hull(vertices_wp).numpy()
    assert len(np.unique(faces_np)) == len(points_np)
    _assert_convex_hull_of(points_np, faces_np)


def test_convex_hull_is_reproducible(device: str) -> None:
    """Ordito against ordito: two calls return the same face buffer, row for row."""
    points_wp = points_to_warp(_hull_cloud("gaussian", 20_000, seed=24), device)
    assert np.array_equal(od.convex_hull(points_wp).numpy(), od.convex_hull(points_wp).numpy())


@pytest.mark.parametrize("kind", ["three_points", "coplanar", "collinear", "coincident"])
def test_convex_hull_rejects_flat_input(device: str, kind: str) -> None:
    """Not a library comparison: a cloud spanning no tetrahedron has no 3D hull to return."""
    rng = np.random.default_rng(25)
    if kind == "three_points":
        points_np = rng.standard_normal((3, 3))
    elif kind == "coplanar":
        points_np = np.column_stack([rng.standard_normal((500, 2)), np.full(500, 2.5)])
    elif kind == "collinear":
        points_np = np.outer(np.linspace(0.0, 1.0, 100), np.array([1.0, 2.0, 3.0]))
    else:
        points_np = np.ones((50, 3))
    with pytest.raises(ValueError, match="convex_hull"):
        od.convex_hull(points_to_warp(points_np, device))


@pytest.mark.parity("convex_subset_mask", "trimesh", "open3d", "pymeshlab")
@pytest.mark.parity("convex_subset", "trimesh", "open3d", "pymeshlab")
def test_convex_subset_mask_against_the_three_qhull_backends(device: str) -> None:
    """
    Class C (soundness plus a recall bound), against exact qhull.

    ``benchmarks/test_points.py`` says of these three rows that "this is not a parity comparison":
    trimesh, Open3D and pymeshlab all run **qhull** and return the exact hull as a *mesh*, while
    ``convex_subset`` returns an approximate *vertex subset* from a direction sweep. That rules
    out equality -- it does not rule out a test. Two properties are checkable and are exactly
    what an approximate hull filter has to guarantee:

    - **soundness**, asserted exactly: every point ordito selects must be a true hull vertex. This
      is the half that catches a real bug -- an implementation that returned interior points, or the
      whole cloud, fails immediately, and no tolerance is involved. Note this is the *fixture's*
      guarantee, not the function's: it holds because 500 standard-normal points are in general
      position, so no support direction ties. The invariant that holds for every input is the weaker
      "every selected point lies on the hull boundary" -- on a cloud with coplanar ties (a grid over
      each face of a cube) the mask also selects face-edge midpoints, which are boundary points but
      not hull vertices, and this assertion would fail there by design.
    - **recall**, asserted with a bound: measured **27 of 31** hull vertices at
      ``n_directions=256`` (0.871) against all three references, which agree with each other on the
      hull exactly, and the same 27 on CPU and CUDA (the direction set is fixed, so the answer is
      deterministic; seeds 1-3 give 0.88-0.95). The floor is 0.85, so losing one more hull vertex
      (26 of 31, 0.84) fails; the old 0.70 admitted five more misses. The gap is not slack in the
      test -- the four missed vertices have normal cones spanning 3e-5 to 2e-3 of the sphere, so no
      direction sample this size is expected to find them; recall reaches 1.00 on this cloud at
      16384 directions.

    Marked for all three libraries deliberately: they compute the identical answer here, so one
    assertion covers all three rows, and confirming they agree is itself worth a line -- it says the
    benchmark's three qhull rows are pricing wrappers around one algorithm, not three algorithms.

    Both hull entry points are checked against the references here, which is why the marker names
    ``convex_subset`` as well as ``convex_subset_mask``: the two benchmark groups time the same
    approximation against the same qhull bar, so one comparison is the honest place for both claims.
    The *mask against subset* equality below is ordito-against-ordito -- the mask is the entry
    point carrying the oracle, and ``test_convex_subset_points`` pins the same pair on positions.
    """
    rng = np.random.default_rng(0)
    points_np = rng.standard_normal((500, 3)).astype(np.float64)
    points_wp = points_to_warp(points_np, device)

    selected = set(
        np.flatnonzero(od.convex_subset_mask(points_wp, n_directions=256).numpy()).tolist()
    )

    def hull_indices(hull_vertices: np.ndarray, tolerance: float = 1e-9) -> set[int]:
        """Map a hull's vertex positions back onto indices into the input cloud."""
        distance_np, index_np = scipy.spatial.cKDTree(points_np).query(np.asarray(hull_vertices))
        assert np.max(distance_np) < tolerance  # every returned position is one of the inputs
        return set(np.asarray(index_np)[distance_np < tolerance].tolist())

    # The compacted entry point resolves back to the identical index set, so the assertions below
    # speak for both benchmark groups rather than only the mask one. Its positions come back
    # ``float32`` where the three references hand back the ``float64`` inputs verbatim, so the
    # lookup needs a float32-scale tolerance: measured 1.2e-07 of round-trip error against a
    # minimum inter-point spacing of 0.046 in this cloud, so 1e-5 is unambiguous by ~4 600x.
    assert hull_indices(od.convex_subset(points_wp, n_directions=256).numpy(), 1e-5) == selected

    hull_tm = hull_indices(tm.PointCloud(points_np).convex_hull.vertices)
    mesh_o3d, _kept = points_to_open3d(points_np).compute_convex_hull()
    hull_o3d = hull_indices(np.asarray(mesh_o3d.vertices))
    meshset_pml = points_to_pymeshlab(points_np)
    meshset_pml.generate_convex_hull()
    hull_pml = hull_indices(meshset_pml.current_mesh().vertex_matrix())

    # The three qhull wrappers agree, so any one of them is "the" exact hull.
    assert hull_tm == hull_o3d == hull_pml
    assert len(hull_tm) > 0

    for name, hull in (("trimesh", hull_tm), ("open3d", hull_o3d), ("pymeshlab", hull_pml)):
        assert selected <= hull, f"{name}: selected a point that is not a hull vertex"
        assert len(selected & hull) / len(hull) > 0.85, f"{name}: recall too low"


def test_convex_subset_recall(device: str) -> None:
    rng = np.random.default_rng(2)
    points_np = rng.standard_normal((200, 3)).astype(np.float64)
    points_wp = points_to_warp(points_np, device)

    mask_wp = od.convex_subset_mask(points_wp, n_directions=4096)
    selected = set(np.flatnonzero(mask_wp.numpy()).tolist())

    hull_scipy = scipy.spatial.ConvexHull(points_np)
    assert selected == set(hull_scipy.vertices.tolist())


@pytest.mark.parametrize("n_points", [300, 200_000])
def test_convex_subset_points(device: str, n_points: int) -> None:
    """
    Ordito against ordito: the subset is exactly the points the mask selects, in index order.

    The mask carries the qhull oracle above. The subset is compacted from its own flags rather
    than gathered through the mask, so this pins the two routes bit for bit, on a cloud small
    enough for one thread per point and one large enough for the sliced support sweep.
    """
    rng = np.random.default_rng(4)
    points_np = rng.standard_normal((n_points, 3)).astype(np.float32)
    points_wp = points_to_warp(points_np, device)

    mask_wp = od.convex_subset_mask(points_wp, n_directions=256)
    subset_wp = od.convex_subset(points_wp, n_directions=256)

    selected = np.flatnonzero(mask_wp.numpy())
    assert 4 <= selected.size < n_points
    assert np.array_equal(subset_wp.numpy(), points_np[selected])
    assert od.convex_subset(warp_empty(0, wp.vec3, device)).shape == (0,)


@pytest.mark.parametrize("tolerance", [1e-6, 1e-3])
@pytest.mark.parametrize("kind", ["gaussian", "ball", "cube", "lattice", "sphere"])
def test_convex_subset_mask_is_the_same_off_the_coarse_pass(
    device: str, kind: str, tolerance: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordito against ordito: dropping interior points first marks the same ones, ties included."""
    if kind == "lattice":
        points_np = np.round(_cloud("cube", 6_000, seed=5) * 8.0) / 8.0
    elif kind == "sphere":
        points_np = _cloud("ball", 6_000, seed=5)
        points_np /= np.linalg.norm(points_np, axis=1, keepdims=True)
    else:
        points_np = _cloud(kind, 6_000, seed=5)
    points_wp = points_to_warp(points_np, device)
    plain_np = od.convex_subset_mask(points_wp, tolerance=tolerance).numpy()
    plain_points_np = od.convex_subset(points_wp, tolerance=tolerance).numpy()
    monkeypatch.setattr(od, "_SUBSET_COARSE_FROM", 1)
    assert 4 <= plain_np.sum() < points_wp.size
    assert np.array_equal(od.convex_subset_mask(points_wp, tolerance=tolerance).numpy(), plain_np)
    assert np.array_equal(od.convex_subset(points_wp, tolerance=tolerance).numpy(), plain_points_np)


@pytest.mark.parametrize("kind", ["gaussian", "ball", "cube"])
def test_convex_masks_slice_filter_matches_exhaustive(
    device: str, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    Ordito against ordito: the slice-filtered sweeps mark exactly what the exhaustive ones do.

    From ``SUPPORT_SLICE_FILTER_FROM`` points the support sweeps walk only the slices whose
    extremes reach a threshold; no fixture here is that large, so the threshold is moved both ways
    on one cloud. The exhaustive path carries the oracles (the qhull backends and scipy, around
    this test). The cloud is offset far from the origin so the dot products carry real rounding --
    the case the slice bounds' margin exists for.
    """
    points_np = _cloud(kind, 20_000, seed=21) + np.array([300.0, -200.0, 100.0])
    points_wp = points_to_warp(points_np, device)

    def masks() -> list[np.ndarray]:
        return [
            od.convex_subset_mask(points_wp, n_directions=256).numpy(),
            od.convex_superset_mask(points_wp, subdivisions=2).numpy(),
        ]

    monkeypatch.setattr(od, "SUPPORT_SLICE_FILTER_FROM", 1 << 30)
    exhaustive = masks()
    monkeypatch.setattr(od, "SUPPORT_SLICE_FILTER_FROM", 0)
    filtered = masks()
    assert all(0 < int(mask.sum()) < mask.size for mask in exhaustive)
    for exhaustive_mask, filtered_mask in zip(exhaustive, filtered, strict=True):
        assert np.array_equal(filtered_mask, exhaustive_mask)


def _cloud(kind: str, n: int, seed: int) -> np.ndarray:
    """Build one of the point distributions the superset filter behaves differently on."""
    rng = np.random.default_rng(seed)
    if kind == "gaussian":
        return rng.standard_normal((n, 3))
    if kind == "cube":
        return rng.random((n, 3))
    direction_np = rng.standard_normal((n, 3))
    direction_np /= np.linalg.norm(direction_np, axis=1, keepdims=True)
    return direction_np * rng.random((n, 1)) ** (1.0 / 3.0)


# Fraction of the cloud the filter is allowed to keep, per distribution, at ``subdivisions=3`` on
# 20k points. Measured 0.40% / 3.60% / 1.46% for gaussian / ball / cube; these bounds sit ~3x above
# that, which is what makes the containment assertion below non-vacuous -- an all-``True`` mask
# (the trivially correct superset) keeps 100% and fails every one of them.
_MAX_KEPT_FRACTION = {"gaussian": 0.012, "ball": 0.11, "cube": 0.05}


@pytest.mark.parametrize("kind", ["gaussian", "ball", "cube"])
@pytest.mark.parametrize("cascade", [False, True])
@pytest.mark.parity("convex_superset_mask", "scipy")
def test_convex_superset_mask_contains_the_exact_hull(
    device: str, kind: str, cascade: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class B: exact containment of the reference hull's vertex set.

    The one named transform is reading [`scipy.spatial.ConvexHull`][]'s hull vertex *indices* as a
    boolean mask.

    Containment rather than equality is the point, not a weakening: ``convex_superset_mask`` is
    defined as a conservative filter, and "no hull vertex is ever discarded" is the whole contract.
    The assertion is exact -- no tolerance -- and it is the assertion that fails if the tetrahedron
    interior test is ever wrong in the unsafe direction.

    Containment alone would be vacuous (an all-``True`` mask satisfies it), so the second assertion
    bounds how much the filter keeps. Both must hold: the first catches a filter that discards too
    much, the second a filter that discards too little. Parametrized over three distributions
    because selectivity varies by two orders of magnitude between them -- near-spherical clouds are
    the easy case and flat-faced ones the hard case -- so a single fixture would hide a regression
    on the others. ``cascade`` turns the coarse pass that large clouds run first on and off.
    """
    for device_name in ("CUDA", "CPU"):
        gate = f"_SUPERSET_CASCADE_FROM_{device_name}"
        monkeypatch.setattr(od, gate, 1 if cascade else 1 << 40)
    points_np = _cloud(kind, 20_000, seed=11)
    points_wp = points_to_warp(points_np, device)

    mask_np = od.convex_superset_mask(points_wp, subdivisions=3).numpy()
    kept = set(np.flatnonzero(mask_np).tolist())
    hull_scipy = set(scipy.spatial.ConvexHull(points_np).vertices.tolist())

    assert hull_scipy <= kept, f"{kind}: discarded {len(hull_scipy - kept)} true hull vertices"
    assert mask_np.mean() < _MAX_KEPT_FRACTION[kind], f"{kind}: filter kept {mask_np.mean():.3%}"


def test_convex_superset_mask_keeps_a_cloud_that_is_all_hull(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not a library comparison: every point of a sphere is a hull vertex, so none may go."""
    for device_name in ("CUDA", "CPU"):
        monkeypatch.setattr(od, f"_SUPERSET_CASCADE_FROM_{device_name}", 1)
    points_np = np.random.default_rng(13).standard_normal((3_000, 3))
    points_np /= np.linalg.norm(points_np, axis=1, keepdims=True)
    assert od.convex_superset_mask(points_to_warp(points_np, device)).numpy().all()


@pytest.mark.parametrize("kind", ["gaussian", "cube"])
def test_convex_superset_mask_tightens_with_subdivisions(device: str, kind: str) -> None:
    """More directions wrap the hull more closely, and the guarantee holds at every level."""
    points_np = _cloud(kind, 5_000, seed=12)
    points_wp = points_to_warp(points_np, device)
    hull_scipy = set(scipy.spatial.ConvexHull(points_np).vertices.tolist())

    counts = []
    for subdivisions in (0, 1, 2, 3):
        mask_np = od.convex_superset_mask(points_wp, subdivisions=subdivisions).numpy()
        assert hull_scipy <= set(np.flatnonzero(mask_np).tolist())
        counts.append(int(mask_np.sum()))

    assert counts == sorted(counts, reverse=True), f"not monotone in subdivisions: {counts}"
    assert counts[-1] < counts[0]
    assert counts[-1] >= len(hull_scipy)


def test_convex_masks_are_scale_invariant(device: str) -> None:
    """
    Not a library comparison: both hull filters' tests are relative, so scaling cannot move a mask.

    The subset's flatness and margin tests and the superset's alike. The scaled subset is also held
    to soundness against qhull on the scaled cloud, so an all-``False`` mask cannot pass.
    """
    points_np = _cloud("gaussian", 5_000, seed=14)
    points_wp = points_to_warp(points_np, device)
    scaled_wp = points_to_warp(points_np * 10000.0, device)

    assert np.array_equal(
        od.convex_superset_mask(points_wp).numpy(), od.convex_superset_mask(scaled_wp).numpy()
    )

    subset_np = _cloud("gaussian", 500, seed=7)
    scaled_np = subset_np * 1e4
    mask_wp = od.convex_subset_mask(points_to_warp(subset_np, device), n_directions=256)
    mask_scaled_wp = od.convex_subset_mask(points_to_warp(scaled_np, device), n_directions=256)
    assert np.array_equal(mask_wp.numpy(), mask_scaled_wp.numpy())
    selected = np.flatnonzero(mask_scaled_wp.numpy())
    assert selected.size > 0
    assert set(selected.tolist()) <= set(scipy.spatial.ConvexHull(scaled_np).vertices.tolist())


@pytest.mark.parametrize("offset", [1e3, 1e5])
def test_convex_superset_mask_keeps_the_hull_of_a_far_cloud(device: str, offset: float) -> None:
    """
    Class B (containment of qhull's vertex set, as above), on a ball moved far from the origin.

    The margin scales with the shell's radius, so the plane test must too: evaluated on raw
    coordinates its ``float32`` error grew with the distance from the origin instead, and a ball of
    radius 1 centred at ``1e3`` lost 3 of its 1 976 hull vertices. The kept fraction must not grow
    with the offset either (it was 13 % at the origin and 20 % at ``1e5``).
    """
    points_np = (_cloud("ball", 200_000, seed=16) + offset).astype(np.float32)
    mask_np = od.convex_superset_mask(points_to_warp(points_np, device), subdivisions=1).numpy()
    hull_scipy = scipy.spatial.ConvexHull(points_np.astype(np.float64)).vertices
    assert len(hull_scipy) > 1000
    assert mask_np[hull_scipy].all()
    assert mask_np.mean() < 0.15


@pytest.mark.parametrize("kind", ["coplanar", "collinear", "identical", "three_points"])
def test_convex_superset_mask_degenerate_keeps_everything(device: str, kind: str) -> None:
    """
    Degenerate clouds have no non-flat tetrahedron, so nothing is certified interior.

    Keeping every point is the conservative answer and a valid (if useless) superset -- the failure
    mode this guards against is the opposite one, where a flat tetrahedron's ill-conditioned inverse
    reports arbitrary points as interior and discards hull vertices.
    """
    rng = np.random.default_rng(15)
    if kind == "coplanar":
        points_np = np.column_stack([rng.standard_normal((500, 2)), np.zeros(500)])
    elif kind == "collinear":
        points_np = np.outer(np.linspace(0.0, 1.0, 100), np.array([1.0, 2.0, 3.0]))
    elif kind == "identical":
        points_np = np.ones((50, 3))
    else:
        points_np = rng.standard_normal((3, 3))

    points_wp = points_to_warp(points_np, device)
    assert od.convex_superset_mask(points_wp).numpy().all()


@pytest.mark.parametrize("mask_device", ["cpu", "cuda:0"])
def test_support_sweep_agrees_across_devices(mask_device: str) -> None:
    """
    Both hull filters must agree on CPU and CUDA, which is not automatic.

    ``wp.launch_tiled`` runs exactly **one** lane per block on Warp 1.20's CPU backend -- the lane
    index from ``wp.tid()`` is always 0 -- so the block-wide ``wp.tile_max`` reduction the support
    sweep originally used silently reduced over one point per 64-point tile there. That returned an
    under-estimated support maximum, which made ``convex_subset_mask`` mark interior points (its
    soundness assertion above fails outright on CPU) and made ``convex_superset_mask`` build a
    shrunken shell. Both kernels are now lane-free; this pins that, on the device where every
    ``device``-fixture test is silent because the fixture prefers ``cuda:0``.
    """
    if mask_device.startswith("cuda") and not wp.is_cuda_available():
        pytest.skip("no CUDA device")

    points_np = _cloud("gaussian", 5_000, seed=16)
    points_wp = points_to_warp(points_np, mask_device)
    hull_scipy = set(scipy.spatial.ConvexHull(points_np).vertices.tolist())

    subset_np = od.convex_subset_mask(points_wp, n_directions=128).numpy()
    superset_np = od.convex_superset_mask(points_wp, subdivisions=2).numpy()

    assert set(np.flatnonzero(subset_np).tolist()) <= hull_scipy
    assert hull_scipy <= set(np.flatnonzero(superset_np).tolist())
    # The tile bug's signature was a wildly less selective filter, not a wrong-shaped one.
    assert superset_np.mean() < 0.05


@pytest.mark.parametrize("mesh_name", CLOSED_MESHES)
@pytest.mark.parametrize("camera", [(0.3, -0.2, 3.0), (-4.0, 1.0, 0.5)], ids=["above", "side"])
@pytest.mark.parity("point_visible_mask", "open3d")
def test_point_visible_mask_matches_open3d(
    request: pytest.FixtureRequest, mesh_name: str, camera: tuple[float, float, float]
) -> None:
    """
    Class A: Open3D's ``hidden_point_removal`` visible set, from two viewpoints.

    Both flip the cloud about a sphere on the camera and keep the hull vertices of the flipped
    cloud and the camera; Open3D runs qhull in ``float64``, ordito the exact hull of the flipped
    points rounded once to ``float32``. At the radius Katz et al. recommend (about 100 times the
    cloud's extent) the two sets are identical, and each holds a fraction of the cloud, not all of
    it or none (non-vacuity).
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    radius = 100.0 * float(np.ptp(mesh_tm.vertices, axis=0).max())
    camera_np = np.asarray(mesh_tm.vertices).mean(axis=0) + np.asarray(camera)
    pcd = points_to_open3d(mesh_wp.points.numpy().astype(np.float64))
    _mesh_o3d, visible_o3d = pcd.hidden_point_removal(camera_np, radius)
    visible_np = np.zeros(len(mesh_tm.vertices), dtype=bool)
    visible_np[np.asarray(visible_o3d)] = True
    assert 0.2 < visible_np.mean() < 0.8

    visible_wp = od.point_visible_mask(mesh_wp.points, wp.vec3(*camera_np.tolist()), radius)
    assert np.array_equal(visible_wp.numpy(), visible_np)


def test_point_visible_mask_rejects_invalid_arguments(device: str) -> None:
    """Not a parity assert: each documented ``ValueError`` is raised."""
    points_wp = points_to_warp(_fibonacci_sphere(20), device)
    with pytest.raises(ValueError, match="radius"):
        od.point_visible_mask(points_wp, wp.vec3(0.0, 0.0, 5.0), 0.0)
    with pytest.raises(ValueError, match="at least 4"):
        od.point_visible_mask(
            points_to_warp(_fibonacci_sphere(2), device), wp.vec3(0.0, 0.0, 5.0), 10.0
        )


def _sphere_knn(device: str, k: int) -> tuple[odt.Array2dInt32, odt.Array2dFloat32]:
    """Return the ``k``-nearest table of a 16-point Fibonacci sphere, the raise cases' input."""
    points_wp = points_to_warp(_fibonacci_sphere(16), device)
    return od_neighbors.query_nearest(points_wp, points_wp, k=k, backend="bvh")


def _four_zeros(device: str) -> wp.array[wp.vec3]:
    return wp.array(np.zeros((4, 3), dtype=np.float32), dtype=wp.vec3, device=device)


_INVALID_CALLS: dict[str, tuple[Callable[[str], object], str]] = {
    "covariance_too_few_points": (
        lambda device: od.covariance(wp.zeros(1, dtype=wp.vec3, device=device)),
        "ddof",
    ),
    "estimate_normals_two_orientations": (
        lambda device: od.estimate_normals(
            points_to_warp(_fibonacci_sphere(16), device),
            _sphere_knn(device, 8)[0],
            orient_reference=wp.vec3(0.0, 0.0, 1.0),
            camera_location=wp.vec3(0.0, 0.0, 0.0),
        ),
        "at most one",
    ),
    # ``orientation`` is a menu, guarded with its options named.
    "estimate_normals_unknown_orientation": (
        lambda device: od.estimate_normals(
            points_to_warp(_fibonacci_sphere(16), device),
            _sphere_knn(device, 8)[0],
            orientation="shot",  # pyright: ignore[reportArgumentType]
        ),
        "orientation must be 'neighbors' or 'centroid'",
    ),
    # One thread per point reads its own row of ``neighbor_idx``, so a short table is an
    # out-of-bounds read (heap corruption on CPU); a long one is survivable but still a caller
    # error, so the guard is an equality.
    **{
        f"estimate_normals_{rows}_rows_for_16_points": (
            lambda device, rows=rows: od.estimate_normals(
                points_to_warp(_fibonacci_sphere(16), device),
                odt.as_array2d(wp.zeros((rows, 4), dtype=wp.int32, device=device), wp.int32),
            ),
            "one row per point",
        )
        for rows in (10, 22)
    },
    "outlier_probability_zero_scale": (
        lambda device: od.outlier_probability(*_sphere_knn(device, 4), scale=0.0),
        "scale must be positive",
    ),
    "outlier_probability_shape_mismatch": (
        lambda device: od.outlier_probability(_sphere_knn(device, 4)[0], _sphere_knn(device, 5)[1]),
        "same shape",
    ),
    "radius_outlier_zero_radius": (
        lambda device: od.radius_outlier_mask(_four_zeros(device), 0.0, 2),
        "radius",
    ),
    "radius_outlier_zero_min_neighbors": (
        lambda device: od.radius_outlier_mask(_four_zeros(device), 1.0, 0),
        "min_neighbors",
    ),
    "plane_outlier_zero_radius": (
        lambda device: od.plane_outlier_mask(_four_zeros(device), 0.0, 0.1),
        "radius must be > 0",
    ),
    "normal_outlier_zero_radius": (
        lambda device: od.normal_outlier_mask(_four_zeros(device), _four_zeros(device), 0.0),
        "radius must be > 0",
    ),
    "farthest_point_count_above_n": (
        lambda device: od.farthest_point_sample(_four_zeros(device), 5),
        "count",
    ),
    "farthest_point_negative_count": (
        lambda device: od.farthest_point_sample(_four_zeros(device), -1),
        "count",
    ),
    "farthest_point_start_out_of_range": (
        lambda device: od.farthest_point_sample(_four_zeros(device), 2, start=4),
        "start",
    ),
    "space_filling_order_unknown_curve": (
        lambda device: od.space_filling_order(
            _four_zeros(device),
            curve="peano",  # pyright: ignore[reportArgumentType]
        ),
        "curve must be 'hilbert' or 'morton'",
    ),
    "vector_angle_length_mismatch": (
        lambda device: od.vector_angle(_four_zeros(device), warp_empty(0, wp.vec3, device)),
        "same length",
    ),
}


@pytest.mark.parametrize("case", list(_INVALID_CALLS))
def test_invalid_arguments_raise(device: str, case: str) -> None:
    """Not a library comparison: each documented ``ValueError``, with its message."""
    call, message = _INVALID_CALLS[case]
    with pytest.raises(ValueError, match=message):
        call(device)


def _empty_cloud(device: str) -> wp.array[wp.vec3]:
    return warp_empty(0, wp.vec3, device)


_EMPTY_CALLS: dict[str, tuple[Callable[[str], np.ndarray], np.ndarray]] = {
    # The centroid, line and plane of no points are the zero vectors, not a division by zero.
    "centroid": (lambda device: od.centroid(_empty_cloud(device)).numpy()[0], np.zeros(3)),
    "fit_line": (lambda device: np.array(od.fit_line(_empty_cloud(device))), np.zeros(3)),
    "fit_plane": (
        lambda device: np.array([np.array(v) for v in od.fit_plane(_empty_cloud(device))]),
        np.zeros((2, 3)),
    ),
    "estimate_normals": (
        lambda device: od.estimate_normals(
            _empty_cloud(device), odt.empty_2d((0, 8), wp.int32, device=device)
        ).numpy(),
        np.zeros((0, 3)),
    ),
    "outlier_probability": (
        lambda device: od.outlier_probability(
            odt.empty_2d((0, 8), wp.int32, device=device),
            odt.empty_2d((0, 8), wp.float32, device=device),
        ).numpy(),
        np.zeros(0),
    ),
    "radial_sort": (
        lambda device: od.radial_sort(
            _empty_cloud(device), wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0)
        ).numpy(),
        np.zeros((0, 3)),
    ),
    "space_filling_order": (
        lambda device: od.space_filling_order(_empty_cloud(device)).numpy(),
        np.zeros(0),
    ),
    # The sum over no points is the zero matrix, not garbage.
    "gram_matrix": (
        lambda device: od.gram_matrix(_empty_cloud(device)).numpy()[0],
        np.zeros((3, 3)),
    ),
    "vector_angle": (
        lambda device: od.vector_angle(_empty_cloud(device), _empty_cloud(device)).numpy(),
        np.zeros(0),
    ),
    "statistical_outlier_mask": (
        lambda device: od.statistical_outlier_mask(
            odt.empty_2d((0, 8), wp.float32, device=device)
        ).numpy(),
        np.zeros(0),
    ),
    "radius_outlier_mask": (
        lambda device: od.radius_outlier_mask(_empty_cloud(device), 1.0, 2).numpy(),
        np.zeros(0),
    ),
    "point_duplicate_mask": (
        lambda device: od.point_duplicate_mask(_empty_cloud(device)).numpy(),
        np.zeros(0),
    ),
    "farthest_point_sample_zero_count": (
        lambda device: od.farthest_point_sample(_four_zeros(device), 0).numpy(),
        np.zeros(0),
    ),
    "convex_subset_mask": (
        lambda device: od.convex_subset_mask(_empty_cloud(device)).numpy(),
        np.zeros(0),
    ),
    "convex_superset_mask": (
        lambda device: od.convex_superset_mask(_empty_cloud(device)).numpy(),
        np.zeros(0),
    ),
}


@pytest.mark.parametrize("case", list(_EMPTY_CALLS))
def test_empty_input(device: str, case: str) -> None:
    """Not a library comparison: an empty input (or a zero count) gives an empty answer."""
    call, expected = _EMPTY_CALLS[case]
    result_np = call(device)
    assert result_np.shape == expected.shape
    assert np.array_equal(result_np, expected)


# --- od.config.deterministic(False): the arrival-order block commits ---


def _arrival_order_cloud(device: str) -> wp.array[wp.vec3]:
    """
    20 000 points, twenty 1 024-item blocks for every commit, off the origin.

    Stretched to distinct spreads along the axes, so every fitted direction is well conditioned
    and a last-bit change in a sum cannot turn it.
    """
    scale = np.array([5.0, 2.0, 1.0], dtype=np.float32)
    return points_to_warp(_random_points(20_000, seed=21) * scale + np.float32(3.0), device)


def _knn_tables(device: str) -> tuple[odt.Array2dInt32, odt.Array2dFloat32]:
    cloud_wp = _arrival_order_cloud(device)
    return od_neighbors.query_nearest(cloud_wp, cloud_wp, k=8)


_ARRIVAL_ORDER_CALLS: dict[str, Callable[[str], list[np.ndarray]]] = {
    "centroid": lambda device: [od.centroid(_arrival_order_cloud(device)).numpy()],
    "centered_covariance": lambda device: [
        od.centered_covariance(_arrival_order_cloud(device)).numpy()
    ],
    "covariance": lambda device: [od.covariance(_arrival_order_cloud(device)).numpy()],
    "fit_line": lambda device: [np.abs(np.array(od.fit_line(_arrival_order_cloud(device))))],
    "fit_plane": lambda device: [
        np.abs(np.array(part)) for part in od.fit_plane(_arrival_order_cloud(device))
    ],
    "principal_axes": lambda device: [
        np.abs(np.array(part)) for part in od.principal_axes(_arrival_order_cloud(device))
    ],
    "estimate_normals": lambda device: [
        od.estimate_normals(_arrival_order_cloud(device), _knn_tables(device)[0]).numpy()
    ],
    "outlier_probability": lambda device: [od.outlier_probability(*_knn_tables(device)).numpy()],
    "statistical_outlier_mask": lambda device: [
        od.statistical_outlier_mask(_knn_tables(device)[1]).numpy()
    ],
}


@pytest.mark.parametrize("function", list(_ARRIVAL_ORDER_CALLS))
def test_arrival_order_commit_agrees_with_the_default(device: str, function: str) -> None:
    """
    Ordito against ordito: determinism off returns the default's answer to rounding.

    The mode only swaps each block reduction's fixed-order commit for one atomic per block, so the
    two arms may differ in the last float32 bits on CUDA and nowhere else; the reference
    comparisons above pin the default. Sign-ambiguous axes are compared in absolute value, and the
    outlier mask, a threshold no point of this cloud sits on, exactly.
    """
    call = _ARRIVAL_ORDER_CALLS[function]
    fixed = call(device)
    with od_config.deterministic(False):
        arrival = call(device)
    assert any(np.ptp(part) > 1e-3 for part in fixed if part.dtype != np.bool_) or (
        fixed[0].dtype == np.bool_ and 0 < fixed[0].sum() < fixed[0].size
    )
    for fixed_np, arrival_np in zip(fixed, arrival, strict=True):
        if fixed_np.dtype == np.bool_:
            assert np.array_equal(fixed_np, arrival_np)
        else:
            assert np.allclose(fixed_np, arrival_np, rtol=1e-5, atol=1e-5)
