"""Regression tests for ``ordito.registration`` against ``trimesh.registration``."""

from __future__ import annotations

import math
from functools import partial
from typing import TYPE_CHECKING, Literal, Required, TypedDict, cast

import igl
import numpy as np
import open3d as o3d
import pytest
import pytorch3d.ops as p3d_ops
import pyvista as pv
import torch
import trimesh as tm
import trimesh.registration as tm_reg
import warp as wp
from meshlib import mrmeshpy as mm

import ordito as od
from ordito import _common
from ordito.kernels import registration as kernel_registration
from tests.conversions import (
    points_to_meshlib,
    points_to_open3d,
    points_to_torch,
    points_to_warp,
    trimesh_to_meshlib,
    warp_empty,
)

if TYPE_CHECKING:
    from numpy.typing import NDArray

_RobustKernel = Literal["none", "huber", "tukey"]


class _IcpOptions(TypedDict, total=False):
    """The ICP keywords the ``options`` parametrizations vary."""

    max_iterations: Required[int]
    threshold: float
    max_distance: float


def _make_point_clouds(rng: np.random.Generator, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    a_np = rng.standard_normal((n, 3)).astype(np.float64)
    # b is a mildly rotated/translated version of a to keep correspondence meaningful
    b_np = rng.standard_normal((n, 3)).astype(np.float64)
    return a_np, b_np


def _run_both(
    a_np: np.ndarray,
    b_np: np.ndarray,
    device: str,
    weights_np: np.ndarray | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, wp.array[wp.vec3], float]:
    """Return (matrix_tm, transformed_tm, cost_tm, matrix_od, transformed_od, cost_od)."""
    kwargs = dict(reflection=reflection, translation=translation, scale=scale)

    matrix_tm, transformed_tm, cost_tm = tm_reg.procrustes(a_np, b_np, weights=weights_np, **kwargs)

    a_wp = points_to_warp(a_np, device)
    b_wp = points_to_warp(b_np, device)
    weights_wp = (
        wp.array(weights_np.astype(np.float32), dtype=wp.float32, device=device)
        if weights_np is not None
        else None
    )

    matrix_wp, transformed_wp, cost_od = od.registration.procrustes(
        a_wp, b_wp, weights=weights_wp, reflection=reflection, translation=translation, scale=scale
    )

    matrix_od = matrix_wp.numpy()[0]
    return matrix_tm, transformed_tm, cost_tm, matrix_od, transformed_wp, cost_od


@pytest.mark.parametrize(
    ("seed", "weights", "flags"),
    [
        (0, None, {}),
        (1, "uniform", {}),
        (2, "binary", {}),
        (12, "fractional", {}),
        (3, None, {"reflection": False}),
        (4, None, {"translation": False}),
        (5, None, {"scale": False}),
    ],
    ids=[
        "default",
        "uniform_weights",
        "binary_weights",
        "fractional_weights",
        "no_reflection",
        "no_translation",
        "no_scale",
    ],
)
@pytest.mark.parity("procrustes", "trimesh")
def test_procrustes_matches_trimesh(
    device: str, seed: int, weights: str | None, flags: dict[str, bool]
) -> None:
    """
    Class A: the transform, the transformed cloud and the cost against ``trimesh.registration``.

    All three returns are compared, not just the matrix: a transposed rotation still gives a
    plausible matrix and a wrong cloud. trimesh exposes the identical weights and switches, so
    every arm stays elementwise. What each arm catches:

    - ``uniform_weights``: an all-ones weight vector must reproduce the unweighted answer. The
      degenerate case of the weighted path, and the one that catches a normalization missing from
      the weighted moments -- it would still converge, just to a different scale.
    - ``binary_weights``: zero weights must exclude their points. Half the cloud is weighted out, so
      an implementation that ignores weights fits a different optimum and fails; the cloud is
      compared on the retained half.
    - ``fractional_weights``: with non-binary weights, the masked covariance and weighted moments
      agree.
    - ``no_reflection`` / ``no_translation`` / ``no_scale``: one arm per flag because each changes
      the SVD post-processing rather than the input. ``reflection=False`` constrains the rotation
      to det = +1; ``translation=False`` does not centre the clouds first, the branch where a
      mistakenly-subtracted centroid would still produce a valid-looking rotation;
      ``scale=False`` fixes the scale factor at one.
    """
    rng = np.random.default_rng(seed)
    a_np, b_np = _make_point_clouds(rng)
    n = a_np.shape[0]
    weights_np = None
    if weights == "uniform":
        weights_np = np.ones(n, dtype=np.float64)
    elif weights == "binary":
        weights_np = np.zeros(n, dtype=np.float64)
        weights_np[: n // 2] = 1.0
    elif weights == "fractional":
        weights_np = rng.uniform(0.1, 3.0, size=n)
    matrix_tm, transformed_tm, cost_tm, matrix_od, transformed_wp, cost_od = _run_both(
        a_np, b_np, device, weights_np=weights_np, **flags
    )
    kept = slice(0, n // 2) if weights == "binary" else slice(None)
    assert np.allclose(matrix_od, matrix_tm, rtol=1e-4, atol=1e-4)
    assert np.allclose(transformed_wp.numpy()[kept], transformed_tm[kept], rtol=1e-4, atol=1e-4)
    assert np.allclose(cost_od, cost_tm, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(
    ("planted", "scale", "reflection"),
    [(False, False, True), (False, False, False), (True, True, False)],
    ids=["rigid_reflection", "rigid", "planted_similarity"],
)
@pytest.mark.parity("procrustes", "igl")
def test_procrustes_matches_igl(device: str, planted: bool, scale: bool, reflection: bool) -> None:
    """
    Class B: ``igl.procrustes``'s ``(s, R, t)`` of ``s X R + t`` is ordito's ``[s R^T | t]``.

    igl applies ``R`` to row vectors, so the named transform is the transpose of its rotation
    scaled by its ``s``. The rigid arms fit two unrelated random clouds, so the answer is a genuine
    least-squares optimum rather than a planted motion; there ``reflection=True`` finds a
    reflection (its determinant is asserted negative) that ``reflection=False`` must refuse.

    The scale arm is a planted similarity with no noise. ``scale=True`` follows trimesh, whose
    scale is the ratio of the two clouds' spreads, where igl's is the least-squares ``s``: on two
    unrelated clouds of equal spread ordito returns 1 and igl 0.097. The two coincide only on an
    exact similarity, which is what that arm compares.
    """
    rng = np.random.default_rng(20)
    a_np, b_np = _make_point_clouds(rng)
    if planted:
        rotation_np, translation_np = _rigid_transform(0.4, [0.3, -0.5, 0.8], [0.4, -0.2, 0.7])
        b_np = 1.3 * (a_np @ rotation_np.T.astype(np.float64)) + translation_np
    scale_igl, rotation_igl, translation_igl = igl.procrustes(
        a_np, b_np, include_scaling=scale, include_reflections=reflection
    )
    matrix_igl = np.eye(4)
    matrix_igl[:3, :3] = scale_igl * np.asarray(rotation_igl).T
    matrix_igl[:3, 3] = translation_igl
    assert (np.linalg.det(np.asarray(rotation_igl)) < 0.0) == reflection
    assert np.isclose(scale_igl, 1.3 if planted else 1.0)

    matrix_wp, _transformed_wp, _cost_wp = od.registration.procrustes(
        points_to_warp(a_np, device),
        points_to_warp(b_np, device),
        reflection=reflection,
        scale=scale,
    )
    assert np.allclose(matrix_wp.numpy()[0], matrix_igl, rtol=1e-4, atol=1e-4)


@pytest.mark.parity("procrustes", "meshlib")
def test_procrustes_matches_meshlib(device: str) -> None:
    """
    Class A on the rigid transform: ``PointToPointAligningTransform`` solves the same fit.

    MeshLib accumulates correspondences one at a time -- ``add(p1, p2, weight)`` -- and
    ``findBestRigidXf`` returns an ``AffineXf3d`` carrying a ``Matrix3d`` and a translation, so the
    transform is unpacking that into a 4x4 rather than anything about the values. Both recover a
    *known* rigid motion here, which is what makes the comparison a check on the solver and not a
    restatement: the rotation and translation agree with the planted ones and with each other to
    **1.1e-06**, ordito's float32 floor.

    ``scale=False`` and ``reflection=False`` are ordito's settings for this pairing:
    ``findBestRigidXf`` fits a rotation and translation only. Its sibling
    ``findBestRigidScaleXf`` is the ``scale=True`` form and is not what this compares.
    """
    rng = np.random.default_rng(0)
    source_np = rng.standard_normal((200, 3))
    rotation_np = np.asarray(tm.transformations.rotation_matrix(0.4, [0.3, 0.5, 0.8]))[:3, :3]
    translation_np = np.array([1.0, -2.0, 0.5])
    target_np = source_np @ rotation_np.T + translation_np

    matrix_wp, _transformed_wp, cost_wp = od.registration.procrustes(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        reflection=False,
        scale=False,
    )
    matrix_np = matrix_wp.numpy()[0]

    aligner_ml = mm.PointToPointAligningTransform()
    for source_point_np, target_point_np in zip(source_np, target_np, strict=True):
        aligner_ml.add(
            mm.Vector3d(*source_point_np.tolist()), mm.Vector3d(*target_point_np.tolist()), 1.0
        )
    transform_ml = aligner_ml.findBestRigidXf()
    rotation_ml, translation_ml = _affine_ml_to_numpy(transform_ml)

    # Non-vacuity: the reference recovered the planted motion, so it is not returning the identity.
    assert np.allclose(rotation_ml, rotation_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(translation_ml, translation_np, rtol=1e-5, atol=1e-5)
    assert np.allclose(matrix_np[:3, :3], rotation_ml, rtol=1e-5, atol=1e-5)
    assert np.allclose(matrix_np[:3, 3], translation_ml, rtol=1e-5, atol=1e-5)
    assert cost_wp < 1e-8  # an exact correspondence set has a zero-residual fit


def test_procrustes_return_cost_arity(device: str) -> None:
    """
    Ordito against ordito: the bare call returns its three-tuple, ``return_cost=False`` one array.

    The overloads used to declare ``return_cost: Literal[False] = False`` first, so a checker
    resolved the bare ``procrustes(a, b)`` to the matrix-only signature while the implementation
    returned the tuple. Nothing exercised the *bare* default, which is why it went unnoticed. The
    matrix-only form must be exactly the matrix the tuple carries -- a signature claim rather than a
    numerical one, the matrix's oracle being [`test_procrustes_matches_trimesh`] -- which catches a
    return that changed shape silently.
    """
    rng = np.random.default_rng(7)
    a_np, b_np = _make_point_clouds(rng)
    a_wp, b_wp = points_to_warp(a_np, device), points_to_warp(b_np, device)

    defaulted = od.registration.procrustes(a_wp, b_wp)
    assert isinstance(defaulted, tuple)
    assert len(defaulted) == 3
    matrix_wp, transformed_wp, cost = defaulted
    assert matrix_wp.size == 1
    assert transformed_wp.size == a_np.shape[0]
    assert np.isfinite(cost)

    matrix_only = od.registration.procrustes(a_wp, b_wp, return_cost=False)
    assert isinstance(matrix_only, wp.array)
    assert matrix_only.shape == (1,)
    assert matrix_only.dtype == wp.mat44
    assert np.allclose(matrix_only.numpy(), matrix_wp.numpy(), rtol=1e-5, atol=1e-5)


def test_procrustes_far_from_origin(device: str) -> None:
    """
    Class A: single-pass moments must survive a cloud far from the origin.

    The fused accumulation shifts by ``a[0]`` rather than by the origin precisely so the
    cancellation in the second-moment identity stays bounded by ``(diameter / spread) ** 2``
    instead of ``(|centroid| / spread) ** 2`` — the latter is unbounded and would be worth about
    27 bits here, i.e. all of float32.

    The reference is trimesh run on the **float32-rounded** clouds. At ``+1e4`` with unit spread,
    representing the input in float32 at all costs ~2e-4 in the rotation and ~3 units in the
    translation, whichever algorithm consumes it; comparing against the float64-input fit would
    measure that instead of the accumulation.
    """
    rng = np.random.default_rng(11)
    a_np, b_np = _make_point_clouds(rng)
    a_np = (a_np + 1.0e4).astype(np.float32).astype(np.float64)
    b_np = (b_np + 1.0e4).astype(np.float32).astype(np.float64)
    matrix_tm, transformed_tm, cost_tm, matrix_od, transformed_wp, cost_od = _run_both(
        a_np, b_np, device
    )
    assert np.allclose(matrix_od[:3, :3], matrix_tm[:3, :3], rtol=1e-4, atol=1e-4)
    # The translation is ``bcenter - sR @ acenter``, so its error scales with the *centroid*
    # magnitude (1e4 here), not with its own — a component that happens to land near zero is not
    # thereby more accurate. Tolerance is therefore ``1e-4`` of the coordinate scale.
    coordinate_scale = float(np.abs(a_np).max())
    assert np.allclose(matrix_od[:3, 3], matrix_tm[:3, 3], rtol=1e-4, atol=1e-4 * coordinate_scale)
    assert np.allclose(
        transformed_wp.numpy(), transformed_tm, rtol=1e-4, atol=1e-4 * coordinate_scale
    )
    assert np.allclose(cost_od, cost_tm, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("size", [1e-6, 1e-3, 1e4])
def test_procrustes_holds_at_any_scale(device: str, size: float) -> None:
    """
    Class A: the rotation of a cloud ``size`` units across is trimesh's.

    ``wp.svd3`` ignores a pivot below an absolute ``1e-6``, so the covariance of ten points a tenth
    of a millimetre apart, in metres, gave a rotation off by half a radian.
    """
    a_np, b_np = _make_point_clouds(np.random.default_rng(12))
    matrix_tm, _, _, matrix_od, _, _ = _run_both(a_np * size, b_np * size, device)
    assert np.allclose(matrix_od[:3, :3], matrix_tm[:3, :3], rtol=1e-5, atol=1e-5)
    assert np.abs(matrix_tm[:3, :3] - np.eye(3)).max() > 0.1


@pytest.mark.parametrize("return_cost", [True, False], ids=["with_cost", "matrix_only"])
@pytest.mark.parametrize(
    ("n_b", "weights", "message"),
    [(11, None, "same length"), (10, 5, "same length"), (10, 10, "sum to zero")],
    ids=["points_length", "weights_length", "all_zero_weights"],
)
def test_procrustes_validates_its_input(
    device: str, n_b: int, weights: int | None, message: str, return_cost: bool
) -> None:
    """
    The two clouds and the weights must match in length, and the weights may not sum to zero.

    An all-zero, non-empty ``weights`` must raise rather than silently return NaN, under both
    return forms: the matrix-only form tests the weight sum the fit accumulated on its own path.
    """
    rng = np.random.default_rng(20)
    a_wp = points_to_warp(rng.standard_normal((10, 3)), device)
    b_wp = points_to_warp(rng.standard_normal((n_b, 3)), device)
    weights_wp = None if weights is None else wp.zeros(weights, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match=message):
        od.registration.procrustes(a_wp, b_wp, weights=weights_wp, return_cost=return_cost)


def test_procrustes_scale_on_duplicated_points(device: str) -> None:
    """
    Not a library comparison: a scale fit over a zero-variance cloud has no defined answer.

    This pins that the kernel's own scale-factor sqrt is floored rather than fed a
    fp-cancellation-driven negative argument and returning NaN.

    Every point of ``a`` (and of ``b``) is identical, so the shifted second moment
    ``sum |a - p|^2`` is exactly zero for the shift point itself and only cancellation noise for
    any other point sharing its value -- exactly the zero-or-slightly-negative case the scale
    floor exists for.
    """
    a_wp = points_to_warp(np.full((3, 3), [1.0, 2.0, 3.0], dtype=np.float32), device)
    b_wp = points_to_warp(np.full((3, 3), [4.0, 5.0, 6.0], dtype=np.float32), device)
    matrix_wp, _transformed_wp, cost_od = od.registration.procrustes(a_wp, b_wp, scale=True)
    assert np.all(np.isfinite(matrix_wp.numpy()))
    assert np.isfinite(cost_od)


def test_procrustes_empty(device: str) -> None:
    """``n == 0`` must return the identity, not the NaN a division by zero would give."""
    a_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    b_wp = wp.zeros(0, dtype=wp.vec3, device=device)

    matrix_wp, transformed_wp, cost_od = od.registration.procrustes(a_wp, b_wp)
    assert np.allclose(matrix_wp.numpy()[0], np.eye(4))
    assert transformed_wp.shape == (0,)
    assert cost_od == 0.0

    matrix_only = od.registration.procrustes(a_wp, b_wp, return_cost=False)
    assert np.allclose(matrix_only.numpy()[0], np.eye(4))


# --- Iterative closest point (ICP) -----------------------------------------


def _rigid_transform(
    angle: float, axis: list[float], trans: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(rotation (3, 3), translation (3,))`` float32 arrays."""
    rotation = np.asarray(tm.transformations.rotation_matrix(angle, axis))[:3, :3].astype(
        np.float32
    )
    translation = np.asarray(trans, dtype=np.float32)
    return rotation, translation


def _rms(points_a: np.ndarray, points_b: np.ndarray) -> float:
    return float(np.sqrt(((points_a - points_b) ** 2).sum(axis=1).mean()))


def _mesh_vertices_faces(mesh_tm: tm.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return mesh_tm.vertices.astype(np.float32), mesh_tm.faces.reshape(-1).astype(np.int32)


def _affine_ml_to_numpy(
    transform_ml: mm.AffineXf3d | mm.AffineXf3f,
) -> tuple[np.ndarray, np.ndarray]:
    """Unpack a MeshLib affine transform into ``(rotation (3, 3), translation (3,))``."""
    linear_ml, shift_ml = transform_ml.A, transform_ml.b
    rotation_np = np.array(
        [
            [linear_ml.x.x, linear_ml.x.y, linear_ml.x.z],
            [linear_ml.y.x, linear_ml.y.y, linear_ml.y.z],
            [linear_ml.z.x, linear_ml.z.y, linear_ml.z.z],
        ]
    )
    return rotation_np, np.array([shift_ml.x, shift_ml.y, shift_ml.z])


@pytest.mark.parity("procrustes", "open3d")
def test_procrustes_matches_open3d(device: str) -> None:
    """
    Closed-form Kabsch against Open3D's, with the correspondence handed to both.

    Open3D's ``TransformationEstimationPointToPoint.compute_transformation`` takes an explicit
    correspondence list, which is exactly ordito's ``procrustes`` contract, so this is Class A on
    the 4x4 matrix -- no ICP loop, no nearest-neighbour search, just the SVD. Measured worst entry
    deviation **1.4e-7**, well inside the 1e-5 asserted here.

    ``with_scaling=False`` on Open3D's side pairs with ``scale=False``; the two also agree that a
    reflection must not be introduced, which the determinant check pins.
    """
    rng = np.random.default_rng(10)
    target_np = rng.standard_normal((300, 3)).astype(np.float32)
    rotation_np, translation_np = _rigid_transform(0.15, [0.2, 0.7, 0.1], [0.05, -0.03, 0.04])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)

    matrix_wp, _transformed_wp, _cost = od.registration.procrustes(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        reflection=False,
        scale=False,
    )

    correspondence = o3d.utility.Vector2iVector(np.stack([np.arange(300), np.arange(300)], axis=1))
    matrix_o3d = np.asarray(
        o3d.pipelines.registration.TransformationEstimationPointToPoint(
            with_scaling=False
        ).compute_transformation(
            points_to_open3d(source_np), points_to_open3d(target_np), correspondence
        )
    )

    assert np.allclose(matrix_wp.numpy()[0], matrix_o3d, rtol=1e-5, atol=1e-5)
    assert np.isclose(np.linalg.det(matrix_o3d[:3, :3]), 1.0, atol=1e-5)


@pytest.mark.parity("procrustes", "pytorch3d")
def test_procrustes_matches_pytorch3d(device: str) -> None:
    """
    Class B: ``corresponding_points_alignment`` is a **row-vector** convention, so ``R`` transposes.

    pytorch3d solves ``s * X @ R + T = Y`` where ordito returns a column-vector ``wp.mat44``, so
    the reference's ``R`` is ordito's linear block divided by the scale and **transposed**:
    measured 2.54e-07. The translation needs no transform (2.38e-07) and the scale comes back
    1.29999983 against pytorch3d's 1.30000031 on a planted 1.3 -- so the pair pins the scale too,
    which is the part ``estimate_scale=False`` would silently drop.

    This is the second pair ``ordito/registration.py``'s prose has been asserting with nothing
    running pytorch3d.
    """
    rng = np.random.default_rng(11)
    a_np = rng.normal(size=(200, 3)).astype(np.float32)
    angle = 0.3
    rotation_np = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    b_np = (1.3 * (a_np @ rotation_np.T) + np.array([0.4, -0.2, 0.7], np.float32)).astype(
        np.float32
    )
    aligned_p3d = p3d_ops.corresponding_points_alignment(
        points_to_torch(a_np, device), points_to_torch(b_np, device), estimate_scale=True
    )
    matrix_wp = od.registration.procrustes(
        points_to_warp(a_np, device), points_to_warp(b_np, device), return_cost=False
    )
    matrix_np = matrix_wp.numpy()[0]
    linear_np = matrix_np[:3, :3]
    scale = float(np.linalg.norm(linear_np[:, 0]))

    assert np.allclose(float(aligned_p3d.s[0]), 1.3, rtol=1e-5, atol=1e-5)
    assert np.allclose(scale, float(aligned_p3d.s[0]), rtol=1e-5, atol=1e-5)
    assert np.allclose((linear_np / scale).T, aligned_p3d.R[0].cpu().numpy(), rtol=1e-5, atol=1e-6)
    assert np.allclose(matrix_np[:3, 3], aligned_p3d.T[0].cpu().numpy(), rtol=1e-5, atol=1e-6)


def _noisy_similarity_sets(
    n_sets: int, n_points: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``n_sets`` point sets, each a noisy similarity of its source, and per-pair weights."""
    rng = np.random.default_rng(seed)
    a_np = rng.normal(size=(n_sets, n_points, 3)) * [3.0, 1.5, 0.7] + rng.normal(
        size=(n_sets, 1, 3)
    )
    b_np = np.empty_like(a_np)
    for s in range(n_sets):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        scale = rng.uniform(0.5, 2.0)
        b_np[s] = scale * a_np[s] @ q.T + rng.normal(size=3) * 5.0
    b_np += rng.normal(scale=0.05, size=b_np.shape)
    weights_np = rng.uniform(0.2, 1.0, size=(n_sets, n_points))
    return a_np.astype(np.float32), b_np.astype(np.float32), weights_np.astype(np.float32)


@pytest.mark.parametrize("estimate_scale", [True, False])
@pytest.mark.parametrize("allow_reflection", [True, False])
@pytest.mark.parity("procrustes_from_offsets", "pytorch3d")
def test_procrustes_from_offsets_matches_pytorch3d(
    device: str, estimate_scale: bool, allow_reflection: bool
) -> None:
    """
    Class B against ``corresponding_points_alignment``, batched: ``R`` transposes.

    pytorch3d fits a batch of equal-size sets at once, with Umeyama's least-squares scale, which
    is the scale this function takes (``procrustes`` takes trimesh's spread ratio, which a noisy
    fit makes differ). Its row-vector ``s X R + T`` gives ordito's linear block as ``s R^T``. Half
    the sets' targets are mirrored, so with reflections allowed the reference's rotations have both
    determinant signs, and without they are all proper.

    Uniform weights only: pytorch3d multiplies both centred clouds by the weights, so its
    covariance and scale weigh a pair by ``w^2`` while its centroids weigh it by ``w``, which is not
    the weighted least-squares fit (0.12 apart on these sets, where ordito and a ``float64`` NumPy
    Umeyama agree to 2e-6). The weighted fit is pinned against trimesh per set and against the
    NumPy oracle in the robust test.
    """
    n_sets, n_points = 24, 40
    a_np, b_np, _ = _noisy_similarity_sets(n_sets, n_points, seed=3)
    b_np[::2, :, 0] *= -1.0
    aligned_p3d = p3d_ops.corresponding_points_alignment(
        torch.from_numpy(a_np).to(device),
        torch.from_numpy(b_np).to(device),
        estimate_scale=estimate_scale,
        allow_reflection=allow_reflection,
    )
    rotation_p3d = aligned_p3d.R.cpu().numpy()
    scale_p3d = aligned_p3d.s.cpu().numpy()
    signs = np.sign(np.linalg.det(rotation_p3d))
    assert set(signs) == ({-1.0, 1.0} if allow_reflection else {1.0})
    assert np.ptp(scale_p3d) > 0.5 if estimate_scale else np.all(scale_p3d == 1.0)

    matrices_np = od.registration.procrustes_from_offsets(
        points_to_warp(a_np.reshape(-1, 3), device),
        points_to_warp(b_np.reshape(-1, 3), device),
        wp.array(np.arange(n_sets + 1, dtype=np.int32) * n_points, dtype=wp.int32, device=device),
        reflection=allow_reflection,
        scale=estimate_scale,
    ).numpy()

    linear_p3d = scale_p3d[:, None, None] * np.transpose(rotation_p3d, (0, 2, 1))
    assert np.allclose(matrices_np[:, :3, :3], linear_p3d, rtol=1e-5, atol=1e-5)
    assert np.allclose(matrices_np[:, :3, 3], aligned_p3d.T.cpu().numpy(), rtol=1e-5, atol=1e-5)
    assert np.array_equal(matrices_np[:, 3], np.tile([0.0, 0.0, 0.0, 1.0], (n_sets, 1)))


@pytest.mark.parity("procrustes_from_offsets", "trimesh")
def test_procrustes_from_offsets_matches_trimesh_per_set(device: str) -> None:
    """
    Class A against ``trimesh.registration.procrustes`` run on each set, sets of ragged sizes.

    Without scaling the two scales agree (both one), so trimesh is a per-set oracle for the
    rotation and translation. The sets range from one pair to more than a block's lanes, and an
    empty set and a set whose weights are all zero both come back as the identity.
    """
    rng = np.random.default_rng(8)
    sizes = [5, 0, 1, 130, 64, 7, 3]
    a_np, b_np, _ = _noisy_similarity_sets(1, sum(sizes), seed=9)
    a_np, b_np = a_np[0], b_np[0]
    for start in np.cumsum([0, *sizes[:-1]]):  # every set its own motion
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        q *= np.sign(np.linalg.det(q))
        b_np[start:] = (b_np[start:] @ q.T + rng.normal(size=3)).astype(np.float32)
    weights_np = rng.uniform(0.2, 1.0, size=len(a_np)).astype(np.float32)
    offsets_np = np.cumsum([0, *sizes]).astype(np.int32)
    weightless = 5
    weights_np[offsets_np[weightless] : offsets_np[weightless + 1]] = 0.0

    matrices_np = od.registration.procrustes_from_offsets(
        points_to_warp(a_np, device),
        points_to_warp(b_np, device),
        wp.array(offsets_np, dtype=wp.int32, device=device),
        wp.array(weights_np, dtype=wp.float32, device=device),
        reflection=False,
        scale=False,
    ).numpy()

    assert matrices_np.shape == (len(sizes), 4, 4)
    for s, size in enumerate(sizes):
        span = slice(offsets_np[s], offsets_np[s + 1])
        if size == 0 or s == weightless:
            assert np.array_equal(matrices_np[s], np.eye(4))
            continue
        if size < 3:  # the rotation about a single pair is arbitrary: compare where it maps it
            moved_np = a_np[span] @ matrices_np[s, :3, :3].T + matrices_np[s, :3, 3]
            assert np.allclose(moved_np, b_np[span], rtol=1e-5, atol=1e-5)
            continue
        matrix_tm, _, _ = tm_reg.procrustes(
            a_np[span].astype(np.float64),
            b_np[span].astype(np.float64),
            weights=weights_np[span].astype(np.float64),
            reflection=False,
            scale=False,
        )
        assert not np.allclose(matrix_tm, np.eye(4), atol=1e-2)
        assert np.allclose(matrices_np[s], matrix_tm, rtol=1e-5, atol=2e-5)


def _robust_similarities_np(
    a_np: np.ndarray,
    b_np: np.ndarray,
    weights_np: np.ndarray,
    rounds: int,
    huber_scale: float,
    huber_floor: float,
    cumulative: bool,
    lower_median: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """IRLS Umeyama fits of ``(k, n, 3)`` sets in ``float64``: matrices and last fit weights."""

    def fit(w: np.ndarray) -> np.ndarray:
        matrices = np.zeros((len(a_np), 4, 4))
        for s in range(len(a_np)):
            p = w[s] / w[s].sum()
            ac, bc = p @ a_np[s], p @ b_np[s]
            cov = ((b_np[s] - bc) * p[:, None]).T @ (a_np[s] - ac)
            u, sigma, vt = np.linalg.svd(cov)
            d = np.ones(3)
            d[2] = np.sign(np.linalg.det(u @ vt))
            rotation = (u * d) @ vt
            scale = (sigma * d).sum() / (p @ ((a_np[s] - ac) ** 2).sum(axis=1))
            matrices[s, :3, :3] = scale * rotation
            matrices[s, :3, 3] = bc - scale * rotation @ ac
            matrices[s, 3, 3] = 1.0
        return matrices

    fit_weights = weights_np.astype(np.float64)
    matrices = fit(fit_weights)
    for _ in range(rounds):
        moved = np.einsum("kij,knj->kni", matrices[:, :3, :3], a_np) + matrices[:, None, :3, 3]
        residual = np.linalg.norm(moved - b_np, axis=2)
        method = "lower" if lower_median else "linear"
        median = np.quantile(residual, 0.5, axis=1, method=method, keepdims=True)
        delta = np.maximum(huber_scale * median, huber_floor)
        factor = np.where(residual <= delta, 1.0, delta / np.maximum(residual, 1e-30))
        fit_weights = (fit_weights if cumulative else weights_np) * factor
        matrices = fit(fit_weights)
    return matrices, fit_weights


@pytest.mark.parametrize(
    ("cumulative", "lower_median", "n_points"),
    [(False, False, 40), (True, True, 40), (False, True, 33), (True, False, 33)],
)
def test_procrustes_from_offsets_robust_rounds(
    device: str, cumulative: bool, lower_median: bool, n_points: int
) -> None:
    """
    Not a library comparison: no reference library reweights a Procrustes fit; a NumPy IRLS oracle.

    The oracle is the reweighting the docstring states, in ``float64``: Umeyama fits, residuals
    under the last fit, ``delta = max(huber_scale * median, huber_floor)`` and factors
    ``min(1, delta / r)``, against the base or the previous weights. A fifth of each set's targets
    are thrown far off, so the robust fits must differ from the plain one by a large margin
    (asserted) and come back near the planted motion; the median convention matters on the even
    sets (both are parametrized) and is moot on the odd ones.
    """
    n_sets, rounds = 6, 4
    a_np, b_np, weights_np = _noisy_similarity_sets(n_sets, n_points, seed=21)
    clean_np = b_np.copy()
    rng = np.random.default_rng(22)
    outliers = rng.random(size=(n_sets, n_points)) < 0.2
    b_np[outliers] += rng.normal(scale=4.0, size=(int(outliers.sum()), 3)).astype(np.float32)

    matrices_wp, fit_weights_wp = od.registration.procrustes_from_offsets(
        points_to_warp(a_np.reshape(-1, 3), device),
        points_to_warp(b_np.reshape(-1, 3), device),
        wp.array(np.arange(n_sets + 1, dtype=np.int32) * n_points, dtype=wp.int32, device=device),
        wp.array(weights_np.reshape(-1), dtype=wp.float32, device=device),
        reflection=False,
        robust_rounds=rounds,
        huber_floor=0.02,
        cumulative=cumulative,
        lower_median=lower_median,
        return_weights=True,
    )
    matrices_np = matrices_wp.numpy()
    options = (1.5, 0.02, cumulative, lower_median)
    matrices_ref, weights_ref = _robust_similarities_np(a_np, b_np, weights_np, rounds, *options)
    plain_ref, _ = _robust_similarities_np(a_np, b_np, weights_np, 0, *options)
    clean_ref, _ = _robust_similarities_np(a_np, clean_np, weights_np, 0, *options)

    assert np.abs(plain_ref - matrices_ref).max() > 0.1  # the rounds matter
    assert np.abs(clean_ref - matrices_ref).max() < 0.1  # and recover the motion
    assert np.allclose(matrices_np, matrices_ref, rtol=1e-4, atol=1e-4)
    assert np.allclose(fit_weights_wp.numpy(), weights_ref.reshape(-1), rtol=1e-4, atol=1e-5)


def test_procrustes_from_offsets_repeats_and_reports_weights(device: str) -> None:
    """
    Not a library comparison: the fit repeats bit for bit, and its weight report is the input's.

    Eight robust calls give the same bits with the deterministic setting off as well (the fit has
    no atomics). With no rounds the reported weights are the given weights, or ones, and the
    matrices equal the call without ``return_weights``.
    """
    n_sets, n_points = 300, 70
    a_np, b_np, weights_np = _noisy_similarity_sets(n_sets, n_points, seed=4)
    a_wp = points_to_warp(a_np.reshape(-1, 3), device)
    b_wp = points_to_warp(b_np.reshape(-1, 3), device)
    offsets_wp = wp.array(
        np.arange(n_sets + 1, dtype=np.int32) * n_points, dtype=wp.int32, device=device
    )
    weights_wp = wp.array(weights_np.reshape(-1), dtype=wp.float32, device=device)
    with od.config.deterministic(False):
        runs = [
            od.registration.procrustes_from_offsets(
                a_wp, b_wp, offsets_wp, weights_wp, robust_rounds=3
            ).numpy()
            for _ in range(8)
        ]
    assert all(np.array_equal(run, runs[0]) for run in runs)

    plain_wp = od.registration.procrustes_from_offsets(a_wp, b_wp, offsets_wp, weights_wp)
    matrices_wp, reported_wp = od.registration.procrustes_from_offsets(
        a_wp, b_wp, offsets_wp, weights_wp, return_weights=True
    )
    assert np.array_equal(matrices_wp.numpy(), plain_wp.numpy())
    assert np.array_equal(reported_wp.numpy(), weights_np.reshape(-1))
    _, ones_wp = od.registration.procrustes_from_offsets(
        a_wp, b_wp, offsets_wp, return_weights=True
    )
    assert np.array_equal(ones_wp.numpy(), np.ones(n_sets * n_points, dtype=np.float32))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"b": 4}, "a and b must have the same length"),
        ({"weights": 4}, "weights must have the same length"),
        ({"offsets": 0}, "offsets must hold at least"),
        ({"robust_rounds": -1}, "robust_rounds must be non-negative"),
        ({"huber_scale": 0.0}, "huber_scale must be positive"),
        ({"huber_floor": -1.0}, "huber_floor must be non-negative"),
    ],
)
def test_procrustes_from_offsets_validates_its_input(
    device: str, change: dict[str, float], message: str
) -> None:
    """Not a library comparison: every guard the docstring lists raises, naming its argument."""
    points_np = np.random.default_rng(1).normal(size=(5, 3)).astype(np.float32)
    b_count = int(change.get("b", 5))
    weights_count = int(change.get("weights", 5))
    offsets_np = np.array([0, 5][: int(change.get("offsets", 2))], dtype=np.int32)
    with pytest.raises(ValueError, match=message):
        od.registration.procrustes_from_offsets(
            points_to_warp(points_np, device),
            points_to_warp(points_np[:b_count], device),
            wp.array(offsets_np, dtype=wp.int32, device=device),
            wp.ones(weights_count, dtype=wp.float32, device=device),
            robust_rounds=int(change.get("robust_rounds", 0)),
            huber_scale=change.get("huber_scale", 1.5),
            huber_floor=change.get("huber_floor", 0.0),
        )
    sets_wp = od.registration.procrustes_from_offsets(
        points_to_warp(points_np, device),
        points_to_warp(points_np, device),
        wp.zeros(1, dtype=wp.int32, device=device),
    )
    assert sets_wp.shape == (0,)


@pytest.mark.parity("icp_point_cloud", "pytorch3d")
def test_icp_point_cloud_matches_pytorch3d(device: str) -> None:
    """
    Class B: ``iterative_closest_point``'s converged transform, under the same ``R`` transpose.

    The **converged transform and its residual** are what is compared, not the iteration count:
    pytorch3d's stopping rule is its own ``relative_rmse_thr`` and it reached this fixture's answer
    in 4 iterations where ordito's threshold takes its own number, so a count comparison would be
    pinning two different rules. Measured 4.17e-07 on the rotation and 2.35e-07 on the
    translation for a 300-point cloud under a planted 0.15 rad rotation, with pytorch3d's own
    ``rmse`` at 4.03e-07 and ordito's cost at 1.4e-13.

    ``estimate_scale=False`` matches ordito's ``scale=False`` default, and the pair is
    correspondence-free on both sides -- each iteration re-runs its own nearest-neighbour search,
    which is the formulation ``ordito/registration.py``'s docstring credits to pytorch3d. A
    prebuilt ``target_index`` (``bvh_from_points`` of the target) converges to the same transform.
    """
    rng = np.random.default_rng(11)
    a_np = rng.normal(size=(300, 3)).astype(np.float32)
    angle = 0.15
    rotation_np = np.array(
        [
            [np.cos(angle), 0.0, np.sin(angle)],
            [0.0, 1.0, 0.0],
            [-np.sin(angle), 0.0, np.cos(angle)],
        ],
        dtype=np.float32,
    )
    b_np = (a_np @ rotation_np.T + np.array([0.05, 0.02, -0.03], np.float32)).astype(np.float32)
    solution_p3d = p3d_ops.iterative_closest_point(
        points_to_torch(a_np, device), points_to_torch(b_np, device), estimate_scale=False
    )
    matrix_wp, _, cost = od.registration.icp(
        points_to_warp(a_np, device), points_to_warp(b_np, device)
    )
    matrix_np = matrix_wp.numpy()[0]

    assert bool(solution_p3d.converged)
    assert solution_p3d.rmse is not None
    assert float(solution_p3d.rmse[0]) < 1e-5
    assert cost < 1e-9
    assert np.allclose(
        matrix_np[:3, :3].T, solution_p3d.RTs.R[0].cpu().numpy(), rtol=1e-5, atol=1e-6
    )
    assert np.allclose(matrix_np[:3, 3], solution_p3d.RTs.T[0].cpu().numpy(), rtol=1e-5, atol=1e-6)

    target_wp = points_to_warp(b_np, device)
    matrix_prebuilt_wp, _, _ = od.registration.icp(
        points_to_warp(a_np, device),
        target_wp,
        target_index=od.neighbors.bvh_from_points(target_wp, leaf_size=1),
    )
    assert np.allclose(matrix_prebuilt_wp.numpy()[0], matrix_np, rtol=1e-5, atol=1e-6)


@pytest.mark.parity("icp_point_cloud", "open3d", "trimesh")
def test_icp_point_to_point_matches_open3d_and_trimesh(device: str) -> None:
    """
    ICP against both references by the recovered *transform*, not by each side's own cost.

    Each side reaching a low cost on its own is two independent self-consistency checks rather than
    a comparison -- both could converge to different transforms and still pass. Here the three
    transforms are applied to the same source and the resulting point clouds compared directly,
    which is what "the same registration" means. The target is a transformed copy of the source,
    so the answer is also known in closed form, and ordito must recover it exactly (a near-zero
    cost and RMS): that is what would catch a converged-but-wrong fit.

    Class A on the transformed source, which is ordito's returned cloud and each reference's matrix
    applied to the same input. The offset is small (0.15 rad, 0.07 translation) so the
    nearest-neighbour correspondence is unique and the three solvers share one basin; without that
    they may legitimately land in different local minima. All three recover the exact alignment and
    agree to **2.6e-06** per coordinate, worst over both devices, so the bound is ``8e-6``, inside
    the standard ``1e-5``; ordito's RMS to the target is **1.1e-06**, bounded at ``3.5e-6``. A
    solver landing in a different minimum would miss by orders of magnitude, not by a tolerance.
    """
    rng = np.random.default_rng(10)
    target_np = rng.standard_normal((300, 3)).astype(np.float32)
    rotation_np, translation_np = _rigid_transform(0.15, [0.2, 0.7, 0.1], [0.05, -0.03, 0.04])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)

    _matrix_wp, transformed_wp, cost_wp = od.registration.icp(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        max_iterations=100,
        reflection=False,
        scale=False,
    )

    result_o3d = o3d.pipelines.registration.registration_icp(
        points_to_open3d(source_np),
        points_to_open3d(target_np),
        1e9,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )
    matrix_o3d = np.asarray(result_o3d.transformation)
    moved_o3d = (matrix_o3d[:3, :3] @ source_np.T).T + matrix_o3d[:3, 3]

    _matrix_tm, moved_tm, _cost_tm = tm_reg.icp(
        source_np.astype(np.float64),
        target_np.astype(np.float64),
        threshold=-np.inf,
        max_iterations=100,
        scale=False,
        reflection=False,
    )

    assert np.allclose(transformed_wp.numpy(), moved_o3d, rtol=0.0, atol=8e-6)
    assert np.allclose(transformed_wp.numpy(), moved_tm, rtol=0.0, atol=8e-6)
    # All three land on the target itself, so none of the above is a comparison of two failures.
    assert _rms(transformed_wp.numpy(), target_np) < 3.5e-6
    assert cost_wp < 1e-6


@pytest.mark.parametrize("method", ["trimesh", "open3d", "pytorch3d"])
def test_icp_library_names_are_all_points(
    device: str, method: Literal["trimesh", "open3d", "pytorch3d"]
) -> None:
    """
    Ordito against ordito: each library name is the default ``"all_points"``, bit for bit.

    The aliases name the libraries the default reproduces, which are its oracles
    (``test_icp_point_to_point_matches_open3d_and_trimesh`` and
    ``test_icp_point_cloud_matches_pytorch3d``).
    """
    rng = np.random.default_rng(12)
    target_np = rng.standard_normal((300, 3)).astype(np.float32)
    rotation_np, translation_np = _rigid_transform(0.15, [0.2, 0.7, 0.1], [0.05, -0.03, 0.04])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)
    source_wp = points_to_warp(source_np, device)
    target_wp = points_to_warp(target_np, device)

    matrix_wp, transformed_wp, cost_wp = od.registration.icp(source_wp, target_wp)
    alias_matrix_wp, alias_transformed_wp, alias_cost_wp = od.registration.icp(
        source_wp, target_wp, method=method
    )
    assert _rms(transformed_wp.numpy(), target_np) < 3.5e-6  # non-vacuity: it aligned
    assert np.array_equal(alias_matrix_wp.numpy(), matrix_wp.numpy())
    assert np.array_equal(alias_transformed_wp.numpy(), transformed_wp.numpy())
    assert alias_cost_wp == cost_wp


@pytest.mark.parity("icp_point_cloud", "meshlib")
def test_icp_point_to_point_matches_meshlib(device: str) -> None:
    """
    Class A on the recovered transform: MeshLib's ``ICP`` lands on the same one, to **9.1e-07**.

    Compared the way the open3d and trimesh pairing above is -- by the transform, not by each
    side's own cost, since two solvers reaching a low cost independently is not a comparison. Four
    parameters have to be set for that to be a like-for-like run, and each is a real choice rather
    than boilerplate:

    - ``ICPMethod.PointToPoint``, because MeshLib's default is **point-to-plane**, which is
      ordito's *other* function;
    - ``iterLimit``, matched to ``max_iterations``;
    - a ``samplingVoxelSize`` small relative to the cloud, since the constructor overload taking one
      *subsamples* both clouds and a coarse value would register two different point sets;
    - ``MeshOrPoints`` wrappers, which is how the class accepts a cloud rather than a mesh.

    The clouds are related by a small rigid motion (8 degrees) so the nearest-neighbour
    correspondence is unique and both solvers are in the same basin -- without that, two ICPs may
    legitimately reach different local minima and no comparison is meaningful. Both leave the same
    residual (0.1607 on this fixture, which is the sphere's own rotational near-degeneracy, not a
    failure), and that equality is asserted too: it is what says they converged to the same place
    rather than agreeing on a transform by chance. Worst over both devices: the transform to
    **9.1e-07** and the residuals to **2.7e-06** relative, bounded at ``3e-6`` and ``1e-5``.
    """
    sphere_tm = tm.creation.icosphere(subdivisions=3)
    target_np = np.ascontiguousarray(sphere_tm.vertices)
    rotation_np, translation_np = _rigid_transform(
        np.deg2rad(8.0), [0.2, 0.9, 0.3], [0.05, -0.03, 0.04]
    )
    source_np = np.ascontiguousarray(target_np @ rotation_np.T + translation_np)

    matrix_wp, transformed_wp, _cost_wp = od.registration.icp(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        max_iterations=30,
        reflection=False,
        scale=False,
    )
    matrix_np = matrix_wp.numpy()[0]

    icp_ml = mm.ICP(
        mm.MeshOrPoints(points_to_meshlib(source_np)),
        mm.MeshOrPoints(points_to_meshlib(target_np)),
        mm.AffineXf3f(),
        mm.AffineXf3f(),
        0.05,
    )
    properties_ml = mm.ICPProperties()
    properties_ml.iterLimit = 30
    properties_ml.method = mm.ICPMethod.PointToPoint  # its default is point-to-plane
    icp_ml.setParams(properties_ml)
    transform_ml = icp_ml.calculateTransformation()
    rotation_ml, translation_ml = _affine_ml_to_numpy(transform_ml)

    # Non-vacuity: the reference actually moved the cloud, and by more than a rounding error.
    assert np.abs(rotation_ml - np.eye(3)).max() > 1e-3
    assert np.allclose(matrix_np[:3, :3], rotation_ml, rtol=0.0, atol=3e-6)
    assert np.allclose(matrix_np[:3, 3], translation_ml, rtol=0.0, atol=3e-6)

    # And they converged to the same place: the same residual, both below the starting offset.
    moved_ml = source_np @ rotation_ml.T + translation_ml
    assert np.isclose(_rms(transformed_wp.numpy(), target_np), _rms(moved_ml, target_np), rtol=1e-5)
    assert _rms(transformed_wp.numpy(), target_np) < _rms(source_np, target_np)


@pytest.mark.parametrize("robust_kernel", ["none", "tukey"])
@pytest.mark.parity("icp_point_to_plane_cloud", "open3d")
@pytest.mark.parity("icp_point_to_plane_tukey", "open3d")
def test_icp_point_to_plane_matches_open3d(
    device: str, robust_kernel: _RobustKernel, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A on the transformed source: point-to-plane ICP against Open3D's, plain and robust.

    Both benchmark groups are the same solver at two robust-kernel settings, and Open3D exposes the
    matching pair -- ``TransformationEstimationPointToPlane()`` and the same wrapped in
    ``TukeyLoss(k=)`` -- so the parameter maps one-for-one, which is not true of most rows in this
    module.

    Compared by the recovered alignment rather than by each side's cost, for the reason given in
    ``test_icp_point_to_point_matches_open3d_and_trimesh``. Measured worst per-point deviation
    **8.9e-07** over both kernels and both devices, against the ``3e-6`` bound here (inside the
    standard ``1e-5``); both land on
    the target to RMS **4.7e-07** (ordito) and 1.2e-07 (Open3D), bounded at ``1.5e-6``. A
    linearized step solved differently on the two sides would stop at a different iterate and
    miss these bounds by orders of magnitude.
    """
    mesh_tm, _mesh_tm_wp = sphere_irregular
    target_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    normals_np = np.asarray(mesh_tm.vertex_normals, dtype=np.float32)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)
    scale = 0.1

    _matrix_wp, transformed_wp, _cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        target_normals=points_to_warp(normals_np, device),
        max_iterations=50,
        threshold=-np.inf,
        robust_kernel=robust_kernel,
        robust_scale=scale,
    )

    estimation_o3d = o3d.pipelines.registration.TransformationEstimationPointToPlane(
        o3d.pipelines.registration.TukeyLoss(k=scale)
        if robust_kernel == "tukey"
        else o3d.pipelines.registration.L2Loss()
    )
    result_o3d = o3d.pipelines.registration.registration_icp(
        points_to_open3d(source_np),
        points_to_open3d(target_np, normals_np),
        1e9,
        np.eye(4),
        estimation_o3d,
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )
    matrix_o3d = np.asarray(result_o3d.transformation)
    moved_o3d = (matrix_o3d[:3, :3] @ source_np.T).T + matrix_o3d[:3, 3]

    assert np.allclose(transformed_wp.numpy(), moved_o3d, rtol=0.0, atol=3e-6)
    assert _rms(transformed_wp.numpy(), target_np) < 1.5e-6
    assert _rms(moved_o3d, target_np) < 1.5e-6


@pytest.mark.parity("icp_point_to_plane_huber", "open3d")
def test_icp_point_to_plane_huber_matches_open3d(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A on the transformed source: Huber point-to-plane ICP against Open3D's ``HuberLoss``.

    Both weight a residual ``r`` by ``min(1, k / |r|)``. A tenth of the source is thrown off the
    surface (outliers) so the Huber optimum is not the clean alignment, and the weights decide
    where each fit lands: ordito's unweighted fit ends 8.3e-2 away from Open3D's Huber fit
    (asserted above 1e-3), while the two Huber fits agree to 9.3e-7 per point on both devices over
    50 pinned iterations (Open3D's relative stops set to zero), inside the ``1e-5`` bound.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    target_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    normals_np = np.asarray(mesh_tm.vertex_normals, dtype=np.float32)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)
    rng = np.random.default_rng(3)
    outliers = rng.choice(source_np.shape[0], source_np.shape[0] // 10, replace=False)
    source_np[outliers] += rng.normal(scale=0.3, size=(outliers.size, 3)).astype(np.float32)
    scale = 0.02
    criteria_o3d = o3d.pipelines.registration.ICPConvergenceCriteria(
        relative_fitness=0.0, relative_rmse=0.0, max_iteration=50
    )

    def register(robust_kernel: _RobustKernel) -> np.ndarray:
        _matrix_wp, transformed_wp, _cost_wp = od.registration.icp_point_to_plane(
            points_to_warp(source_np, device),
            points_to_warp(target_np, device),
            target_normals=points_to_warp(normals_np, device),
            max_iterations=50,
            threshold=-np.inf,
            robust_kernel=robust_kernel,
            robust_scale=scale,
        )
        return transformed_wp.numpy()

    huber_wp = register("huber")
    result_o3d = o3d.pipelines.registration.registration_icp(
        points_to_open3d(source_np),
        points_to_open3d(target_np, normals_np),
        1e9,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.HuberLoss(k=scale)
        ),
        criteria_o3d,
    )
    matrix_o3d = np.asarray(result_o3d.transformation)
    huber_o3d = (matrix_o3d[:3, :3] @ source_np.T).T + matrix_o3d[:3, 3]

    # Non-vacuity: without the weights the fit lands elsewhere, so agreement tests the kernel.
    assert np.abs(register("none") - huber_o3d).max() > 1e-3
    assert np.allclose(huber_wp, huber_o3d, rtol=0.0, atol=1e-5)


@pytest.mark.parity("icp_point_to_plane_cloud", "open3d")
@pytest.mark.parametrize("max_iterations", [0, 1, 3, 30])
def test_icp_point_to_plane_cost_matches_open3d_evaluation(
    device: str, max_iterations: int, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class B (``cost == rmse^2 * n``): ``cost`` is Open3D's own evaluation of the returned pose.

    ``registration_icp`` returns the evaluation of its final transformation over correspondences
    searched again at that pose, and scores the initial transformation when no iteration runs.
    Both halves come straight from Open3D here: ``evaluate_registration`` re-searches the
    correspondences at ordito's returned ``matrix``, and the point-to-plane estimator's
    ``compute_rmse`` scores them as ``sqrt(mean((n . (p - q))^2))``. So ``cost`` -- ``sum r^2`` for
    ``"none"`` -- must equal ``rmse^2`` times the correspondence count, the named transform.

    The 0-, 1- and 3-iteration arms are what bind it: a ``cost`` taken one step before the returned
    pose fails them by ``inf``, 75x and 15x (mutation probe), and the converged arm is where the two
    conventions meet.
    """
    mesh_tm, _mesh_tm_wp = sphere_irregular
    target_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    normals_np = np.asarray(mesh_tm.vertex_normals, dtype=np.float32)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = (target_np @ rotation_np.T + translation_np).astype(np.float32)

    _matrix_wp, transformed_wp, cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        target_normals=points_to_warp(normals_np, device),
        max_iterations=max_iterations,
        threshold=-np.inf,
    )

    # Open3D is handed the returned points themselves rather than re-applying ``matrix`` in
    # float64 to the source: the two are the same pose to float32 rounding, which at the
    # 3-iteration arm is 4e-4 of the objective, and
    # ``test_icp_point_to_plane_mesh_transformed_is_matrix_image`` already pins that they agree.
    moved_o3d = points_to_open3d(transformed_wp.numpy())
    target_o3d = points_to_open3d(target_np, normals_np)
    evaluation_o3d = o3d.pipelines.registration.evaluate_registration(moved_o3d, target_o3d, 1e9)
    correspondences_o3d = evaluation_o3d.correspondence_set
    assert len(correspondences_o3d) == source_np.shape[0]  # every point corresponds at 1e9
    rmse_o3d = o3d.pipelines.registration.TransformationEstimationPointToPlane().compute_rmse(
        moved_o3d, target_o3d, correspondences_o3d
    )
    cost_o3d = rmse_o3d**2 * len(correspondences_o3d)
    assert cost_o3d > 0.0  # non-vacuity: a zero objective would match any zero cost
    # Measured 5.2e-07 relative, worst arm and device.
    assert np.isclose(cost_wp, cost_o3d, rtol=2e-6, atol=1e-9), (cost_wp, cost_o3d)


@pytest.mark.parity("icp_point_to_plane_cloud", "meshlib")
def test_icp_point_to_plane_matches_meshlib(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class A on the recovered transform: the same solver object, at its **default** method.

    ``ICPMethod.PointToPlane`` is what ``ICPProperties`` starts at, so this pairing is the one that
    needs no method override -- and the point-to-*point* pairing in
    [`test_icp_point_to_point_matches_meshlib`] is the one that does. The default is asserted rather
    than assumed, through ``getParams()``, so a future rebinding that changed it would fail here
    instead of silently comparing two different solvers.

    The other requirement is on the *input*: MeshLib reads the normals off the **reference** cloud,
    so it is built through ``points_to_meshlib(points, normals)`` with the same per-vertex normals
    ordito is handed. Without them the constructor accepts the cloud and the linearized step has no
    plane to project onto.

    Measured on ``sphere_irregular`` misaligned by 0.08 rad, worst over both devices: the
    transforms agree to **3.0e-07** and the moved clouds to **7.3e-07** per point, against a
    starting RMS of 0.194 -- bounded at ``1e-6`` and ``2.5e-6`` -- and both sides genuinely
    converged (final RMS 3.1e-07 and 9.0e-08, bounded at ``1e-6``).
    """
    mesh_tm, _mesh_wp = sphere_irregular
    target_np = np.ascontiguousarray(mesh_tm.vertices)
    normals_np = np.ascontiguousarray(mesh_tm.vertex_normals)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = np.ascontiguousarray(target_np @ rotation_np.T + translation_np)

    matrix_wp, transformed_wp, _cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        target_normals=points_to_warp(normals_np, device),
        max_iterations=50,
        threshold=-np.inf,
    )
    matrix_np = matrix_wp.numpy()[0]

    icp_ml = mm.ICP(
        mm.MeshOrPoints(points_to_meshlib(source_np)),
        mm.MeshOrPoints(points_to_meshlib(target_np, normals_np)),  # normals live on the reference
        mm.AffineXf3f(),
        mm.AffineXf3f(),
        0.02,
    )
    properties_ml = mm.ICPProperties()
    properties_ml.iterLimit = 50
    icp_ml.setParams(properties_ml)
    assert icp_ml.getParams().method == mm.ICPMethod.PointToPlane  # its default, unchanged
    transform_ml = icp_ml.calculateTransformation()
    rotation_ml, translation_ml = _affine_ml_to_numpy(transform_ml)
    moved_ml = source_np @ rotation_ml.T + translation_ml

    assert _rms(source_np, target_np) > 1e-2  # non-vacuity: the clouds start apart
    assert np.allclose(matrix_np[:3, :3], rotation_ml, rtol=0.0, atol=1e-6)
    assert np.allclose(matrix_np[:3, 3], translation_ml, rtol=0.0, atol=1e-6)
    assert np.allclose(transformed_wp.numpy(), moved_ml, rtol=0.0, atol=2.5e-6)
    # Both converged, rather than agreeing on a transform that fits nothing.
    assert _rms(transformed_wp.numpy(), target_np) < 1e-6
    assert _rms(moved_ml, target_np) < 1e-6


def test_icp_point_to_point_mesh(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.1, [0.2, 0.6, 0.3], [0.03, -0.02, 0.04])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)

    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device)

    _, transformed_wp, cost_od = od.registration.icp(
        source_wp, vertices_wp, faces_wp, max_iterations=60, reflection=False, scale=False
    )

    # Points register onto the surface (low cost); vertices realign closely (mild
    # tangential slide on the curved surface keeps RMS small but non-zero).
    assert cost_od < 1e-3
    assert _rms(transformed_wp.numpy(), vertices_np) < 5e-2

    # A prebuilt ``target_index`` gives both variants the transform their own build does, and a
    # structure of the other target kind is refused rather than read as the wrong one.
    target_index = wp.Mesh(vertices_wp, faces_wp)
    point_tree = od.neighbors.bvh_from_points(vertices_wp)
    for icp in (od.registration.icp, od.registration.icp_point_to_plane):
        matrix_wp, _, _ = icp(source_wp, vertices_wp, faces_wp, max_iterations=10)
        matrix_prebuilt_wp, _, _ = icp(
            source_wp, vertices_wp, faces_wp, max_iterations=10, target_index=target_index
        )
        assert np.allclose(matrix_prebuilt_wp.numpy(), matrix_wp.numpy(), rtol=1e-5, atol=1e-6)
        with pytest.raises(TypeError, match=r"must be a wp\.Mesh"):
            icp(source_wp, vertices_wp, faces_wp, max_iterations=10, target_index=point_tree)
    with pytest.raises(TypeError, match=r"must be a wp\.Bvh"):
        od.registration.icp(source_wp, vertices_wp, target_index=target_index)


def _p2p_convergence_call(
    device: str,
) -> partial[tuple[wp.array[wp.mat44], wp.array[wp.vec3], float]]:
    """Point-to-point ICP on a cloud whose cost falls smoothly over a dozen iterations."""
    rng = np.random.default_rng(24)
    target_np = rng.standard_normal((200, 3)).astype(np.float32)
    rotation_np, translation_np = _rigid_transform(0.7, [0.0, 0.0, 1.0], [0.3, -0.2, 0.1])
    source_np = target_np @ rotation_np.T + translation_np
    source_np = (source_np + 0.05 * rng.standard_normal(source_np.shape)).astype(np.float32)
    return partial(
        od.registration.icp,
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        reflection=False,
        scale=False,
    )


def test_icp_convergence_stop_matches_the_host_rule(device: str) -> None:
    """
    Not a library comparison: the device loop's convergence break against the host's rule.

    The iterations after the first run as one recorded device loop whose ``dim=1`` round kernel
    applies ``old_cost - cost < threshold`` itself. Iteration ``i`` keeps the fit whose cost a
    call pinned to ``i + 1`` iterations returns, so the pinned costs ``c(1), c(2), ...`` give the
    host's answer: the loop stops at the first ``k >= 2`` with ``c(k - 1) - c(k) < threshold`` and
    returns the pinned ``k``-iteration result -- to the bit on the CPU device, where every
    accumulation is serial. Non-vacuity: that stop lies strictly between the first iterations and
    the cap, and the pinned costs keep falling past it. Mutation probe: scaling the kernel's
    threshold by 0.1 or by 10 moves the stop and fails the matrix comparison.
    """
    call = _p2p_convergence_call(device)
    threshold, cap = 2.5e-3, 30
    pinned = [call(max_iterations=count, threshold=-np.inf) for count in range(cap + 1)]
    costs = [result[2] for result in pinned]
    stop = next(k for k in range(2, cap) if costs[k - 1] - costs[k] < threshold)
    assert 3 < stop < cap - 5
    assert costs[stop] - costs[stop + 3] > 0.0
    matrix_wp, transformed_wp, cost = call(max_iterations=cap, threshold=threshold)
    expected_matrix_wp, expected_transformed_wp, expected_cost = pinned[stop]
    if wp.get_device(device).is_cuda:
        assert np.allclose(matrix_wp.numpy(), expected_matrix_wp.numpy(), atol=1e-5)
        assert np.isclose(cost, expected_cost, rtol=1e-4)
    else:
        assert np.array_equal(matrix_wp.numpy(), expected_matrix_wp.numpy())
        assert np.array_equal(transformed_wp.numpy(), expected_transformed_wp.numpy())
        assert cost == expected_cost


@pytest.mark.parametrize("target", ["cloud", "mesh"])
@pytest.mark.parametrize(
    "options",
    [
        {"max_iterations": 0},
        {"max_iterations": 1},
        {"max_iterations": 4, "threshold": -np.inf},
        {"max_iterations": 30},
        {"max_iterations": 4, "threshold": -np.inf, "max_distance": 0.5},
    ],
    ids=["no_iteration", "one", "pinned", "converged", "gated"],
)
def test_icp_transformed_is_matrix_image(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], target: str, options: _IcpOptions
) -> None:
    """
    Not a library comparison: the returned points are the source under the returned matrix.

    The loop never moves the source: each correspondence pass moves its own point by the kept
    transform in registers, and ``transformed`` is written once after the loop. So a kept
    transform the output was not moved by -- the seed image returned after a real fit, or a fit
    kept that the output does not sit under -- shows up here. The initial transform is
    non-trivial, and every arm but the first must have moved it. Mutation probe: dropping the
    post-loop transform fails every arm that iterates.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.1, [0.2, 0.6, 0.3], [0.03, -0.02, 0.04])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    initial_np = np.eye(4, dtype=np.float32)
    initial_np[:3, 3] = [0.01, 0.0, -0.02]

    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = (
        wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device) if target == "mesh" else None
    )

    matrix_wp, transformed_wp, cost = od.registration.icp(
        source_wp, vertices_wp, faces_wp, initial=wp.mat44(*initial_np.ravel()), **options
    )
    matrix_np = matrix_wp.numpy()[0].astype(np.float64)
    expected_np = source_np @ matrix_np[:3, :3].T + matrix_np[:3, 3]
    assert np.allclose(transformed_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)
    if options["max_iterations"] == 0:
        assert np.array_equal(matrix_np, initial_np)
        assert cost == np.inf
    else:
        assert not np.allclose(matrix_np, initial_np, atol=1e-3)
        assert np.isfinite(cost)


@pytest.mark.parametrize("angle", [0.30])
def test_icp_mesh_matches_pyvista(device: str, angle: float) -> None:
    """
    Mesh-target ICP against VTK's: both recover the alignment (MeshLab's is not a usable oracle).

    The default method against VTK's landmark ICP, two algorithms reaching one alignment; VTK's
    own algorithm is ``method="pyvista"``, compared buffer for buffer by
    ``test_icp_pyvista_matches_pyvista``, which carries the ``icp_mesh_pyvista`` pair.

    **pymeshlab is exempt here, measured (2026-10-07)**: ``compute_matrix_by_icp_between_meshes``
    on this exact input converges (RMS 1.2e-8) or stalls (0.047 at 0.15 rad, 0.108 at 0.30) from
    run to run of nothing that should matter. Byte-identical pymeshlab and NumPy installs in two
    virtualenvs that differ only in their path give the two answers deterministically, as does
    running the filter inside or outside pytest; seeding ``rand``, the thread caps, the filter's own
    parameters (more iterations, no sample reduction, a tighter target distance) do not settle it.
    An answer that depends on where the process's memory lands is not a reference. Re-measured
    2026-10-26 in 16 fresh processes from two working directories: it stalled every time, at RMS
    0.043-0.049 (0.15 rad) and 0.1035-0.1066 (0.30 rad), the value moving in the second or third
    digit from run to run of one script, so it is not even repeatable within one install. Its
    benchmark row stays as a cost comparison (``benchmarks/test_registration.py::test_icp_mesh``).
    Its traps, for whoever revisits it: the filter writes the source layer's *transform* and leaves
    ``vertex_matrix()`` untouched (read ``transformed_vertex_matrix()``), both layers need faces,
    and at 64 vertices it raises.

    **pyvista, Class C**: both solvers recover the same rigid motion, compared through the aligned
    positions. A derived scalar rather than an element-wise match on the *matrix*, because ICP's
    answer is a transform and two implementations that converge to the same alignment can differ
    in the last digits of the rotation while agreeing on where every point lands. So the assert is
    on the RMS to the reference, on both sides, plus that the two aligned clouds agree with each
    other. ``align(return_matrix=True)`` returns ``(aligned_mesh, 4x4 matrix)`` -- and unlike
    MeshLab it *does* move the points, so the aligned mesh's ``points`` is the answer rather than a
    layer transform. Measured recovering a 0.30 rad rotation of the notched cube, worst over both
    devices: RMS to the reference **4.4e-06** (ordito) and **4.2e-05** (VTK, which caps its own
    iterations), and **4.2e-05** between the two aligned clouds; the bounds are ``1.5e-5``,
    ``1.5e-4`` and ``1.5e-4``, against a starting RMS of 0.17. **Mutation probe:** the aligned
    cube rotated by one further degree about its centroid sits at RMS 9.0e-03 from itself, 60x the
    cross bound.

    **The fixture is chosen so the problem is well posed.** ICP has no unique answer on a
    rotationally symmetric shape: on an ``icosphere`` any rotation maps the surface onto itself, and
    measured there ordito reduces the RMS only 0.141 -> 0.124 while MeshLab's own result is equally
    arbitrary -- neither is wrong and the comparison is meaningless. A **notched** cube breaks every
    symmetry. The cube is subdivided twice to 256 vertices. The starting
    RMS is asserted large, so no comparison below is two failures agreeing.
    """
    mesh_tm = tm.boolean.difference(
        [tm.creation.box(extents=[1.0, 1.0, 1.0]), tm.creation.box(extents=[0.4, 0.4, 2.0])]
    ).subdivide()
    mesh_tm = mesh_tm.subdivide()
    vertices_np = mesh_tm.vertices.astype(np.float64)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int32)
    rotation_np, translation_np = _rigid_transform(angle, [0.2, 0.7, 0.1], [0.05, -0.03, 0.04])
    source_np = vertices_np @ rotation_np.T.astype(np.float64) + translation_np

    source_pv = pv.PolyData.from_regular_faces(np.ascontiguousarray(source_np), faces_np)
    target_pv = pv.PolyData.from_regular_faces(np.ascontiguousarray(vertices_np), faces_np)
    aligned_pv, matrix_pv = cast(
        "tuple[pv.PolyData, NDArray[np.float64]]", source_pv.align(target_pv, return_matrix=True)
    )
    moved_pv = np.asarray(aligned_pv.points, dtype=np.float64)
    assert np.isclose(np.linalg.det(np.asarray(matrix_pv)[:3, :3]), 1.0, atol=1e-4)

    _matrix_wp, transformed_wp, _cost_wp = od.registration.icp(
        points_to_warp(source_np, device),
        points_to_warp(vertices_np, device),
        wp.array(faces_np.reshape(-1), dtype=wp.int32, device=device),
        max_iterations=100,
        threshold=-np.inf,
        reflection=False,
        scale=False,
    )
    moved_wp = transformed_wp.numpy().astype(np.float64)

    assert _rms(source_np, vertices_np) > 0.1
    assert _rms(moved_wp, vertices_np) < 1.5e-5
    assert _rms(moved_pv, vertices_np) < 1.5e-4
    assert _rms(moved_wp, moved_pv) < 1.5e-4


@pytest.mark.parametrize("max_iterations", [3, 500])
@pytest.mark.parametrize("target", ["mesh", "cloud"])
@pytest.mark.parametrize(
    "mesh_name", ["sphere_irregular", "saddle_graded", "torus_irregular_holes"]
)
@pytest.mark.parity("icp_mesh_pyvista", "pyvista")
def test_icp_pyvista_matches_pyvista(
    request: pytest.FixtureRequest,
    mesh_name: str,
    target: Literal["mesh", "cloud"],
    max_iterations: int,
) -> None:
    """
    ``icp(method="pyvista")`` against ``pyvista``'s ``align``, VTK's landmark ICP.

    **Class A**: the matrix and the moved source, element for element, on a mesh target and on
    the target's vertices as a point cloud (VTK's locator then answers the nearest vertex), both
    stopped by the iteration cap (3) and converged by the mean-distance stop at ``align``'s
    defaults (500 iterations, ``1e-5``). VTK is handed the same ``float32`` coordinates. Measured
    on the CPU, worst over the twelve cases: matrix 2.6e-7, points 6.3e-7. **Mutation probe:**
    matching on the face ``float32`` ``mesh_query_point_no_sign`` returns, without the exact
    ``float64`` search about it, sends one landmark of ``saddle_graded`` to another face at
    iteration 110, and the converged answer misses by 1.4e-4 (VTK stops at 117, that variant at
    153). The source has more than 100 points, so the landmarks are a strided subset and the
    centroid pre-translation moves the source; the rotation is asserted away from the identity,
    so no comparison here is two identities agreeing.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    faces_np = np.ascontiguousarray(mesh_tm.faces, dtype=np.int32)
    rotation_np, translation_np = _rigid_transform(0.2, [0.2, 0.7, 0.1], [0.05, -0.03, 0.04])
    center_np = vertices_np.mean(axis=0)
    source_np = ((vertices_np - center_np) @ rotation_np.T + center_np + translation_np).astype(
        np.float32
    )
    assert source_np.shape[0] > 100

    source_pv = pv.PolyData.from_regular_faces(source_np.astype(np.float64), faces_np)
    target_np = vertices_np.astype(np.float64)
    target_pv = (
        pv.PolyData.from_regular_faces(target_np, faces_np)
        if target == "mesh"
        else pv.PolyData(target_np)
    )
    aligned_pv, matrix_pv = cast(
        "tuple[pv.PolyData, NDArray[np.float64]]",
        source_pv.align(target_pv, max_iterations=max_iterations, return_matrix=True),
    )

    matrix_wp, transformed_wp, cost = od.registration.icp(
        points_to_warp(source_np, mesh_wp.device),
        points_to_warp(vertices_np, mesh_wp.device),
        wp.array(faces_np.reshape(-1), dtype=wp.int32, device=mesh_wp.device)
        if target == "mesh"
        else None,
        max_iterations=max_iterations,
        method="pyvista",
    )

    assert np.abs(np.asarray(matrix_pv)[:3, :3] - np.eye(3)).max() > 0.05
    assert np.allclose(matrix_wp.numpy()[0], matrix_pv, rtol=1e-5, atol=1e-5)
    assert np.allclose(transformed_wp.numpy(), aligned_pv.points, rtol=1e-5, atol=1e-5)
    assert np.isfinite(cost)


def test_icp_pyvista_rejects_options_vtk_lacks(device: str) -> None:
    """
    ``method="pyvista"`` is VTK's rigid fit: options it has no counterpart for raise.

    Not a parity assert: argument validation.
    """
    points_wp = points_to_warp(np.eye(3, dtype=np.float32), device)
    with pytest.raises(ValueError, match="method must be"):
        od.registration.icp(points_wp, points_wp, method="vtk")  # pyright: ignore[reportArgumentType]
    icp_pyvista = partial(od.registration.icp, points_wp, points_wp, method="pyvista")
    for call in (
        partial(icp_pyvista, max_distance=1.0),
        partial(icp_pyvista, reflection=True),
        partial(icp_pyvista, scale=True),
        partial(icp_pyvista, translation=False),
    ):
        with pytest.raises(ValueError, match="method='pyvista'"):
            call()


@pytest.mark.parity(
    "icp_point_to_plane_mesh",
    "meshlib",
    benchmarked=False,
    reason="MeshLib reaches a mesh target the same way, but its ICP is one call that also "
    "builds the AABB tree it queries, and that tree is cached on the Mesh -- so a row would "
    "time either the build or a warmed query depending on call order. "
    "Its cloud form already carries the timed row.",
)
@pytest.mark.parametrize("mesh_name", ["saddle_graded", "unit_box"])
def test_icp_point_to_plane_mesh_matches_meshlib(
    request: pytest.FixtureRequest, mesh_name: str
) -> None:
    """
    Class A: the same rigid transform, against ``ICP`` given a ``MeshOrPoints`` holding a mesh.

    This is the surface form -- ordito projects each source point onto the closest *triangle* and
    uses that face's plane, where the ``icp_point_to_plane_cloud`` comparisons hand both sides a
    cloud with per-vertex normals. MeshLib is the only registered reference that takes a mesh target
    at all: ``mm.MeshOrPoints`` accepts a ``Mesh`` and its ICP then queries that mesh's AABB tree.
    Measured worst over both fixtures and devices: the transforms agree to **1.6e-06** and the
    moved clouds to **2.7e-06** per point (bound ``1e-5``), both sides converging to an RMS of at
    most **1.3e-06** from a start above 5e-02. The RMS bound is the comparison's own ``1e-5``: the
    cost reaches its floor (~4e-12) along a sliding direction of the saddle it barely constrains,
    so the reduction order moves the RMS left at 50 iterations -- ``--cpu-blocks`` leaves
    **5.7e-06** on ``saddle_graded`` (0.8e-06 at 200), the plain CPU 2.9e-07, at the same cost.

    !!! warning "The fixture must not be rotationally symmetric, and the default one is"
        Point-to-*surface* alignment has no signal for a rotation that maps the surface to
        itself: on a sphere every rotation about the centre keeps all source points exactly on
        the surface, so the objective is flat and the iteration wanders. Measured on
        ``icosphere(3)`` misaligned by
        0.08 rad, ordito's mesh form ends at RMS 1.33e-01 against a 7.06e-02 *start* -- worse
        than not aligning -- while its cloud form on identical data reaches 8.2e-06, because
        discrete vertex correspondences do constrain the rotation. That is a property of the
        objective, not a defect, but it means ``icosphere`` cannot be used here; every
        non-symmetric fixture probed
        (``unit_box``, ``half_torus``, a torus, a capsule) converges to 1e-06 or better.
    """
    mesh_tm, mesh_wp = request.getfixturevalue(mesh_name)
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = np.ascontiguousarray(vertices_np @ rotation_np.T + translation_np)

    matrix_wp, transformed_wp, _cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, mesh_wp.device),
        points_to_warp(vertices_np, mesh_wp.device),
        wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device),
        max_iterations=50,
        threshold=-np.inf,
    )
    matrix_np = matrix_wp.numpy()[0]

    # The mesh has to outlive the ICP: MeshOrPoints does not keep it alive on its own.
    mesh_ml = trimesh_to_meshlib(mesh_tm)
    icp_ml = mm.ICP(
        mm.MeshOrPoints(points_to_meshlib(source_np)),
        mm.MeshOrPoints(mesh_ml),
        mm.AffineXf3f(),
        mm.AffineXf3f(),
        0.02,
    )
    properties_ml = mm.ICPProperties()
    properties_ml.iterLimit = 50
    icp_ml.setParams(properties_ml)
    assert icp_ml.getParams().method == mm.ICPMethod.PointToPlane  # its default, unchanged
    transform_ml = icp_ml.calculateTransformation()
    rotation_ml, translation_ml = _affine_ml_to_numpy(transform_ml)
    moved_ml = source_np @ rotation_ml.T + translation_ml

    assert _rms(source_np, vertices_np) > 1e-2  # non-vacuity: the clouds start apart
    assert np.allclose(matrix_np[:3, :3], rotation_ml, rtol=0.0, atol=1e-5)
    assert np.allclose(matrix_np[:3, 3], translation_ml, rtol=0.0, atol=1e-5)
    assert np.allclose(transformed_wp.numpy(), moved_ml, rtol=0.0, atol=1e-5)
    # Both converged, rather than agreeing on a transform that fits nothing.
    assert _rms(transformed_wp.numpy(), vertices_np) < 1e-5
    assert _rms(moved_ml, vertices_np) < 1e-5


@pytest.mark.parity("icp_point_to_plane_mesh_plain", "igl")
def test_icp_point_to_plane_mesh_matches_igl(
    device: str, sphere_irregular: tuple[tm.Trimesh, wp.Mesh]
) -> None:
    """
    Class C: the recovered transform against ``igl.iterative_closest_point``'s.

    Both minimize the point-to-plane distance to the target's closest faces, but igl correspondences
    random points drawn on the source mesh each iteration where ordito takes the source vertices,
    so only the converged pose is shared: igl's ``(R, t)`` of ``X R + t`` is the matrix
    ``[R^T | t]``. The source is ``sphere_irregular`` under a planted 0.08 rad motion (vertices
    0.34 off at the start). Measured agreement 5.9e-7 on both devices, against the ``1e-5`` bound
    (17x). Bug class excluded: a transposed rotation or a mis-composed step, which lands elsewhere;
    mutation probe: ordito's rotation block transposed is 0.155 off igl's matrix, 15 500x the bound.
    """
    mesh_tm, mesh_wp = sphere_irregular
    vertices_np = np.asarray(mesh_tm.vertices, dtype=np.float64)
    faces_np = np.asarray(mesh_tm.faces, dtype=np.int64)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = vertices_np @ rotation_np.T.astype(np.float64) + translation_np
    assert np.abs(source_np - vertices_np).max() > 0.1  # non-vacuity: a real misalignment

    rotation_igl, translation_igl = igl.iterative_closest_point(
        source_np, faces_np, vertices_np, faces_np, 2000, 30
    )
    matrix_igl = np.eye(4)
    matrix_igl[:3, :3] = np.asarray(rotation_igl).T
    matrix_igl[:3, 3] = np.asarray(translation_igl).reshape(3)

    matrix_wp, _transformed_wp, _cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device),
        mesh_wp.points,
        mesh_wp.indices,
        max_iterations=30,
        threshold=-np.inf,
    )
    assert np.allclose(matrix_wp.numpy()[0], matrix_igl, rtol=0.0, atol=1e-5)


@pytest.mark.parametrize("max_iterations", [0, 1, 3, 30])
def test_icp_point_to_plane_cost_is_the_returned_poses_objective(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], max_iterations: int
) -> None:
    """
    Class A, against trimesh's closest point: ``cost`` scores the transform actually returned.

    The oracle re-derives the point-to-plane objective from scratch at ``transformed``: trimesh's
    closest point on the target and that triangle's normal, ``sum (n . (p - q))^2``. An earlier
    ``cost`` was measured at the pose the last step was solved *from*, so it lagged ``matrix`` by
    one step -- at one iteration it reported the starting pose's error, some 100x the returned
    pose's -- and was ``inf`` at ``max_iterations=0``. The 1- and 3-iteration arms are the ones
    that tell the two apart, the converged arm the one where they nearly coincide. Mutation probe:
    restoring the lagging cost fails the 0-, 1- and 3-iteration arms, by ``inf``, 177x and 1e6x.

    ``rtol=1e-2`` rather than ``1e-5``: a closest point on a shared edge ties two triangles, whose
    normals give different residuals, and the two sides break the tie independently; at the far
    starting pose that is 0.12 % of the sum.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.1, [0.2, 0.6, 0.3], [0.03, -0.02, 0.04])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device)

    _, transformed_wp, cost_od = od.registration.icp_point_to_plane(
        source_wp, vertices_wp, faces_wp, max_iterations=max_iterations, threshold=-np.inf
    )

    target_tm = tm.Trimesh(vertices_np, faces_np.reshape(-1, 3), process=False)
    points_np = transformed_wp.numpy().astype(np.float64)
    closest_np, _distance, triangle_np = tm.proximity.closest_point(target_tm, points_np)
    residual_np = np.einsum("ij,ij->i", target_tm.face_normals[triangle_np], points_np - closest_np)
    cost_tm = float(np.sum(residual_np**2))
    assert cost_tm > 0.0  # non-vacuity: a zero objective would match any zero cost
    assert np.isclose(cost_od, cost_tm, rtol=1e-2, atol=1e-9), (cost_od, cost_tm)


def test_icp_point_to_plane_robust_outliers(saddle_graded: tuple[tm.Trimesh, wp.Mesh]) -> None:
    rng = np.random.default_rng(11)
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.5, 0.3], [0.02, -0.01, 0.03])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)

    outlier_idx = rng.choice(len(source_np), size=len(source_np) // 10, replace=False)
    source_np[outlier_idx] += rng.standard_normal((len(outlier_idx), 3)).astype(np.float32) * 2.0
    inlier_idx = np.setdiff1d(np.arange(len(source_np)), outlier_idx)

    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device)

    _, transformed_none, _ = od.registration.icp_point_to_plane(
        source_wp, vertices_wp, faces_wp, max_iterations=60, robust_kernel="none"
    )
    _, transformed_tukey, _ = od.registration.icp_point_to_plane(
        source_wp, vertices_wp, faces_wp, max_iterations=60, robust_kernel="tukey"
    )

    rms_none = _rms(transformed_none.numpy()[inlier_idx], vertices_np[inlier_idx])
    rms_tukey = _rms(transformed_tukey.numpy()[inlier_idx], vertices_np[inlier_idx])
    # The Tukey biweight rejects outliers and recovers a much better inlier fit.
    assert rms_tukey < rms_none


def test_icp_point_to_plane_median_gate_rejects_outliers(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Not a library comparison: no reference rejects by the median correspondence distance.

    MeshLib's ``farDistFactor`` scales the root mean square instead, which the outliers below
    inflate. ``test_icp_point_to_plane_robust_outliers``' setup: a tenth of the source points
    thrown off by a normal of standard deviation 2. The gate at two and three medians recovers
    the inliers' pose to under 1e-6 RMS (measured 1.7e-07 to 7.6e-07 over both devices) where the
    ungated fit ends 1.2 off and Tukey's 0.015, so the bound below fails without the gate.

    One round of it is one round of the fixed gate at the factor times the median of the first
    correspondences' distances (``closest_point_on_mesh``'s, ``reduce.median``'s): equal matrices
    (measured identical), while a fixed gate at 1.6 medians moves the matrix by 4.5e-03, so the
    median is the one the gate reads.
    """
    rng = np.random.default_rng(11)
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.5, 0.3], [0.02, -0.01, 0.03])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    outlier_idx = rng.choice(len(source_np), size=len(source_np) // 10, replace=False)
    source_np[outlier_idx] += rng.standard_normal((len(outlier_idx), 3)).astype(np.float32) * 2.0
    inlier_idx = np.setdiff1d(np.arange(len(source_np)), outlier_idx)

    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device)

    _, transformed_none, _ = od.registration.icp_point_to_plane(
        source_wp, vertices_wp, faces_wp, max_iterations=60
    )
    assert _rms(transformed_none.numpy()[inlier_idx], vertices_np[inlier_idx]) > 0.1
    for factor in (2.0, 3.0):
        _, transformed_wp, cost = od.registration.icp_point_to_plane(
            source_wp, vertices_wp, faces_wp, max_iterations=60, max_distance_factor=factor
        )
        assert _rms(transformed_wp.numpy()[inlier_idx], vertices_np[inlier_idx]) < 1e-5
        assert math.isfinite(cost)

    _, distances_wp, _ = od.proximity.closest_point_on_mesh(vertices_wp, faces_wp, source_wp)
    median = od.reduce.median(distances_wp)
    one_round = partial(
        od.registration.icp_point_to_plane,
        source_wp,
        vertices_wp,
        faces_wp,
        max_iterations=1,
        threshold=-np.inf,
    )
    gated_wp, _, _ = one_round(max_distance_factor=2.0)
    fixed_wp, _, _ = one_round(max_distance=2.0 * median)
    narrower_wp, _, _ = one_round(max_distance=1.6 * median)
    assert np.allclose(gated_wp.numpy(), fixed_wp.numpy(), rtol=1e-6, atol=1e-6)
    assert np.abs(gated_wp.numpy() - narrower_wp.numpy()).max() > 1e-3


@pytest.mark.parametrize("target", ["cloud", "mesh"])
@pytest.mark.parametrize("scale", [0.01, 0.02])
def test_icp_point_to_plane_tukey_converges_from_outside_its_kernel(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], scale: float, target: str
) -> None:
    """
    Class A against Open3D's ``TukeyLoss(k=c)``: Tukey ICP from a start mostly outside ``c``.

    The source is the target under a known rigid motion, so a converged fit maps every source point
    onto its own target vertex, and Open3D's ``TukeyLoss(k=c)`` at its default convergence criteria
    lands there too: the two transformed sources agree to **7.3e-07** per coordinate, worst over the
    four cases and both devices, bounded at ``3e-6``. ``c`` is below most of the starting residuals
    (asserted), which is the regime an explicit ``robust_scale`` normally puts the fit in: a
    biweight gives those correspondences zero weight, so ``sum w r^2`` *rises* for several
    iterations while the pose improves. Stopping on that sum -- what ``icp_point_to_plane`` did --
    ended the fit after two iterations, at RMS ``6.9e-2`` / ``5.1e-3`` (cloud / mesh, ``c = 0.02``,
    measured on ``half_torus``), far above the bound here; the Tukey loss it stops on now falls
    monotonically. On ``saddle_graded`` the starting residuals exceed ``c`` at 92.6 % / 80.3 % of
    the points (``c = 0.01`` / ``0.02``; at 0.05 only 19 %, outside the regime) and the fit reaches
    ``1.5e-7`` to ``4.5e-7`` (Open3D at most 3.7e-08), so both are bounded at ``1.5e-6``. The
    mutation probe is restoring ``weight * r^2`` for Tukey in ``robust_loss``: all four cases failed
    on ``half_torus``.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    normals_np = np.asarray(mesh_tm.vertex_normals, dtype=np.float32)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.5, 0.3], [0.02, -0.01, 0.03])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    initial_residual = np.abs(((source_np - vertices_np) * normals_np).sum(axis=1))
    assert (initial_residual >= scale).mean() > 0.5

    device_wp = mesh_wp.device
    _, transformed_wp, cost_wp = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device_wp),
        points_to_warp(vertices_np, device_wp),
        wp.array(faces_np, dtype=wp.int32, device=device_wp) if target == "mesh" else None,
        target_normals=points_to_warp(normals_np, device_wp) if target == "cloud" else None,
        robust_kernel="tukey",
        robust_scale=scale,
    )

    result_o3d = o3d.pipelines.registration.registration_icp(
        points_to_open3d(source_np),
        points_to_open3d(vertices_np, normals_np),
        1e9,
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPlane(
            o3d.pipelines.registration.TukeyLoss(k=scale)
        ),
    )
    matrix_o3d = np.asarray(result_o3d.transformation)
    moved_o3d = source_np @ matrix_o3d[:3, :3].T + matrix_o3d[:3, 3]

    assert np.allclose(transformed_wp.numpy(), moved_o3d, rtol=0.0, atol=3e-6)
    assert _rms(moved_o3d, vertices_np) < 1.5e-6
    assert _rms(transformed_wp.numpy(), vertices_np) < 1.5e-6
    # Converged means every correspondence is back inside the kernel, contributing ~r^2.
    assert cost_wp < 1e-8


def _host_prefix_median(values: np.ndarray) -> float:
    """``reduce.median``'s answer for sorted ``float32`` values: the ``float64`` middle mean."""
    count = values.size
    if count % 2 == 1:
        return float(values[count // 2])
    return (float(values[count // 2 - 1]) + float(values[count // 2])) / 2.0


@pytest.mark.parametrize(
    ("seed", "n_valid", "n_tied", "skewed"),
    [
        (31, 201, 0, False),
        (31, 200, 0, False),
        (31, 1, 0, False),
        (31, 2, 0, False),
        (32, 3, 0, False),
        (33, 200, 0, True),
        (34, 201, 60, False),
        (41, 201, 151, False),
    ],
    ids=["odd", "even", "single", "pair", "triple", "skewed", "ties", "zero_mad"],
)
def test_robust_scale_matches_the_host_mad(
    device: str, seed: int, n_valid: int, n_tied: int, skewed: bool
) -> None:
    """
    Not a library comparison: the device MAD scale against the host arithmetic it replaced.

    The robust scale is ``1.345 * 1.4826 * MAD`` of the in-range point-to-plane residuals, both
    medians formed as ``reduce.median`` forms them -- the middle ``float32`` value, or the
    ``float64`` mean of the two -- with the centre narrowed to ``float32`` for the deviations. The
    residuals here are exact (points straight above their match along a unit ``z`` normal), and a
    third of the correspondences are out of range by distance or by a missing match, so the
    in-range prefix of the sorted keys is what is measured. Both parities and a single inlier are
    covered, and the answer must be the same double. Mutation probe: taking the upper middle
    value alone for an even count fails the even arm, and counting the prefix one short fails
    both many-inlier arms (a lone inlier's scale is zero either way).

    The deviations' median is selected from the sorted residuals, the two sides of the centre
    merged, rather than sorted again; the ``skewed`` arm (a heavy right tail, so one side is much
    the longer), the ``ties`` arm (a quarter of the inliers equal) and the two- and three-inlier
    arms hold that selection to the sort's answer; the ties land on the centre, so the deviations
    open with a run of zeros at the split. Mutation probe: a selection that ignores the lower
    side's last taken value fails the ``triple`` and ``skewed`` arms, which the others pass.

    The ``zero_mad`` arm ties over half the in-range residuals to one value, so both medians land
    on it and the MAD is zero; the scale then falls back to ``1.345`` times the population standard
    deviation of the in-range residuals, checked against NumPy's in ``float64``. Counting the
    out-of-range correspondences there moves the answer by orders of magnitude more than the
    tolerance.
    """
    rng = np.random.default_rng(seed)
    n = n_valid + 100
    closest_np = np.zeros((n, 3), dtype=np.float32)
    closest_np[:, :2] = rng.standard_normal((n, 2))
    residual_np = rng.standard_normal(n).astype(np.float32)
    if skewed:
        residual_np = (np.abs(residual_np) ** 3).astype(np.float32)
    order = rng.permutation(n)
    residual_np[order[:n_tied]] = 0.25
    current_np = closest_np.copy()
    current_np[:, 2] = residual_np
    normals_np = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    valid = np.zeros(n, dtype=bool)
    valid[order[:n_valid]] = True
    distance_np = np.where(valid, 0.5, 2.0).astype(np.float32)
    index_np = np.arange(n, dtype=np.int32)
    index_np[order[n_valid : n_valid + 50]] = -1
    distance_np[order[n_valid : n_valid + 50]] = 0.5

    scale = od.registration._robust_scale_from_residuals(  # pyright: ignore[reportPrivateUsage]
        points_to_warp(current_np, device),
        points_to_warp(closest_np, device),
        points_to_warp(normals_np, device),
        wp.array(distance_np, dtype=wp.float32, device=device),
        wp.array(index_np, dtype=wp.int32, device=device),
        1.0,
        1,
    )
    if 2 * n_tied > n_valid:
        kept = residual_np[valid].astype(np.float64)
        assert np.median(np.abs(kept - np.median(kept))) == 0.0
        expected = 1.345 * float(np.std(kept))
        assert expected > 0.0
        assert np.isclose(scale, expected, rtol=1e-6, atol=0.0)
        return
    kept = np.sort(residual_np[valid])
    center = np.float32(_host_prefix_median(kept))
    deviation = np.sort(np.abs(kept - center))
    sigma = 1.4826 * _host_prefix_median(deviation)
    assert sigma > 0.0 or n_valid == 1
    expected = 1.345 * sigma if sigma > 0.0 else 0.0
    assert scale == expected


def test_robust_scale_ignores_the_length_of_the_target_normals(device: str) -> None:
    """
    Not a library comparison: the MAD scale reads the target normals as unit, as the fit does.

    ``target_normals`` need not be unit length, and the point-to-plane fit normalizes each one
    where it reads it. The robust scale must measure the same residuals, so scaling every normal
    by an arbitrary positive factor may not move it. The normals here are ``k * z`` with ``k`` in
    ``[0.2, 5]``, which normalize back to exactly ``z``, so the scale must be the same double.
    Reading the table raw -- what ``robust_residual_keys`` did -- scales each residual by its own
    ``k`` and fails.
    """
    rng = np.random.default_rng(37)
    n = 301
    closest_np = np.zeros((n, 3), dtype=np.float32)
    closest_np[:, :2] = rng.standard_normal((n, 2))
    current_np = closest_np.copy()
    current_np[:, 2] = rng.standard_normal(n).astype(np.float32)
    unit_np = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (n, 1))
    lengths_np = rng.uniform(0.2, 5.0, size=(n, 1)).astype(np.float32)
    distance_wp = wp.full(n, 0.5, dtype=wp.float32, device=device)
    index_wp = od.array.arange(n, device=device)

    def scale(normals_np: np.ndarray) -> float:
        return od.registration._robust_scale_from_residuals(  # pyright: ignore[reportPrivateUsage]
            points_to_warp(current_np, device),
            points_to_warp(closest_np, device),
            points_to_warp(normals_np, device),
            distance_wp,
            index_wp,
            1.0,
            1,
        )

    unit = scale(unit_np)
    assert unit > 0.0
    assert scale(unit_np * lengths_np) == unit


@pytest.mark.parametrize("robust_kernel", ["huber", "tukey"])
def test_icp_point_to_plane_accepts_non_unit_target_normals(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh], robust_kernel: _RobustKernel
) -> None:
    """
    Ordito against ordito: a fit with non-unit target normals against one with unit normals.

    The target is a point cloud and the robust scale is the default MAD one. Scaling each target
    normal by a factor in ``[0.2, 5]`` changes neither the fit nor the scale once both normalize the
    table where they read it, so the pose and the cost must agree to float rounding (the normalized
    normals differ from the unit ones in their last bits). A tenth of the source is displaced so the
    robust kernel has outliers to weigh. With the raw table in the scale, the scale follows the
    normals' lengths and the two fits weigh different correspondences.

    The premise is a fit the target pins down: on ``sphere_irregular`` the two poses agree to
    9e-8 / 1.5e-7 (CPU / CUDA) after 30 iterations. Not on ``saddle_graded``, whose nearly flat
    graded patch lets the pose slide: last-bit normal differences move one iteration by up to
    1.7e-5, and the CPU Huber trajectory carries that to 1e-2 by iteration 30, ending at a *lower*
    cost (0.80434 against 0.80445) -- the problem's conditioning, not the normalization.
    """
    rng = np.random.default_rng(41)
    mesh_tm, mesh_wp = sphere_irregular
    device_wp = mesh_wp.device
    vertices_np, _ = _mesh_vertices_faces(mesh_tm)
    normals_np = np.asarray(mesh_tm.vertex_normals, dtype=np.float32)
    rotation_np, translation_np = _rigid_transform(0.06, [0.1, 0.5, 0.3], [0.02, -0.01, 0.03])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    outliers = rng.choice(len(source_np), size=len(source_np) // 10, replace=False)
    source_np[outliers] += 0.5 * rng.standard_normal((len(outliers), 3)).astype(np.float32)
    lengths_np = rng.uniform(0.2, 5.0, size=(len(normals_np), 1)).astype(np.float32)

    def fit(target_normals_np: np.ndarray) -> tuple[np.ndarray, float]:
        matrix_wp, _, cost = od.registration.icp_point_to_plane(
            points_to_warp(source_np, device_wp),
            points_to_warp(vertices_np, device_wp),
            None,
            target_normals=points_to_warp(target_normals_np, device_wp),
            max_iterations=30,
            robust_kernel=robust_kernel,
        )
        return np.asarray(matrix_wp.numpy()[0]), cost

    matrix_unit, cost_unit = fit(normals_np)
    matrix_scaled, cost_scaled = fit(normals_np * lengths_np)
    assert np.allclose(matrix_scaled, matrix_unit, rtol=1e-5, atol=1e-5)
    assert np.isclose(cost_scaled, cost_unit, rtol=1e-4, atol=1e-8)


@pytest.mark.parametrize("prebuilt", [False, True], ids=["own_tree", "callers_bvh"])
@pytest.mark.parametrize("ordered", [False, True], ids=["index_order", "ordered"])
def test_correspondence_pass_matches_query_nearest(
    device: str, ordered: bool, prebuilt: bool
) -> None:
    """
    Ordito against ordito: the ICP loops' cloud correspondence search against ``query_nearest``.

    Both ICP loops search a point-cloud target inside their own correspondence pass
    (``kernel_registration.icp_match``), over the tree ``query_nearest``'s ``k = 1`` BVH-backend
    search builds or a caller's, so the two must agree exactly; ``query_nearest`` carries
    the oracle in ``tests/test_neighbors.py``. The distances must also equal a radius-deepening
    walk over a caller's ``wp.Bvh`` to the bit. The queries sit both on and well off the cloud so
    that walk takes more than its first radius on some rows, and the point-to-plane pass moves
    them by a step first, which is checked against moving them and searching from there. Under a
    scrambled ``order`` a thread answers another query, and every row must be the same.
    """
    rng = np.random.default_rng(21)
    target_np = rng.standard_normal((400, 3)).astype(np.float32)
    queries_np = np.concatenate(
        [target_np[:150] + 0.01 * rng.standard_normal((150, 3)), 3.0 * rng.standard_normal((50, 3))]
    ).astype(np.float32)
    target_wp = points_to_warp(target_np, device)
    queries_wp = points_to_warp(queries_np, device)
    bvh = od.neighbors.bvh_from_points(target_wp, leaf_size=1) if prebuilt else None
    target = _common.searched_cloud(target_wp, bvh)
    # A thread takes the query ``order`` names; an empty order is index order.
    order_wp = wp.array(rng.permutation(200).astype(np.int32), dtype=wp.int32, device=device)
    if not ordered:
        order_wp = warp_empty(0, wp.int32, device)
    lanes = 4 if ordered else 1  # threads a query, the first of which answers it

    def search(
        step_np: np.ndarray,
    ) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32]]:
        step_wp = wp.array([wp.mat44(*step_np.ravel())], dtype=wp.mat44, device=device)
        outputs = (
            warp_empty(200, wp.vec3, device),
            warp_empty(200, wp.vec3, device),
            warp_empty(200, wp.float32, device),
            warp_empty(200, wp.int32, device),
        )
        wp.launch(
            kernel_registration.point_to_plane_correspondence_pass,
            dim=200 * lanes,
            inputs=[
                target.id,
                target.tree,
                target_wp,
                queries_wp,
                step_wp,
                True,
                0.0,
                order_wp,
                lanes,
            ],
            outputs=list(outputs),
            device=device,
        )
        return outputs

    moved_wp, closest_wp, distance_wp, index_wp = search(np.eye(4, dtype=np.float32))
    nearest_wp, nearest_distance_wp = od.neighbors.query_nearest(
        target_wp, queries_wp, 1, backend="bvh"
    )
    _walk_index_wp, walk_distance_wp = od.neighbors.query_nearest(
        target_wp, queries_wp, 1, accelerator=od.neighbors.bvh_from_points(target_wp)
    )
    assert np.array_equal(moved_wp.numpy(), queries_np)
    assert np.array_equal(index_wp.numpy(), nearest_wp.numpy())
    assert np.array_equal(distance_wp.numpy(), nearest_distance_wp.numpy())
    assert np.array_equal(distance_wp.numpy(), walk_distance_wp.numpy())
    assert np.array_equal(closest_wp.numpy(), target_np[nearest_wp.numpy()])
    assert np.unique(nearest_wp.numpy()).size > 100

    step_np = np.eye(4, dtype=np.float32)
    step_np[:3, 3] = (0.3, -0.2, 0.1)
    moved_wp, closest_wp, distance_wp, index_wp = search(step_np)
    assert np.allclose(moved_wp.numpy(), queries_np + step_np[:3, 3], atol=1e-6)
    nearest_wp, nearest_distance_wp = od.neighbors.query_nearest(
        target_wp, moved_wp, 1, backend="bvh"
    )
    assert np.array_equal(index_wp.numpy(), nearest_wp.numpy())
    assert np.array_equal(distance_wp.numpy(), nearest_distance_wp.numpy())


@pytest.mark.parametrize("target", ["mesh", "cloud"])
@pytest.mark.parametrize("loop", ["point_to_point", "point_to_plane"])
def test_icp_search_order_does_not_change_the_answer(
    monkeypatch: pytest.MonkeyPatch,
    target: str,
    loop: str,
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: both ICP loops with their searches in Hilbert order and in index order.

    A large source takes its correspondence searches in ``_common.search_order``'s order; this cloud
    is under those gates, so they are patched to order it, and the transform, the moved points and
    the cost must equal the index-order call's to the bit (the deterministic setting is on). Each
    round's moments are summed by point, not by thread, which is what keeps them equal.
    """
    mesh_tm, _mesh_wp = sphere_irregular
    device = str(_mesh_wp.device)
    target_np = np.asarray(mesh_tm.vertices, dtype=np.float32)
    rng = np.random.default_rng(5)
    rotation_np, translation_np = _rigid_transform(0.08, [0.1, 0.9, 0.2], [0.02, -0.01, 0.015])
    source_np = target_np[rng.permutation(target_np.shape[0])] @ rotation_np.T + translation_np
    source_wp = points_to_warp(source_np.astype(np.float32), device)
    target_wp = points_to_warp(target_np, device)
    faces_wp = (
        wp.array(np.asarray(mesh_tm.faces, dtype=np.int32).ravel(), dtype=wp.int32, device=device)
        if target == "mesh"
        else None
    )
    normals_wp = points_to_warp(np.asarray(mesh_tm.vertex_normals, dtype=np.float32), device)

    def register() -> tuple[np.ndarray, np.ndarray, float]:
        if loop == "point_to_point":
            matrix_wp, moved_wp, cost = od.registration.icp(
                source_wp, target_wp, faces_wp, max_iterations=6, threshold=-np.inf
            )
        else:
            matrix_wp, moved_wp, cost = od.registration.icp_point_to_plane(
                source_wp,
                target_wp,
                faces_wp,
                target_normals=None if faces_wp is not None else normals_wp,
                max_iterations=6,
                threshold=-np.inf,
            )
        return matrix_wp.numpy(), moved_wp.numpy(), cost

    calls: list[int] = []

    def every_order(queries: wp.array[wp.vec3], **_: object) -> wp.array[wp.int32]:
        calls.append(queries.size)
        return od.points.space_filling_order(queries)

    matrix_index_np, moved_index_np, cost_index = register()
    monkeypatch.setattr(od.registration, "search_order", every_order)
    monkeypatch.setattr(kernel_registration, "ORDER_MIN_CLOUD_TARGET_CPU", 0)
    matrix_ordered_np, moved_ordered_np, cost_ordered = register()
    assert calls == [source_np.shape[0]]  # the order was taken, once for every round
    assert np.array_equal(matrix_ordered_np, matrix_index_np)
    assert np.array_equal(moved_ordered_np, moved_index_np)
    assert cost_ordered == cost_index
    assert not np.allclose(matrix_index_np[0], np.eye(4), atol=1e-3)  # the fit moved the source


@pytest.mark.parametrize(
    "options",
    [
        {"max_iterations": 0},
        {"max_iterations": 1},
        {"max_iterations": 2, "threshold": -np.inf},
        {"max_iterations": 30},
        {"max_iterations": 5, "max_distance": 1e-9},
        {"max_iterations": 1, "max_distance": 1e-9},
    ],
    ids=["no_iteration", "one", "pinned", "converged", "all_rejected", "all_rejected_one"],
)
def test_icp_point_to_plane_mesh_transformed_is_matrix_image(
    saddle_graded: tuple[tm.Trimesh, wp.Mesh], options: _IcpOptions
) -> None:
    """
    Not a library comparison: the returned points are the source under the returned matrix.

    Against a mesh the loop applies each step at the head of the next iteration and the last one
    after the loop exits, so a step lost or applied twice at an exit -- no iteration, a pinned
    count, a converged break, the zero-weight break -- shows up here as a transform the points do
    not sit under. The initial transform is non-trivial so iteration 0's re-application of it is
    covered too. Mutation probe: dropping the post-loop apply fails the one- and two-iteration
    arms, and starting iteration 0 from the seed with the (unwritten) step buffer fails four of
    five; a converged run's last step sits below this comparison's float32 floor, so that arm
    alone cannot see a lost step -- which is also why losing it there would be harmless. The
    one-iteration zero-weight arm is the closing pass after a weightless round: that round must
    leave an identity step for it to apply, and leaving the step buffer unwritten fails it.
    """
    mesh_tm, mesh_wp = saddle_graded
    vertices_np, faces_np = _mesh_vertices_faces(mesh_tm)
    rotation_np, translation_np = _rigid_transform(0.1, [0.2, 0.6, 0.3], [0.03, -0.02, 0.04])
    source_np = (vertices_np @ rotation_np.T + translation_np).astype(np.float32)
    initial_np = np.eye(4, dtype=np.float32)
    initial_np[:3, 3] = [0.01, 0.0, -0.02]

    source_wp = points_to_warp(source_np, mesh_wp.device)
    vertices_wp = points_to_warp(vertices_np, mesh_wp.device)
    faces_wp = wp.array(faces_np, dtype=wp.int32, device=mesh_wp.device)

    matrix_wp, transformed_wp, cost = od.registration.icp_point_to_plane(
        source_wp, vertices_wp, faces_wp, initial=wp.mat44(*initial_np.ravel()), **options
    )
    matrix_np = matrix_wp.numpy()[0].astype(np.float64)
    expected_np = source_np @ matrix_np[:3, :3].T + matrix_np[:3, 3]
    assert np.allclose(transformed_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)
    if options.get("max_iterations", 0) >= 1 and "max_distance" not in options:
        assert not np.allclose(matrix_np, initial_np, atol=1e-3)
    if "max_distance" in options:
        assert np.array_equal(matrix_np, initial_np)
        assert cost == np.inf


def test_icp_empty_source(device: str) -> None:
    target_wp = points_to_warp(np.random.default_rng(13).standard_normal((50, 3)), device)
    empty_wp = wp.zeros(0, dtype=wp.vec3, device=device)

    matrix_wp, transformed_wp, cost_od = od.registration.icp(empty_wp, target_wp, None)
    assert matrix_wp.shape == (1,)
    assert matrix_wp.dtype == wp.mat44
    assert np.allclose(matrix_wp.numpy()[0], np.eye(4), atol=1e-6)
    assert transformed_wp.shape == (0,)
    assert not np.isfinite(cost_od)


@pytest.mark.parametrize("empty", ["source", "target"])
def test_icp_point_to_plane_empty_input(device: str, empty: str) -> None:
    """
    Not a library comparison: an empty source or target has no correspondence to fit.

    Either returns the identity seed, the source as it was, and an infinite cost -- the answer a
    weightless fit reports -- rather than the NaN an empty mean would give.
    """
    rng = np.random.default_rng(14)
    cloud_np = rng.standard_normal((30, 3)).astype(np.float32)
    cloud_wp = points_to_warp(cloud_np, device)
    empty_wp = wp.zeros(0, dtype=wp.vec3, device=device)
    source_wp, target_wp = (empty_wp, cloud_wp) if empty == "source" else (cloud_wp, empty_wp)

    matrix_wp, transformed_wp, cost = od.registration.icp_point_to_plane(
        source_wp, target_wp, None, target_normals=target_wp
    )
    assert np.array_equal(matrix_wp.numpy()[0], np.eye(4, dtype=np.float32))
    assert np.array_equal(transformed_wp.numpy(), source_wp.numpy())
    assert cost == np.inf


@pytest.mark.parametrize("function", ["icp", "icp_point_to_plane"])
def test_icp_takes_its_seed_as_an_array(device: str, function: str) -> None:
    """
    Ordito against ordito: a ``(1,)`` array seed is the ``wp.mat44`` seed, and is not aliased.

    With no iteration the call returns its seed, so the array form must return the same matrix and
    image as the value form, in a matrix buffer of its own: writing the returned matrix must leave
    the caller's seed array as it was.
    """
    rng = np.random.default_rng(16)
    target_np = rng.standard_normal((40, 3)).astype(np.float32)
    source_np = (target_np + np.array([0.1, -0.2, 0.05], dtype=np.float32)).astype(np.float32)
    initial_np = np.eye(4, dtype=np.float32)
    initial_np[:3, 3] = [0.01, 0.0, -0.02]
    source_wp = points_to_warp(source_np, device)
    target_wp = points_to_warp(target_np, device)
    normals_np = target_np / np.linalg.norm(target_np, axis=1, keepdims=True)
    normals_wp = points_to_warp(normals_np, device)

    def run(initial: wp.array[wp.mat44] | wp.mat44) -> tuple[wp.array[wp.mat44], np.ndarray]:
        if function == "icp":
            matrix_wp, transformed_wp, _ = od.registration.icp(
                source_wp, target_wp, None, initial=initial, max_iterations=0
            )
        else:
            matrix_wp, transformed_wp, _ = od.registration.icp_point_to_plane(
                source_wp,
                target_wp,
                None,
                target_normals=normals_wp,
                initial=initial,
                max_iterations=0,
            )
        return matrix_wp, transformed_wp.numpy()

    seed_wp = wp.array([wp.mat44(*initial_np.ravel())], dtype=wp.mat44, device=device)
    matrix_array_wp, transformed_array_np = run(seed_wp)
    matrix_value_wp, transformed_value_np = run(wp.mat44(*initial_np.ravel()))
    assert np.array_equal(matrix_array_wp.numpy(), matrix_value_wp.numpy())
    assert np.array_equal(matrix_array_wp.numpy()[0], initial_np)
    assert np.array_equal(transformed_array_np, transformed_value_np)
    assert np.allclose(transformed_array_np, source_np + initial_np[:3, 3], rtol=0.0, atol=1e-6)
    matrix_array_wp.fill_(wp.mat44(*np.zeros(16, dtype=np.float32)))
    assert np.array_equal(seed_wp.numpy()[0], initial_np)


@pytest.mark.parametrize("max_iterations", [1, 5])
@pytest.mark.parametrize("gate", ["median_factor", "huber_scale"])
def test_icp_point_to_plane_gate_past_every_first_correspondence(
    device: str, gate: str, max_iterations: int
) -> None:
    """
    Not a library comparison: a first round whose gate rejects everything returns the seed.

    Every source point of a grid lifted by 1 off its own plane lies exactly 1 from the target, so
    the median gate at half the median distance rejects every correspondence, and so does a fixed
    ``max_distance=0.5``. The median arm takes the CPU's host-issued rounds (the gate moves with
    each round's median); the Huber arm estimates its scale from the in-range residuals before the
    first fit, and with none in range must take a zero scale rather than a median of nothing. Both
    must stop at the weightless first round with the identity and an infinite cost, rather than
    report the zero step a weightless solve gives as a converged ``cost=0.0`` fit.
    """
    grid_np = np.stack(np.meshgrid(np.arange(8.0), np.arange(8.0), indexing="ij"), axis=-1)
    target_np = np.concatenate([grid_np.reshape(-1, 2), np.zeros((64, 1))], axis=1).astype(
        np.float32
    )
    source_np = (target_np + np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)
    normals_np = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (64, 1))
    run = partial(
        od.registration.icp_point_to_plane,
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        target_normals=points_to_warp(normals_np, device),
        max_iterations=max_iterations,
    )
    if gate == "median_factor":
        matrix_wp, transformed_wp, cost = run(max_distance_factor=0.5)
    else:
        matrix_wp, transformed_wp, cost = run(max_distance=0.5, robust_kernel="huber")
    assert np.array_equal(matrix_wp.numpy()[0], np.eye(4, dtype=np.float32))
    assert np.array_equal(transformed_wp.numpy(), source_np)
    assert cost == np.inf


@pytest.mark.parametrize(
    ("method", "max_iterations"),
    [("point", 1), ("point", 2), ("point", 10), ("plane", 10), ("tukey", 10)],
    ids=["point-1", "point-2", "point-10", "plane-10", "tukey-10"],
)
def test_icp_weightless_first_fit_is_not_kept(
    device: str, method: str, max_iterations: int
) -> None:
    """
    Not a library comparison: a first fit with no weight is not kept, at every loop shape.

    In the ``point`` and ``plane`` arms every correspondence is beyond ``max_distance``, so the
    first fit divides by a zero weight sum and is a matrix of NaN. One iteration decides that in
    the device round alone, and more read the round counter after the recording and skip the
    replay; both must return the seed and ``inf`` -- point-to-point also the seed's image.
    Point-to-plane must likewise bail out on the first iteration rather than read a zeroed
    accumulator as a converged ``cost=0.0`` fit. Mutation probe: letting ``point_to_point_round``
    keep a weightless fit fails all three point arms on the matrix.

    The ``tukey`` arm is the distinct failure mode of a Tukey kernel driving every in-range
    correspondence's *weight* to zero: ``residual_valid`` (and so the ``valid`` guard) accepts
    every correspondence, since none is out of range, and ``robust_weight`` alone zeroes every
    contribution once ``robust_scale`` is tighter than every residual. The offset is real, so a
    converged fit would move every source point; the collapsed-weight bail must report the same
    "did not converge" signal: the identity and a non-finite cost.
    """
    if method == "tukey":
        rng = np.random.default_rng(23)
        target_np = rng.standard_normal((100, 3)).astype(np.float32) * 2.0
        offset_np = np.array([1.0, 0.5, -0.3], dtype=np.float32)
    else:
        rng = np.random.default_rng(15 if method == "point" else 17)
        target_np = rng.standard_normal((100, 3)).astype(np.float32)
        offset_np = np.array([5.0, 5.0, 5.0], dtype=np.float32)
    source_np = (target_np + offset_np).astype(np.float32)
    source_wp = points_to_warp(source_np, device)
    target_wp = points_to_warp(target_np, device)
    normals_wp = points_to_warp(
        target_np / np.linalg.norm(target_np, axis=1, keepdims=True), device
    )

    if method == "point":
        matrix_wp, transformed_wp, cost = od.registration.icp(
            source_wp, target_wp, None, max_iterations=max_iterations, max_distance=1e-6
        )
        assert np.array_equal(transformed_wp.numpy(), source_np)
    elif method == "plane":
        matrix_wp, _, cost = od.registration.icp_point_to_plane(
            source_wp,
            target_wp,
            None,
            target_normals=normals_wp,
            max_iterations=max_iterations,
            max_distance=1e-6,
        )
    else:
        matrix_wp, _, cost = od.registration.icp_point_to_plane(
            source_wp,
            target_wp,
            None,
            target_normals=normals_wp,
            max_iterations=max_iterations,
            robust_kernel="tukey",
            robust_scale=1e-9,
        )
    assert np.isfinite(matrix_wp.numpy()).all()
    assert np.allclose(matrix_wp.numpy()[0], np.eye(4), atol=1e-6)
    if method == "tukey":
        assert not np.isfinite(cost)
    else:
        assert cost == np.inf


@pytest.mark.parametrize("max_iterations", [2, 10])
def test_icp_point_to_plane_weightless_after_the_first_round(
    device: str, max_iterations: int
) -> None:
    """
    Not a library comparison: a stop for zero weight after a kept step returns that step's pose.

    Random target normals make the first step overshoot until no correspondence survives the
    distance gate (found by a random search; this fixture stops at the second round). The round
    that finds no weight solves nothing and leaves an identity step, so the closing
    correspondence pass -- which applies the step like every other search -- leaves the points
    where the kept transform put them, and reports ``inf``. Non-vacuity: the kept transform moved.
    Mutation probe: leaving the last real step in place applies it a second time and fails the
    image comparison in both arms.
    """
    rng = np.random.default_rng(4)
    target_np = rng.standard_normal((40, 3)).astype(np.float32)
    normals_np = rng.standard_normal((40, 3))
    normals_np /= np.linalg.norm(normals_np, axis=1, keepdims=True)
    source_np = target_np + rng.uniform(0.02, 0.5) * rng.standard_normal((40, 3))
    source_np = source_np.astype(np.float32)

    matrix_wp, transformed_wp, cost = od.registration.icp_point_to_plane(
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        target_normals=points_to_warp(normals_np.astype(np.float32), device),
        max_iterations=max_iterations,
        threshold=-np.inf,
        max_distance=0.1,
    )
    matrix_np = matrix_wp.numpy()[0].astype(np.float64)
    assert cost == np.inf
    assert np.isfinite(matrix_np).all()
    assert not np.allclose(matrix_np, np.eye(4), atol=1e-3)
    expected_np = source_np @ matrix_np[:3, :3].T + matrix_np[:3, 3]
    assert np.allclose(transformed_wp.numpy(), expected_np, rtol=1e-5, atol=1e-5)


def test_icp_point_to_plane_convergence_stop_matches_the_host_rule(device: str) -> None:
    """
    Not a library comparison: the device loop's convergence break against the host's rule.

    The iterations after the first run as one recorded device loop whose ``dim=1`` round kernel
    applies ``old_cost - cost < threshold`` itself. Iteration ``i`` tests the objective at the pose
    after ``i`` steps, which is exactly the ``cost`` a call pinned to ``i`` iterations returns, so
    the pinned costs ``c(0), c(1), ...`` give the host's answer: the loop stops after the solve of
    the first ``i >= 1`` with ``c(i - 1) - c(i) < threshold``, i.e. it returns the pinned
    ``i + 1``-iteration result -- to the bit on the CPU device, where the accumulation is serial.
    Non-vacuity: that stop lies strictly between the first iterations and the cap. Mutation probe:
    scaling the kernel's threshold by 0.1 moves the stop and fails the comparison.
    """
    rng = np.random.default_rng(23)
    target_np = rng.standard_normal((100, 3)).astype(np.float32) * 2.0
    normals_np = target_np / np.linalg.norm(target_np, axis=1, keepdims=True)
    source_np = (target_np + np.array([0.5, 0.25, -0.15], dtype=np.float32)).astype(np.float32)
    call = partial(
        od.registration.icp_point_to_plane,
        points_to_warp(source_np, device),
        points_to_warp(target_np, device),
        None,
        target_normals=points_to_warp(normals_np, device),
        robust_kernel="tukey",
        robust_scale=0.2,
    )
    threshold, cap = 1e-2, 30
    pinned = [call(max_iterations=count, threshold=-np.inf) for count in range(cap + 1)]
    costs = [result[2] for result in pinned]
    stop = next(i for i in range(1, cap) if costs[i - 1] - costs[i] < threshold)
    assert 2 < stop + 1 < cap
    matrix_wp, transformed_wp, cost = call(max_iterations=cap, threshold=threshold)
    expected_matrix_wp, expected_transformed_wp, expected_cost = pinned[stop + 1]
    if wp.get_device(device).is_cuda:
        assert np.allclose(matrix_wp.numpy(), expected_matrix_wp.numpy(), atol=1e-5)
        assert np.isclose(cost, expected_cost, rtol=1e-4)
    else:
        assert np.array_equal(matrix_wp.numpy(), expected_matrix_wp.numpy())
        assert np.array_equal(transformed_wp.numpy(), expected_transformed_wp.numpy())
        assert cost == expected_cost


def test_icp_point_to_plane_face_normals_change_no_answer(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: ``target_face_normals=`` only spares the pass that forms them.

    A shifted copy of the sphere registers onto it either way, to the same transform, points and
    cost, bit for bit.
    """
    _mesh_tm, mesh_wp = sphere_irregular
    target = od.Trimesh(mesh_wp.points, mesh_wp.indices)
    shifted_np = target.vertices.numpy() + np.array([0.05, -0.02, 0.03], dtype=np.float32)
    source_wp = points_to_warp(shifted_np, str(mesh_wp.device))

    plain = od.registration.icp_point_to_plane(source_wp, target.vertices, target.faces)
    given = od.registration.icp_point_to_plane(
        source_wp, target.vertices, target.faces, target_face_normals=target.face_normals
    )
    assert np.array_equal(given[0].numpy(), plain[0].numpy())
    assert np.array_equal(given[1].numpy(), plain[1].numpy())
    assert given[2] == plain[2]


def test_icp_point_to_plane_validates_its_arguments(device: str) -> None:
    """
    Not a library comparison: the guards on ``robust_kernel``, ``target_normals`` and the gates.

    The two distance gates exclude each other and the factor must be positive.

    An unrecognised name used to index ``_ROBUST_KINDS`` directly and surface as a bare
    ``KeyError('bogus')``, which names neither the argument nor the three kernels. All three
    documented names still run, which is what keeps the guard from being a spelling of
    "reject everything". A point-cloud target also needs one normal per point: none at all, or 40
    of 60, raises.
    """
    rng = np.random.default_rng(18)
    target_np = rng.standard_normal((60, 3)).astype(np.float32)
    normals_np = target_np / np.linalg.norm(target_np, axis=1, keepdims=True)
    source_wp = points_to_warp(target_np + 0.05, device)
    target_wp = points_to_warp(target_np, device)
    normals_wp = points_to_warp(normals_np, device)
    for bad_normals_wp in (None, points_to_warp(normals_np[:40], device)):
        with pytest.raises(ValueError, match="target_normals"):
            od.registration.icp_point_to_plane(
                source_wp, target_wp, None, target_normals=bad_normals_wp
            )
    with pytest.raises(ValueError, match="robust_kernel must be one of"):
        od.registration.icp_point_to_plane(
            source_wp,
            target_wp,
            None,
            target_normals=normals_wp,
            robust_kernel="bogus",  # pyright: ignore[reportArgumentType]  # deliberately off-menu
        )
    with pytest.raises(ValueError, match="not both"):
        od.registration.icp_point_to_plane(
            source_wp,
            target_wp,
            None,
            target_normals=normals_wp,
            max_distance=0.5,
            max_distance_factor=2.0,
        )
    for bad_factor in (0.0, -1.0):
        with pytest.raises(ValueError, match="max_distance_factor must be positive"):
            od.registration.icp_point_to_plane(
                source_wp,
                target_wp,
                None,
                target_normals=normals_wp,
                max_distance_factor=bad_factor,
            )
    for robust_kernel in ("none", "huber", "tukey"):
        matrix_wp, _, _ = od.registration.icp_point_to_plane(
            source_wp,
            target_wp,
            None,
            target_normals=normals_wp,
            max_iterations=2,
            robust_kernel=robust_kernel,
        )
        assert np.isfinite(matrix_wp.numpy()).all()


# --- od.config.deterministic(False): the arrival-order block commits ---


def _register(device: str, function: str) -> tuple[np.ndarray, float]:
    """One registration of a sampled box onto a rotated copy, returning its matrix and cost."""
    vertices_wp, faces_wp = od.creation.box(extents=(3.0, 2.0, 1.0), device=device)
    source_wp, _ = od.sample.sample_surface(vertices_wp, faces_wp, 20_000, seed=0)
    motion = od.transform.rotation_matrix((0.0, 0.0, 1.0), 0.1, center=(0.2, 0.1, 0.0))
    if function == "procrustes":
        target_wp = od.transform.transform_points(source_wp, motion)
        matrix_wp, _, cost = od.registration.procrustes(source_wp, target_wp, scale=False)
    elif function == "icp":
        moved_wp = od.transform.transform_points(vertices_wp, motion)
        matrix_wp, _, cost = od.registration.icp(source_wp, moved_wp, faces_wp, max_iterations=10)
    else:
        moved_wp = od.transform.transform_points(vertices_wp, motion)
        matrix_wp, _, cost = od.registration.icp_point_to_plane(
            source_wp, moved_wp, faces_wp, max_iterations=5, robust_kernel="huber"
        )
    return od.transform.matrix_to_numpy(matrix_wp), cost


@pytest.mark.parametrize("function", ["procrustes", "icp", "icp_point_to_plane"])
def test_registration_arrival_order_agrees_with_the_default(device: str, function: str) -> None:
    """
    Ordito against ordito: determinism off fits the default's transform to rounding.

    The mode only swaps each round's fixed-order block commit (and the robust scale's fallback
    sums) for one atomic per block, so 20 blocks of correspondences may move the fit in its last
    float32 bits on CUDA and nowhere else; the reference comparisons above pin the default. The
    motion is a real rotation, so the matrix is not the identity either arm could fall back to.
    """
    fixed_matrix, fixed_cost = _register(device, function)
    with od.config.deterministic(False):
        arrival_matrix, arrival_cost = _register(device, function)
    assert np.abs(fixed_matrix - np.eye(4)).max() > 1e-2
    assert np.allclose(fixed_matrix, arrival_matrix, rtol=1e-4, atol=1e-5)
    assert np.isclose(fixed_cost, arrival_cost, rtol=1e-3, atol=1e-7)
