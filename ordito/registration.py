"""Point cloud registration: Procrustes analysis and ICP."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, TypeVar, cast, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    launch_radix_select,
    mesh_id,
    radix_select_scratch,
    read_scalar,
    read_values,
    record_device_loop,
    require_nonempty_mesh,
    require_same_device,
    search_order,
    searched_mesh,
)
from ordito.constants import TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import registration as kernel_registration
from ordito.kernels import transform as kernel_transform

DType = TypeVar("DType")


# ``return_cost`` is keyword-only, and that is what lets the overload set be unambiguous. The
# ``Literal[True]`` overload must come first because ``True`` is the runtime default and overload
# resolution picks the first match -- listing ``Literal[False]`` first would type the bare
# ``procrustes(a, b)`` call as returning the matrix alone, when it in fact returns the three-tuple.
# While ``return_cost`` was positional it also had to carry a default in the ``False`` overload
# (a non-defaulted parameter cannot follow defaulted ones), which made a no-argument call match
# both overloads with incompatible return types. Keyword-only removes the default, and with it
# the overlap.
@overload
def procrustes(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    return_cost: Literal[True] = True,
) -> tuple[wp.array[wp.mat44], wp.array[wp.vec3], float]: ...
@overload
def procrustes(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    return_cost: Literal[False],
) -> wp.array[wp.mat44]: ...
@overload
def procrustes(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    return_cost: bool = True,
) -> tuple[wp.array[wp.mat44], wp.array[wp.vec3], float] | wp.array[wp.mat44]: ...
def procrustes(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    return_cost: bool = True,
) -> tuple[wp.array[wp.mat44], wp.array[wp.vec3], float] | wp.array[wp.mat44]:
    """
    Find the optimal transform mapping point cloud *a* onto *b*.

    Warp port of [`trimesh.registration.procrustes`][]. Accepts and returns
    GPU-resident arrays; no NumPy in the hot path.

    Parameters
    ----------
    a, b:
        ``(n,)`` corresponding point clouds.
    weights:
        ``(n,)`` per-point weights.
        Uniform weights are assumed when ``None``.
    reflection:
        Allow reflections in the rotation component.
    translation:
        Allow translation.
    scale:
        Allow uniform scaling.
    return_cost:
        Keyword-only. When ``True`` (the default) also return the transformed points and cost.

    Returns
    -------
    matrix:
        ``(1,)`` array encoding the transform.
    transformed:
        ``(n,)`` image of *a* under the transform.
        Only returned when ``return_cost=True``.
    cost:
        Weighted mean of squared distances between *transformed* and *b*.
        Only returned when ``return_cost=True``.

    Raises
    ------
    RuntimeError
        If ``a``, ``b`` and ``weights`` are not all on one device.
    ValueError
        If ``b`` (or a non-empty ``weights``) does not have the same length as ``a``, or a
        non-empty ``weights`` sums to zero.

    Notes
    -----
    Latency-bound at every size that matters: the fit is two kernel launches (four with
    ``return_cost``), one allocation for the packed moment accumulator and one readback, so the
    cost is nearly flat in ``n``. [`icp`][ordito.registration.icp] runs the same fit inside a
    device-side loop, with no readback per iteration.

    **The returned matrix is column-vector, which is the transpose of pytorch3d's.**
    ``pytorch3d.ops.corresponding_points_alignment`` solves the row-vector form ``s X R + T = Y``,
    so its ``R`` is this matrix's linear block divided by the scale and *transposed*.

    Examples
    --------
    Recover a known rigid motion from corresponding points:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.box(extents=(3.0, 2.0, 1.0))
    source, _ = od.sample.sample_surface(vertices, faces, 1000, seed=0)
    motion = od.transform.rotation_matrix((0.0, 0.0, 1.0), 0.1, center=(0.2, 0.1, 0.0))
    target = od.transform.transform_points(source, motion)
    matrix, transformed, cost = od.registration.procrustes(source, target, scale=False)
    error = od.transform.matrix_to_numpy(matrix) - od.transform.matrix_to_numpy(motion)
    print(bool(np.abs(error).max() < 1e-3))  # True
    print(f"{cost:.6f}")  # 0.000000
    ```
    """
    require_same_device(a=a, b=b, weights=weights)
    n = a.size
    device = a.device
    if b.size != n:
        raise ValueError(f"a and b must have the same length, got {n} and {b.size}")
    # A zero-length weights array is the kernels' own "uniform weights" sentinel (see
    # ``_zero_length``), not a caller mistake -- only a non-empty mismatch is a real error.
    if weights is not None and weights.size not in (0, n):
        raise ValueError(f"weights must have the same length as a, got {weights.size} and {n}")

    if n == 0:
        matrix = _identity_mat44(device)
        if not return_cost:
            return matrix
        return matrix, _launch.clone(a), 0.0

    weighted = weights is not None and weights.size == n
    # One ``PROCRUSTES_ACC_SIZE`` row per block, added in a fixed order into the leading slots,
    # so the fit and its cost repeat bit for bit on CUDA.
    blocks = kernel_reduce.blocks_1d(n)
    stride = int(kernel_registration.PROCRUSTES_ACC_SIZE)
    acc = _launch.block_partials(blocks, stride, wp.float32, device)[0]
    out_matrix = _launch.empty(1, dtype=wp.mat44, device=device)
    if weights is None:
        weights = _zero_length(wp.float32, device)
    _launch.launch_tiled(
        kernel_registration.accumulate_procrustes_moments,
        dim=blocks,
        inputs=[a, b, weights, translation, stride, acc],
        block_dim=TILE_1D,
        device=device,
    )

    # An all-zero non-empty ``weights`` divides by zero inside the kernel (the accumulated weight
    # sum is the denominator of every centroid and, with ``scale=True``, of the singular values
    # too), silently returning a matrix of NaN with no exception. The fit accumulates that sum, so
    # the check reads it back after the fit rather than running a reduction over ``weights`` first
    # -- the fit it would have skipped is two launches, against a launch, an allocation and a host
    # sync for the reduction. Its NaN output is discarded by the raise.
    if not return_cost:
        _launch.launch(
            kernel_registration.build_procrustes_matrix,
            dim=1,
            inputs=[a, b, acc, reflection, translation, scale, out_matrix],
            device=device,
        )
        if weighted and float(read_scalar(acc, int(kernel_registration.ACC_W_SUM))) == 0.0:
            raise ValueError("weights sum to zero: no point carries any weight")
        return out_matrix

    out_transformed = _launch.empty(n, dtype=wp.vec3, device=device)
    # One launch, not three: the fit, the moved points and the residual reduced against them.
    _launch.launch_tiled(
        kernel_registration.fit_transform_and_accumulate_cost,
        dim=blocks,
        inputs=[
            a,
            b,
            weights,
            acc,
            reflection,
            translation,
            scale,
            stride,
            blocks,
            wp.float64(0.0),
            wp.int32(0),
        ],
        outputs=[
            out_matrix,
            out_transformed,
            _zero_length(wp.mat44, device),
            _zero_length(wp.int32, device),
            _zero_length(wp.int32, device),
        ],
        block_dim=TILE_1D,
        device=device,
    )
    cost_slot = int(kernel_registration.ACC_COST)
    # One readback for the whole accumulator: the cost is returned on the host. ``ACC_W_SUM``
    # rides along in the same transfer when ``weights`` is given, for the zero-sum guard. Two
    # ``read_scalar`` calls measured worse than one ``read_values`` even though the second read
    # rides on a drained pipeline, and one ``read_scalar`` is better when only the cost is wanted,
    # because ``.numpy()`` allocates a host array where ``read_scalar`` reuses a cached scratch.
    if not weighted:
        return out_matrix, out_transformed, float(read_scalar(acc, cost_slot))
    # The leading slots only: the block rows follow them.
    acc_np = read_values(acc, 0, cost_slot + 1)
    if float(acc_np[int(kernel_registration.ACC_W_SUM)]) == 0.0:
        raise ValueError("weights sum to zero: no point carries any weight")
    return out_matrix, out_transformed, float(acc_np[cost_slot])


@overload
def procrustes_from_offsets(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    robust_rounds: int = 0,
    huber_scale: float = 1.5,
    huber_floor: float = 0.0,
    cumulative: bool = False,
    lower_median: bool = False,
    return_weights: Literal[False] = False,
) -> wp.array[wp.mat44]: ...
@overload
def procrustes_from_offsets(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    robust_rounds: int = 0,
    huber_scale: float = 1.5,
    huber_floor: float = 0.0,
    cumulative: bool = False,
    lower_median: bool = False,
    return_weights: Literal[True],
) -> tuple[wp.array[wp.mat44], wp.array[wp.float32]]: ...
def procrustes_from_offsets(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    offsets: wp.array[wp.int32],
    weights: wp.array[wp.float32] | None = None,
    reflection: bool = True,
    translation: bool = True,
    scale: bool = True,
    *,
    robust_rounds: int = 0,
    huber_scale: float = 1.5,
    huber_floor: float = 0.0,
    cumulative: bool = False,
    lower_median: bool = False,
    return_weights: bool = False,
) -> wp.array[wp.mat44] | tuple[wp.array[wp.mat44], wp.array[wp.float32]]:
    """
    Optimal transform of each of several sets of corresponding points, optionally Huber-robust.

    Set ``s`` is the pairs ``a[offsets[s]:offsets[s + 1]]`` and ``b[offsets[s]:offsets[s + 1]]``;
    its transform minimises ``sum w_i |M a_i - b_i|^2`` over the pairs of that set alone.

    With ``robust_rounds > 0`` each set is refitted that many times by iteratively reweighted least
    squares: a round measures every pair's residual ``r_i = |M a_i - b_i|`` under the previous
    fit, takes ``delta = max(huber_scale * median(r), huber_floor)`` over the set, and refits with
    weights ``w_i * min(1, delta / r_i)``, so pairs far beyond the set's typical residual lose
    influence.

    Parameters
    ----------
    a, b
        ``(n_points,)`` corresponding points, the sets packed one after another.
    offsets
        ``(n_sets + 1,)`` start of each set in ``a`` and ``b``, ending at ``n_points``.
    weights
        ``(n_points,)`` non-negative per-pair weights. Uniform weights are assumed when ``None``.
    reflection
        Allow reflections in the rotation component.
    translation
        Allow translation.
    scale
        Allow uniform scaling, at the least-squares scale.
    robust_rounds
        Keyword-only. Huber reweighting rounds after the first fit; ``0`` fits once.
    huber_scale
        Keyword-only. ``delta`` as a multiple of the set's median residual.
    huber_floor
        Keyword-only. Least ``delta``, in the points' units, so a nearly exact fit does not
        down-weight ordinary noise.
    cumulative
        Keyword-only. Multiply each round's factors into the previous round's weights instead of
        ``weights``, so a persistent outlier loses more weight every round.
    lower_median
        Keyword-only. Take the lower of the two middle residuals as an even set's median instead of
        their mean.
    return_weights
        Keyword-only. Also return the weights of each set's last fit.

    Returns
    -------
    matrices
        ``(n_sets,)`` column-vector transforms, ``M a`` approximating ``b``; the identity for an
        empty set or one whose weights sum to zero.
    fit_weights
        ``(n_points,)`` weights of the last fit: ``weights`` (or ones) reweighted by the rounds.
        Only returned when ``return_weights=True``.

    Raises
    ------
    RuntimeError
        If ``a``, ``b``, ``offsets`` and ``weights`` are not all on one device.
    ValueError
        If ``b`` or ``weights`` does not have the length of ``a``, ``offsets`` is empty,
        ``robust_rounds`` or ``huber_floor`` is negative, or ``huber_scale`` is not positive.

    See Also
    --------
    [`procrustes`][ordito.registration.procrustes] :
        One set, split across the device, with trimesh's scale.

    Notes
    -----
    The scale is the least-squares one (Umeyama's, as in pytorch3d's
    ``corresponding_points_alignment`` with ``estimate_scale=True``), not
    [`procrustes`][ordito.registration.procrustes]' ratio of the two sets' spreads, which
    [`trimesh.registration.procrustes`][] defines; the two agree when the fit is exact. A set of
    coincident points keeps scale one.

    Each set is fitted, and refitted, by one block of threads in a single launch, with no host
    synchronisation and no atomics, so the result repeats bit for bit. That suits many sets of up to
    a few thousand points; for one large cloud use
    [`procrustes`][ordito.registration.procrustes].

    The returned matrices are column-vector, the transpose of pytorch3d's ``R`` (see
    [`procrustes`][ordito.registration.procrustes]).

    Examples
    --------
    Fit two rigidly moved copies of a box sample at once, one with a gross outlier the robust
    rounds discount:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    source, _ = od.sample.sample_surface(vertices, faces, 50, seed=0)
    source_np = source.numpy()
    motion = od.transform.rotation_matrix((0.0, 0.0, 1.0), 0.3)
    moved_np = od.transform.transform_points(source, motion).numpy()
    outlier_np = moved_np.copy()
    outlier_np[0] += 10.0
    a = wp.array(np.concatenate([source_np, source_np]), dtype=wp.vec3)
    b = wp.array(np.concatenate([moved_np, outlier_np]), dtype=wp.vec3)
    offsets = wp.array([0, 50, 100], dtype=wp.int32)
    matrices, fit_weights = od.registration.procrustes_from_offsets(
        a, b, offsets, scale=False, robust_rounds=4, return_weights=True
    )
    error = np.abs(matrices.numpy() - od.transform.matrix_to_numpy(motion)).max(axis=(1, 2))
    print(bool(error[0] < 1e-4), bool(error[1] < 1e-2))  # True True
    print(bool(fit_weights.numpy()[50] < 0.05))  # True
    ```
    """
    require_same_device(a=a, b=b, offsets=offsets, weights=weights)
    n = a.size
    device = a.device
    if b.size != n:
        raise ValueError(f"a and b must have the same length, got {n} and {b.size}")
    if weights is not None and weights.size != n:
        raise ValueError(f"weights must have the same length as a, got {weights.size} and {n}")
    if offsets.size == 0:
        raise ValueError("offsets must hold at least the leading 0 (n_sets + 1 entries)")
    if robust_rounds < 0:
        raise ValueError(f"robust_rounds must be non-negative, got {robust_rounds}")
    if not huber_scale > 0.0:
        raise ValueError(f"huber_scale must be positive, got {huber_scale}")
    if huber_floor < 0.0:
        raise ValueError(f"huber_floor must be non-negative, got {huber_floor}")

    n_sets = offsets.size - 1
    matrices = _launch.empty(n_sets, dtype=wp.mat44, device=device)
    keep_weights = return_weights or (cumulative and robust_rounds > 0)
    out_weights = (
        _launch.empty(n, dtype=wp.float32, device=device)
        if keep_weights
        else _zero_length(wp.float32, device)
    )
    if n_sets > 0:
        residuals = (
            _launch.empty(n, dtype=wp.float32, device=device)
            if robust_rounds > 0
            else _zero_length(wp.float32, device)
        )
        scale_mode = (
            kernel_registration.SCALE_LEAST_SQUARES if scale else kernel_registration.SCALE_NONE
        )
        _launch.launch_tiled(
            kernel_registration.procrustes_sets,
            dim=n_sets,
            inputs=[
                a,
                b,
                weights if weights is not None else _zero_length(wp.float32, device),
                offsets,
                reflection,
                translation,
                scale_mode,
                robust_rounds,
                huber_scale,
                huber_floor,
                cumulative,
                lower_median,
                residuals,
            ],
            outputs=[matrices, out_weights],
            block_dim=TILE_1D,
            device=device,
        )
    if not return_weights:
        return matrices
    return matrices, out_weights


_ROBUST_KINDS: dict[str, int] = {"none": 0, "huber": 1, "tukey": 2}


def icp(
    a: wp.array[wp.vec3],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32] | None = None,
    *,
    initial: wp.array[wp.mat44] | wp.mat44 | None = None,
    max_iterations: int = 20,
    threshold: float = 1e-5,
    max_distance: float | None = None,
    reflection: bool = False,
    translation: bool = True,
    scale: bool = False,
    method: Literal["all_points", "trimesh", "open3d", "pytorch3d", "pyvista"] = "all_points",
    target_index: wp.Mesh | wp.Bvh | None = None,
) -> tuple[wp.array[wp.mat44], wp.array[wp.vec3], float]:
    """
    Point-to-point iterative closest point registration.

    Aligns the source cloud *a* onto a target mesh or point cloud by repeatedly
    matching each source point to its nearest target counterpart and solving the
    resulting correspondence with [`procrustes`][ordito.registration.procrustes].
    Following the ``pytorch3d`` formulation, every iteration re-aligns the
    *original* *a* to the current correspondences, so the returned transform is a
    single map from *a* to the target (no incremental-composition drift). Only a
    rough initial alignment is required for a good result.

    Warp port combining [`trimesh.registration.icp`][] and
    ``pytorch3d.ops.iterative_closest_point``. Correspondence search runs on the
    GPU via [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]
    (mesh target) or [`query_nearest`][ordito.neighbors.query_nearest]
    (point-cloud target); the alignment is the GPU tiled SVD of
    [`procrustes`][ordito.registration.procrustes].

    Its ``R`` is the **transpose** of the linear block returned here, because it solves the
    row-vector form ``s X R + T = Y``; the *converged transform* is what is comparable, not the
    iteration count, since ``relative_rmse_thr`` is its own stopping rule.

    Parameters
    ----------
    a
        ``(n,)`` source point cloud.
    target_vertices
        ``(m,)`` target vertex positions. Used as the
        target point cloud when ``target_faces`` is ``None``.
    target_faces
        ``(3 * n_faces,)`` flat triangle index buffer of the target. When given, the internally
        built ``wp.Mesh`` aliases ``target_vertices`` and ``target_faces`` rather than copying them;
        do not mutate them for the duration of the call. When given (and non-empty),
        correspondences are the closest points on the triangle surface; otherwise
        the target is the point cloud ``target_vertices``.
    initial
        ``(1,)`` ``wp.mat44`` array or a scalar ``wp.mat44``: the initial transform seeding the
        first correspondence search. Identity when ``None``.
    max_iterations
        Maximum number of ICP iterations.
    threshold
        Stop when the cost decreases by less than this between iterations; under
        ``method="pyvista"``, once an iteration moves the landmarks by a root mean square of at
        most this.
    max_distance
        Reject correspondences farther than this (weight ``0``, excluded from the
        fit). No rejection when ``None``.
    reflection, translation, scale
        Forwarded to [`procrustes`][ordito.registration.procrustes]. Defaults are
        rigid (`reflection=False, scale=False`); set ``scale=True`` for a
        similarity transform.
    method
        ``"all_points"`` matches every point of *a* each iteration, as described above.
        ``"trimesh"``, ``"open3d"`` and ``"pytorch3d"`` are the same method under the names of
        the libraries whose point-to-point ICP it reproduces ([`trimesh.registration.icp`][],
        Open3D's ``registration_icp`` with ``TransformationEstimationPointToPoint``, and
        ``pytorch3d.ops.iterative_closest_point``): the same converged transform, each with its
        own stopping rule.
        ``"pyvista"`` is ``vtkIterativeClosestPointTransform`` as ``pyvista``'s ``align`` runs it:
        every ``n // 100``-th point of *a* is a landmark (every point when ``n <= 100``), *a* is
        first translated so its centroid lands on the target's (both centroids over every point,
        after ``initial``), and each iteration fits a rigid map of the landmarks onto their
        matches and composes it onto the transform so far. It is rigid only, in ``float64``.
        ``align``'s defaults are ``max_iterations=500`` and ``threshold=1e-5``.

        ``"all_points"`` is the default because it matches every source point each iteration and
        re-aligns the original cloud every time, so no error accumulates, and it takes the distance
        gate, reflection, translation and scale; ``"pyvista"`` matches a subsample of landmarks,
        composes each step onto the last, and is rigid only.
    target_index
        The structure the correspondence search queries, already built, to spare the build each
        call otherwise pays (worth it when one target is registered against repeatedly): a
        ``wp.Mesh`` over ``target_vertices`` and ``target_faces`` for a mesh target
        ([`Trimesh.warp_mesh`][ordito.mesh.Trimesh.warp_mesh] is the cached one), or a ``wp.Bvh``
        over ``target_vertices`` for a point-cloud target
        ([`bvh_from_points`][ordito.neighbors.bvh_from_points]; ``leaf_size=1`` is what the call
        builds itself). Not checked against them: the search answers for the geometry it holds.

    Returns
    -------
    matrix
        ``(1,)`` transform mapping *a* onto the target.
    transformed
        ``(n,)`` image of *a* under *matrix*.
    cost
        Weighted mean squared correspondence distance at the final iteration; under
        ``method="pyvista"``, over the landmarks.

    Raises
    ------
    ValueError
        If ``method`` is not ``"all_points"``, ``"trimesh"``, ``"open3d"``, ``"pytorch3d"`` or
        ``"pyvista"``, or if ``method="pyvista"`` is combined with ``max_distance``,
        ``reflection=True``, ``translation=False`` or ``scale=True``, which VTK's rigid landmark
        fit does not have.
    TypeError
        If ``target_index`` is not a ``wp.Bvh`` for a point-cloud target, or not a ``wp.Mesh`` for
        a mesh target.
    RuntimeError
        If ``a``, ``target_vertices``, ``target_faces``, ``initial`` and ``target_index`` are not
        all on one device.

    See Also
    --------
    [`procrustes`][ordito.registration.procrustes]
    [`icp_point_to_plane`][ordito.registration.icp_point_to_plane]
    [`trimesh.registration.icp`][]

    Examples
    --------
    Recover a small rigid motion of a box from points sampled on the unmoved box; no
    correspondences are given:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.box(extents=(3.0, 2.0, 1.0))
    source, _ = od.sample.sample_surface(vertices, faces, 1000, seed=0)
    motion = od.transform.rotation_matrix((0.0, 0.0, 1.0), 0.1, center=(0.2, 0.1, 0.0))
    moved = od.transform.transform_points(vertices, motion)
    matrix, aligned, cost = od.registration.icp(
        source, moved, faces, max_iterations=50, threshold=1e-9
    )
    error = od.transform.matrix_to_numpy(matrix) - od.transform.matrix_to_numpy(motion)
    print(bool(np.abs(error).max() < 1e-3))  # True
    print(f"{cost:.6f}")  # 0.000000
    ```
    """
    require_same_device(
        a=a,
        target_vertices=target_vertices,
        target_faces=target_faces,
        initial=initial,
        target_index=target_index,
    )
    if method not in ("all_points", "trimesh", "open3d", "pytorch3d", "pyvista"):
        raise ValueError(
            "method must be 'all_points', 'trimesh', 'open3d', 'pytorch3d' or 'pyvista', "
            f"got {method!r}"
        )
    if method == "pyvista" and (max_distance is not None or reflection or not translation or scale):
        raise ValueError(
            "method='pyvista' is a rigid fit with no distance gate: it takes no max_distance, "
            "reflection, scale or translation=False"
        )
    device = a.device
    n = a.size

    if n == 0 or target_vertices.size == 0:
        return _identity_mat44(device), _launch.clone(a), math.inf

    # ``total`` is the transform kept so far, and ``_resolve_initial``'s own copy, so the loop may
    # rewrite it in place. The source is never moved inside the loop: each correspondence pass
    # moves its own point by ``total`` in registers, and ``transformed`` is written again after the
    # loop by the transform it kept. The seed image is the answer of a call that runs no
    # iteration.
    total = _resolve_initial(initial, device)
    transformed = _launch.empty(n, dtype=wp.vec3, device=device)
    if max_iterations <= 0:
        _apply_transform(a, total, transformed)
        return total, transformed, math.inf
    is_mesh = _is_mesh_target(target_faces)
    if method == "pyvista" and target_index is None and target_faces is not None and is_mesh:
        # Each landmark's match is searched again in ``float64``, down a ``wp.Mesh``'s own tree. It
        # aliases the caller's buffers.
        target_index = wp.Mesh(points=target_vertices, indices=target_faces)
    target = _resolve_icp_target(
        target_vertices, target_faces, "icp", target_index, (n, max_iterations)
    )
    if method == "pyvista":
        # VTK's landmarks: every ``n // 100``-th point while ``n > 100``, so between 100 and 199 of
        # them, few enough for the whole loop to run as one block: one launch and one readback.
        landmark_step = n // _PYVISTA_MAX_LANDMARKS if n > _PYVISTA_MAX_LANDMARKS else 1
        landmark_count = n // landmark_step
        landmark_matches = _launch.empty(landmark_count, dtype=wp.vec3d, device=device)
        landmark_cost = _launch.empty(1, dtype=wp.float64, device=device)
        _launch.launch_tiled(
            kernel_registration.landmark_icp,
            dim=1,
            inputs=[
                target.id,
                target.tree,
                target_vertices,
                target.is_cloud,
                a,
                landmark_step,
                landmark_count,
                max_iterations,
                wp.float64(threshold),
                landmark_matches,
                total,
                landmark_cost,
            ],
            block_dim=kernel_registration.LANDMARK_ICP_BLOCK_DIM,
            device=device,
        )
        _apply_transform(a, total, transformed)
        # The landmarks' cost: the call's one readback.
        return total, transformed, float(read_scalar(landmark_cost, 0))

    # Every buffer is allocated once and rewritten in place by every round. The fit lands in
    # ``fitted`` and is kept in ``total`` only once ``close_point_to_point_round`` has seen that it
    # carried weight; ``state`` is the shared round / condition word; ``acc`` is the fit's moments
    # plus the kept fit's cost, which is also the "previous cost" the convergence test reads.
    # ``acc`` holds one ``ICP_POINT_ACC_SIZE`` row per block, added in a fixed order into the
    # leading slots, where the kept cost also lives, so every round repeats bit for bit on CUDA.
    # After ``state`` comes the integer ticket that elects the fit's last block to close the round
    # under the atomic commit (``kernel_reduce.last_atomic_block``). All of them, the matches and a
    # distance gate's weights are one zeroed allocation: only ``acc`` and the state words need the
    # zeros, and the rest are written before they are read.
    blocks = kernel_reduce.blocks_1d(n)
    stride = int(kernel_registration.ICP_POINT_ACC_SIZE)
    words = kernel_array.LOOP_STATE_SIZE
    parts = [
        (wp.float32, _launch.block_partials_size(blocks, stride)),
        (wp.int32, words + 1),
        (wp.mat44, 1),
        (wp.vec3, n),
    ]
    if max_distance is not None:
        parts.append((wp.float32, n))
    acc, state_and_ticket, fitted, closest, *gate = _launch.carve_typed(parts, device, zeroed=True)
    weights = gate[0] if gate else _zero_length(wp.float32, device)
    state = _launch.view(state_and_ticket, 0, words)
    ticket = _launch.view(state_and_ticket, words, words + 1)

    order = _icp_order(a, target_vertices, not target.is_cloud)
    lanes = _launch.walk_lanes(n, device)
    search_inputs = [
        target.id,
        target.tree,
        target_vertices,
        a,
        total,
        target.is_cloud,
        wp.float32(target.query_max),
        wp.float32(max_distance if max_distance is not None else 0.0),
        order,
        wp.int32(lanes),
        closest,
        weights,
    ]
    moment_inputs = [a, closest, weights, translation, stride, acc]
    fit_inputs = [
        a,
        closest,
        weights,
        acc,
        reflection,
        translation,
        scale,
        stride,
        blocks,
        wp.float64(threshold),
        wp.int32(max_iterations),
        fitted,
        _zero_length(wp.vec3, device),
        total,
        state,
        ticket,
    ]

    if wp.get_device(device).is_cpu:
        # The CPU device runs a launch's threads and blocks one after another: the whole loop in
        # one launch (``icp_point_to_point_serial``). A weightless round 0 stops it and leaves
        # ``total`` the seed and the kept cost ``inf``, the gated early return's answer.
        _launch.launch_tiled(
            kernel_registration.icp_point_to_point_serial,
            dim=[1],
            inputs=[
                int(max_iterations > 1),
                blocks,
                target.id,
                target.tree,
                target_vertices,
                a,
                target.is_cloud,
                wp.float32(target.query_max),
                wp.float32(max_distance if max_distance is not None else 0.0),
                order,
                reflection,
                translation,
                scale,
                stride,
                wp.float64(threshold),
                wp.int32(max_iterations),
                _zero_length(wp.vec3, device),
                closest,
                weights,
                acc,
                fitted,
                total,
                state,
                ticket,
            ],
            block_dim=1,
            device=device,
        )
        _apply_transform(a, total, transformed)
        return total, transformed, float(read_scalar(acc, int(kernel_registration.ACC_KEPT_COST)))

    def iterate() -> None:
        _launch.launch(
            kernel_registration.point_to_point_correspondence_pass,
            dim=n * lanes,
            inputs=search_inputs,
            device=device,
        )
        _launch.launch_tiled(
            kernel_registration.accumulate_procrustes_moments,
            dim=blocks,
            inputs=moment_inputs,
            block_dim=TILE_1D,
            device=device,
        )
        # The fit, its cost and the round's close (``close_point_to_point_round``) in one launch.
        _launch.launch_tiled(
            kernel_registration.fit_transform_and_accumulate_cost,
            dim=blocks,
            inputs=fit_inputs,
            block_dim=TILE_1D,
            device=device,
        )

    # Iteration 0 is issued from the host and seeds the condition; iterations 1.. are one recorded
    # body replayed on the device, which a one-iteration call has no need to record. The recording
    # is taken while round 0 runs and hides behind it. Round 0 can stop the loop only by being
    # weightless (its test compares against an ``inf`` previous cost), which only a distance gate
    # can make it -- uniform weights sum to ``n`` -- so only a gated call reads the round counter,
    # which a weightless round does not advance, before launching what it recorded. The read comes
    # after the recording, so it finds round 0 finished and waits on nothing. Declined
    # (2026-11-09): issuing the rounds from the host instead (a round past convergence would refine
    # the fit, so several a read need the three kernels gated): one a read lost 1.02-1.14x over
    # ``icp_point_cloud``, ``icp_point_to_plane_cloud`` and ``icp_mesh`` on ``sphere_small`` to
    # ``sphere_large``, so the recording costs less than the reads it removes.
    iterate()
    if max_iterations > 1:
        replay = record_device_loop(
            device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), iterate
        )
        if max_distance is not None and int(read_scalar(state, int(kernel_array.LOOP_ROUND))) == 0:
            # Weightless at the seed: ``total`` is the seed, and ``transformed`` its image.
            _apply_transform(a, total, transformed)
            return total, transformed, math.inf
        replay()
    _apply_transform(a, total, transformed)
    # The kept fit's cost, ``inf`` if every fit was weightless: a pinned call's one readback.
    return total, transformed, float(read_scalar(acc, int(kernel_registration.ACC_KEPT_COST)))


# ``vtkIterativeClosestPointTransform``'s ``MaximumNumberOfLandmarks`` at ``pyvista``'s default.
_PYVISTA_MAX_LANDMARKS = 100


def _icp_order(
    a: wp.array[wp.vec3], target_vertices: wp.array[wp.vec3], mesh_target: bool
) -> wp.array[wp.int32]:
    """
    Return the order the correspondence searches take *a*'s points in, empty for index order.

    ``_common.search_order`` of *a*, chosen once a call: every round moves *a* by one rigid map,
    which keeps a Hilbert patch of *a* a patch, so the one order serves every round. A mesh
    target takes it on CUDA only from the always-gate, a point cloud from the sampled test too;
    on the CPU a point cloud too small to leave the cache takes none
    (``kernel_registration.ORDER_MIN_CLOUD_TARGET_CPU``).
    """
    no_order = _zero_length(wp.int32, a.device)
    if (
        not mesh_target
        and wp.get_device(a.device).is_cpu
        and target_vertices.size < kernel_registration.ORDER_MIN_CLOUD_TARGET_CPU
    ):
        return no_order
    order = search_order(a, sampled_on_cuda=not mesh_target)
    return order if order is not None else no_order


# Values are zero-length arrays of the key's dtype; ``_zero_length`` restores the element type.
_ZERO_LENGTH: dict[tuple[str, type], object] = {}


def _zero_length(dtype: type[DType], device: wp.DeviceLike) -> wp.array[DType]:
    """
    Return a zero-length array of ``dtype``, shared per device: the kernels' "not given" sentinel.

    A zero-length ``weights`` means "every weight is 1" (``sample_weight``), so the common
    weightless call needs neither a ``wp.full(n, 1.0)`` allocation nor its fill, and a zero-length
    ``out_transformed`` asks ``fit_transform_and_accumulate_cost`` for the cost alone. The buffer
    carries no data, so one instance per device and dtype serves every caller.
    """
    key = (str(device), dtype)
    if key not in _ZERO_LENGTH:
        _ZERO_LENGTH[key] = _launch.empty(0, dtype=dtype, device=device)
    return cast("wp.array[DType]", _ZERO_LENGTH[key])


def icp_point_to_plane(
    a: wp.array[wp.vec3],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32] | None = None,
    *,
    target_normals: wp.array[wp.vec3] | None = None,
    initial: wp.array[wp.mat44] | wp.mat44 | None = None,
    max_iterations: int = 20,
    threshold: float = 1e-6,
    max_distance: float | None = None,
    max_distance_factor: float | None = None,
    robust_kernel: Literal["none", "huber", "tukey"] = "none",
    robust_scale: float | None = None,
    damping: float = 1e-6,
    target_index: wp.Mesh | wp.Bvh | None = None,
    target_face_normals: wp.array[wp.vec3] | None = None,
) -> tuple[wp.array[wp.mat44], wp.array[wp.vec3], float]:
    """
    Point-to-plane iterative closest point registration with optional robust loss.

    Minimizes the squared distance from each transformed source point to the
    *tangent plane* of its target correspondence, which converges faster than the
    point-to-point metric on smooth surfaces. Each iteration linearizes the
    residual, assembles the ``6x6`` Gauss-Newton system on the GPU, solves it, and
    composes the incremental rigid step into the running transform.

    Warp port of the ``libigl`` ``iterative_closest_point`` (rigid, point-to-plane)
    and Open3D's robust ``TransformationEstimationPointToPlane``. An optional
    Huber or Tukey M-estimator down-weights outlier correspondences.

    Parameters
    ----------
    a
        ``(n,)`` source point cloud.
    target_vertices
        ``(m,)`` target vertex positions.
    target_faces
        ``(3 * n_faces,)`` flat triangle index buffer of the target. When given, target normals are
        the closest triangles' face normals; otherwise the target is the point
        cloud ``target_vertices`` and ``target_normals`` is required. When given, the internally
        built ``wp.Mesh`` aliases ``target_vertices`` and ``target_faces`` rather than copying
        them; do not mutate them for the duration of the call.
    target_normals
        ``(m,)`` per-vertex normals for a point-cloud target. They need not be unit
        length: each is normalized where it is read, by the fit and by the robust scale alike (a
        zero normal contributes nothing). Required (and only used) when ``target_faces`` is
        ``None``. Estimate them with
        [`estimate_normals`][ordito.points.estimate_normals] if absent.
    initial
        ``(1,)`` ``wp.mat44`` array or scalar ``wp.mat44``: the initial transform.
        Identity when ``None``.
    max_iterations
        Maximum number of ICP iterations.
    threshold
        Stop after an iteration whose ``cost`` (see Returns) is less than ``threshold`` below the
        previous iteration's; a rise stops it too. The first iteration is never tested, and
        ``-inf`` runs all ``max_iterations``. For every kernel the tested quantity falls as the
        fit improves, including Tukey's, whose weights redescend.
    max_distance
        Reject correspondences farther than this. No rejection when ``None``.
    max_distance_factor
        Reject correspondences farther than this factor times the median correspondence distance,
        the median taken afresh at every iteration's correspondences (and at the final pose's, for
        ``cost``): a gate that follows the fit's own scale, where ``max_distance`` is fixed in
        the target's units. ``None`` (the default) for no such gate; not with ``max_distance``.
        On CUDA the median is selected on the device and the iterations run there as without a
        gate; on the CPU each iteration reads its median back, so its iterations are issued from
        the host one at a time. The ``threshold`` stop compares ``cost`` between iterations gated
        at their own medians.
    robust_kernel
        M-estimator applied to residuals: ``"none"``, ``"huber"``, or ``"tukey"``.
    robust_scale
        Tuning constant of the robust kernel (Huber ``k`` / Tukey ``c``). When
        ``None`` and a robust kernel is active, derived from the median absolute
        deviation of the first iteration's residuals.
    damping
        Relative Levenberg damping added to the normal-equations diagonal (scaled
        by its mean magnitude) for conditioning on planar/degenerate targets.
    target_index
        The structure the correspondence search queries, already built, to spare the build each
        call otherwise pays (worth it when one target is registered against repeatedly): a
        ``wp.Mesh`` over ``target_vertices`` and ``target_faces`` for a mesh target
        ([`Trimesh.warp_mesh`][ordito.mesh.Trimesh.warp_mesh] is the cached one), or a ``wp.Bvh``
        over ``target_vertices`` for a point-cloud target
        ([`bvh_from_points`][ordito.neighbors.bvh_from_points]; ``leaf_size=1`` is what the call
        builds itself). Not checked against them: the search answers for the geometry it holds.
    target_face_normals
        ``(n_faces,)`` unit face normals of a mesh target, as
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas] gives them
        ([`Trimesh.face_normals`][ordito.mesh.Trimesh.face_normals] caches them), to spare the pass
        that forms them on every call. Trusted, not checked; only used when ``target_faces`` is
        given.

    Returns
    -------
    matrix
        ``(1,)`` rigid transform mapping *a* onto the target.
    transformed
        ``(n,)`` image of *a* under *matrix*.
    cost
        The robust objective summed over the final iteration's in-range correspondences, with
        ``r`` the point-to-plane residual: ``sum r^2`` for ``"none"``; ``sum w(r) r^2`` for
        ``"huber"``, i.e. ``r^2`` within ``k`` and ``k |r|`` beyond it; and for ``"tukey"`` twice
        the biweight loss, ``c^2 / 3 * (1 - (1 - (r / c)^2)^3)`` within ``c`` and ``c^2 / 3``
        beyond it, so a correspondence the kernel rejects still counts at the saturated value. It
        is the objective of the returned ``matrix`` itself, over correspondences found at that
        pose -- one more correspondence pass after the last step, so it is also defined with
        ``max_iterations=0``, where it scores the initial transform. ``math.inf`` when no
        correspondence at that pose carries weight.

    Raises
    ------
    ValueError
        If ``robust_kernel`` is not one of the three names, if both ``max_distance`` and
        ``max_distance_factor`` are given or the factor is not positive, or if the target is a
        point cloud (``target_faces is None``) and ``target_normals`` is not provided, or does not
        have the same length as ``target_vertices``.
    TypeError
        If ``target_index`` is not a ``wp.Bvh`` for a point-cloud target, or not a ``wp.Mesh`` for
        a mesh target.
    RuntimeError
        If ``a``, ``target_vertices``, ``target_faces``, ``target_normals``, ``initial``,
        ``target_index`` and ``target_face_normals`` are not all on one device.

    See Also
    --------
    [`icp`][ordito.registration.icp]
    [`estimate_normals`][ordito.points.estimate_normals]
    [`normals_at_closest_faces`][ordito.proximity.normals_at_closest_faces]

    Examples
    --------
    Recover a small rigid motion of a box from points sampled on the unmoved box:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.box(extents=(3.0, 2.0, 1.0))
    source, _ = od.sample.sample_surface(vertices, faces, 1000, seed=0)
    motion = od.transform.rotation_matrix((0.0, 0.0, 1.0), 0.1, center=(0.2, 0.1, 0.0))
    moved = od.transform.transform_points(vertices, motion)
    matrix, aligned, cost = od.registration.icp_point_to_plane(source, moved, faces)
    error = od.transform.matrix_to_numpy(matrix) - od.transform.matrix_to_numpy(motion)
    print(bool(np.abs(error).max() < 1e-3))  # True
    print(f"{cost:.6f}")  # 0.000000
    ```
    """
    require_same_device(
        a=a,
        target_vertices=target_vertices,
        target_faces=target_faces,
        target_normals=target_normals,
        initial=initial,
        target_index=target_index,
        target_face_normals=target_face_normals,
    )
    device = a.device
    n = a.size
    is_mesh = _is_mesh_target(target_faces)
    if robust_kernel not in _ROBUST_KINDS:
        raise ValueError(
            f"robust_kernel must be one of {list(_ROBUST_KINDS)}, got {robust_kernel!r}"
        )
    kind = _ROBUST_KINDS[robust_kernel]
    if max_distance_factor is not None and max_distance is not None:
        raise ValueError(
            "icp_point_to_plane takes max_distance or max_distance_factor, not both: both set "
            "the distance beyond which a correspondence is rejected."
        )
    if max_distance_factor is not None and not max_distance_factor > 0.0:
        raise ValueError(f"max_distance_factor must be positive, got {max_distance_factor}.")

    if not is_mesh and target_normals is None:
        raise ValueError(
            "icp_point_to_plane requires target_normals for a point-cloud target "
            "(target_faces is None)."
        )
    if not is_mesh and target_normals is not None and target_normals.size != target_vertices.size:
        # ``target_normals`` feeds ``accumulate_point_to_plane`` below, indexed by a nearest-vertex
        # id that ranges over ``target_vertices``; a shorter buffer is an out-of-bounds read on
        # both devices, not merely a wrong answer.
        raise ValueError(
            "target_normals must have the same length as target_vertices, got "
            f"{target_normals.size} and {target_vertices.size}."
        )

    if n == 0 or target_vertices.size == 0:
        return _identity_mat44(device), _launch.clone(a), math.inf

    # ``current`` is the moving source. Every search writes it, the first from ``a`` and the seed.
    initial_matrix = _resolve_initial(initial, device)
    current = _launch.empty(n, dtype=wp.vec3, device=device)

    if target_index is None and target_faces is not None and is_mesh:
        # The step is fitted to the matched face's plane, so which of several equally near faces is
        # named shows in it: Warp's, as with a mesh handed in. It aliases the caller's buffers.
        target_index = wp.Mesh(points=target_vertices, indices=target_faces)
    target = _resolve_icp_target(
        target_vertices, target_faces, "icp_point_to_plane", target_index, (n, max_iterations)
    )
    face_normals: wp.array[wp.vec3] | None = None
    if is_mesh and target_face_normals is not None:
        face_normals = target_face_normals
    elif is_mesh:
        assert target_faces is not None
        face_normals, _ = od.triangles.face_normals_and_areas(target_vertices, target_faces)

    max_d = max_distance if max_distance is not None else math.inf
    scale_value = robust_scale

    # All buffers are allocated once and the loop rewrites them in place: the step is applied to
    # ``current`` by the next correspondence search, the solve composes into ``total`` and zeroes
    # the moments it has just read. ``total`` is ``_resolve_initial``'s own copy, so composing into
    # it never touches a caller's array. ``acc`` is the normal equations, the two scalars and the
    # previous kept cost in one buffer (``kernel_registration.ICP_ACC_SIZE``), one such row per
    # block added in a fixed order into the leading slots, so every round repeats bit for bit on
    # CUDA; ``state`` the shared round and condition slots. After it comes the integer ticket that
    # elects the accumulation's last block to close the round under the atomic commit
    # (``kernel_reduce.last_atomic_block``). All of them, the step, the matches, their distances
    # and their faces are one zeroed allocation: only ``acc`` and the state words need the zeros,
    # and the rest are written before they are read.
    blocks = kernel_reduce.blocks_1d(n)
    stride = int(kernel_registration.ICP_ACC_SIZE)
    total = initial_matrix
    acc, state, ticket, step, closest, distance, triangle_id = _launch.carve_typed(
        (
            (wp.float32, _launch.block_partials_size(blocks, stride)),
            (wp.int32, kernel_array.LOOP_STATE_SIZE),
            (wp.int32, 1),
            (wp.mat44, 1),
            (wp.vec3, n),
            (wp.float32, n),
            (wp.int32, n),
        ),
        device,
        zeroed=True,
    )

    # The correspondence step is one launch: the step applied to each point, and its match on the
    # target -- the closest point on a mesh, or the nearest vertex of a cloud through the hoisted
    # collapsed-triangle mesh (``kernel_registration.icp_match``). The target normal is read by
    # the accumulation at the match's index, from the face normals of a mesh or the per-vertex
    # normals of a cloud, so an iteration is two launches: search, and the accumulation whose last
    # block closes the round. The first search moves ``a`` by the seed, bit for bit what
    # ``_apply_transform`` writes.
    #
    # Measure this kind of change with ``threshold=-inf``, or the reading is fiction: with the
    # convergence break live the two arms stop at *different* iterations.
    normal_table = target_normals if target.is_cloud else face_normals
    assert normal_table is not None
    lanes = _launch.walk_lanes(n, device)
    search_target = [target.id, target.tree, target_vertices]
    search_options = [
        target.is_cloud,
        wp.float32(target.query_max),
        _icp_order(a, target_vertices, not target.is_cloud),
    ]
    search_outputs = [current, closest, distance, triangle_id]

    def search(stepped: bool) -> None:
        source, source_step = (current, step) if stepped else (a, total)
        _launch.launch(
            kernel_registration.point_to_plane_correspondence_pass,
            dim=n * lanes,
            inputs=[*search_target, source, source_step, *search_options, wp.int32(lanes)],
            outputs=search_outputs,
            device=device,
        )

    round_inputs = [wp.float32(damping), wp.float64(threshold), wp.int32(max_iterations)]
    no_matrix = _zero_length(wp.mat44, device)
    no_state = _zero_length(wp.int32, device)
    # ``max_distance_factor`` on CUDA: each round's median is selected on the device into
    # ``select_state`` and scaled into ``gate_value``, which the accumulation reads in place of
    # ``max_d``, so the gated rounds record and replay like the others. The CPU device reads the
    # median back (its rounds are issued from the host below).
    device_gate = max_distance_factor is not None and wp.get_device(device).is_cuda
    gate_value = _zero_length(wp.float32, device)
    select_scratch = None
    median_rank, median_fraction = 0, 0.0
    if device_gate:
        gate_value = _launch.empty(1, dtype=wp.float32, device=device)
        select_scratch = radix_select_scratch(device)
        middle = 0.5 * (n - 1)
        median_rank = math.floor(middle)
        median_fraction = middle - median_rank

    def accumulate(close: bool) -> None:
        # ``close``: the launch's last block also closes the round
        # (``kernel_registration.close_point_to_plane_round``); otherwise it only sums.
        round_outputs = [total, step, state, ticket] if close else [no_matrix] * 2 + [no_state] * 2
        _launch.launch_tiled(
            kernel_registration.accumulate_point_to_plane,
            dim=blocks,
            inputs=[
                current,
                closest,
                normal_table,
                distance,
                triangle_id,
                wp.float32(max_d),
                gate_value,
                wp.int32(kind),
                wp.float32(scale_value if scale_value is not None else 0.0),
                stride,
                blocks,
                *round_inputs,
            ],
            outputs=[acc, *round_outputs],
            block_dim=TILE_1D,
            device=device,
        )

    def gate() -> None:
        # ``max_distance_factor``'s gate for the correspondences the last search wrote: the
        # factor times their median distance, on CUDA into ``gate_value`` (``median_gate``), on
        # the CPU read back into the launch argument.
        nonlocal max_d
        if max_distance_factor is None:
            return
        if select_scratch is None:
            max_d = max_distance_factor * od.reduce.median(distance)
            return
        state = select_scratch[0]
        _launch.zero_(state)
        launch_radix_select(distance, median_rank, median_fraction != 0.0, *select_scratch)
        _launch.launch(
            kernel_registration.median_gate,
            dim=1,
            inputs=[
                state,
                wp.int32(1 if median_fraction != 0.0 else 0),
                wp.float64(median_fraction),
                wp.float64(max_distance_factor),
            ],
            outputs=[gate_value],
            device=device,
        )

    def resolve_scale() -> None:
        # It reads the residuals back, so it runs before any recorded round.
        nonlocal scale_value, max_d
        if kind == 0 or scale_value is not None:
            return
        if device_gate:
            # Readback: the first round's gate, which the scale's residuals are gated at.
            max_d = float(read_scalar(gate_value, 0))
        scale_value = _robust_scale_from_residuals(
            current, closest, normal_table, distance, triangle_id, max_d, kind
        )

    def iterate() -> None:
        search(True)
        gate()
        accumulate(close=True)

    # --- iteration 0, issued from the host: it may need the robust scale, a host reduction ---
    # The weight sum it tests is over the correspondences that survive the ``max_distance`` gate,
    # so it is zero when that gate rejected every one -- without the test, every accumulator stays
    # zero, the damped 6x6 solve returns a zero step, and the loop reports ``cost=0.0``,
    # indistinguishable from a perfect fit, instead of stopping with the last real cost (or
    # ``math.inf`` if nothing ever matched). It is equally zero when a Tukey kernel drove every
    # in-range correspondence's own robust weight to exactly zero (``|residual| >= scale``,
    # reachable through an explicit ``robust_scale`` too tight for the residual distribution, or an
    # earlier iteration's step overshooting far past what a first-iteration-derived scale
    # anticipated): reproduced with ``robust_kernel="tukey", robust_scale=1e-9``, which otherwise
    # returned the identity transform with ``cost=0.0`` on a cloud still offset by (1.0, 0.5, -0.3)
    # from its target.
    stepped = False
    if max_iterations > 0 and max_distance_factor is not None and not device_gate:
        # On the CPU the gate moves with every round's median, a readback, so the rounds are
        # issued from the host. Each first reads the condition its predecessor's close
        # wrote, the only way the host learns of a stop, and a weightless first round returns the
        # seed's answer, as the recorded path's read below does.
        search(False)
        gate()
        resolve_scale()
        accumulate(close=True)
        # Readback: did the first round keep a step (see the weightless stop above).
        if int(read_scalar(state, int(kernel_array.LOOP_ROUND))) == 0:
            return total, current, math.inf
        for _ in range(max_iterations - 1):
            # Readback: the host-issued loop's stop, which the device decided.
            if int(read_scalar(state, int(kernel_array.LOOP_CONDITION))) == 0:
                break
            search(True)
            gate()
            accumulate(close=True)
        stepped = True
    elif max_iterations > 0:
        search(False)
        gate()
        resolve_scale()
        accumulate(close=True)
        # --- iterations 1.., one recorded body replayed on the device with no readback ---
        # Round 0's close seeded the condition; the body is a fixed two-launch sequence over
        # buffers it rewrites in place, so it records once per call. Recording costs about what
        # issuing a round does even when the condition is already clear, so a one-iteration call,
        # which the host knows cannot run a second, skips it.
        #
        # A first round that was weightless -- the only way round 0 can stop the loop -- makes
        # both the recording and the closing pass below pure cost, and only a distance gate or
        # Tukey's redescending weights can zero every weight (``"none"`` and Huber weights are
        # positive). So those two configurations read the round counter, which a weightless round
        # does not advance, and return the seed's answer; the others never pay the read.
        replay = None
        if max_iterations > 1 and wp.get_device(device).is_cpu:
            # The CPU device runs a launch's threads and blocks one after another: every later
            # round in one launch (``icp_point_to_plane_rounds_serial``).
            def rounds_serial() -> None:
                _launch.launch_tiled(
                    kernel_registration.icp_point_to_plane_rounds_serial,
                    dim=[1],
                    inputs=[
                        blocks,
                        *search_target,
                        *search_options,
                        normal_table,
                        wp.float32(max_d),
                        wp.int32(kind),
                        wp.float32(scale_value if scale_value is not None else 0.0),
                        stride,
                        *round_inputs,
                        current,
                        closest,
                        distance,
                        triangle_id,
                        acc,
                        total,
                        step,
                        state,
                        ticket,
                    ],
                    block_dim=1,
                    device=device,
                )

            replay = rounds_serial
        elif max_iterations > 1:
            # Recorded rather than issued from the host: see the decline at ``icp``'s loop.
            replay = record_device_loop(
                device, odt.as_dense(state[kernel_array.LOOP_CONDITION_VIEW]), iterate
            )
        if (max_distance is not None or device_gate or kind == _ROBUST_KINDS["tukey"]) and int(
            read_scalar(state, int(kernel_array.LOOP_ROUND))
        ) == 0:
            return total, current, math.inf
        if replay is not None:
            replay()
        stepped = True

    # ``cost`` is the objective of the transform returned, not of the pose the last step was solved
    # from: one more correspondence pass at the returned pose -- which is also where the last step
    # is applied -- and one more accumulation over it, into the accumulators the last round zeroed.
    # With no iteration run it scores the seed. After a weightless stop the step is the identity
    # (``close_point_to_plane_round``), so this pass finds the same correspondences, sums zero
    # weight again and reports ``inf`` -- the stop costs no readback of its own.
    search(stepped)
    gate()
    resolve_scale()
    accumulate(close=False)
    cost, weight_sum = read_values(acc, int(kernel_registration.ICP_COST), 2)
    if float(weight_sum) <= 0.0:
        return total, current, math.inf
    return total, current, float(cost)


def _robust_scale_from_residuals(
    current: wp.array[wp.vec3],
    closest: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    distance: wp.array[wp.float32],
    triangle_id: wp.array[wp.int32],
    max_distance: float,
    kind: int,
) -> float:
    """
    Robust scale (Huber/Tukey) from the MAD of the current point-to-plane residuals.

    ``normals`` is the target's normal table -- per face or per vertex -- read at each
    correspondence's index.

    Both medians are taken on the device off one sort of the in-range residuals
    (``kernel_registration.robust_residual_keys``, ``robust_sigma``), so the whole estimate is one
    readback of the in-range count and ``1.4826 * MAD``. A zero MAD falls back to the standard
    deviation, on the host path the medians used to take too, since its means must sum the
    in-range residuals in their original order.
    """
    device = current.device
    n = current.size
    # Radix-sort buffers, keys and a payload the sort needs and nobody reads, both ``2n`` long,
    # and the statistics, in one allocation.
    keys, payload, stats = _launch.carve_typed(
        ((wp.float32, 2 * n), (wp.int32, 2 * n), (wp.float64, kernel_registration.MAD_STATS_SIZE)),
        device,
    )
    _launch.launch(
        kernel_registration.robust_residual_keys,
        dim=n,
        inputs=[current, closest, normals, triangle_id, distance, wp.float32(max_distance)],
        outputs=[keys],
        device=device,
    )
    _launch.radix_sort_pairs(keys, payload, n)
    _launch.launch(
        kernel_registration.robust_sigma,
        dim=1,
        inputs=[keys, wp.int32(n)],
        outputs=[stats],
        device=device,
    )
    # The estimate's one readback: the in-range count and the scale.
    stats_values = read_values(stats, 0, kernel_registration.MAD_STATS_SIZE)
    if int(stats_values[int(kernel_registration.MAD_STATS_COUNT)]) == 0:
        return 0.0
    sigma = float(stats_values[int(kernel_registration.MAD_STATS_VALUE)])
    if sigma <= 0.0:
        # ``sqrt(mean((r - mean(r))^2))`` over the in-range residuals, in their original order:
        # ``(sum, count, squared deviation)`` in two folds that form the residuals where they are
        # summed -- no residual table, compaction or intermediate readback. One three-slot row per
        # block, its pass's columns added in a fixed order by the pass itself.
        blocks = kernel_reduce.blocks_1d(n)
        sums, _ = _launch.block_partials(blocks, 3, wp.float64, device)
        for centered in (0, 1):
            _launch.launch_tiled(
                kernel_registration.residual_moment,
                dim=[blocks],
                inputs=[
                    current,
                    closest,
                    normals,
                    triangle_id,
                    distance,
                    wp.float32(max_distance),
                    centered,
                    3,
                ],
                outputs=[sums],
                block_dim=TILE_1D,
                device=device,
            )
        # The fallback's one readback: the deviation is the returned scale.
        _, count, squares = read_values(sums, 0, 3)
        sigma = math.sqrt(squares / count)
    if sigma <= 0.0:
        return 0.0
    # 95% asymptotic efficiency tuning constants.
    return 1.345 * sigma if kind == 1 else 4.685 * sigma


# The identity as host data a ``(1,)`` ``wp.mat44`` upload takes as it is.
_IDENTITY_MAT44_NP = np.eye(4, dtype=np.float32).reshape(1, 4, 4)


def _identity_mat44(device: wp.DeviceLike) -> wp.array[wp.mat44]:
    """
    Return a ``(1,)`` array holding the 4x4 identity transform.

    An upload, the cheapest way to make one ``wp.mat44`` (the decline beside
    ``kernel_registration.fit_transform_and_accumulate_cost_block``).
    """
    return _launch.array(_IDENTITY_MAT44_NP, dtype=wp.mat44, device=device)


def _apply_transform(
    points: wp.array[wp.vec3], matrix: wp.array[wp.mat44], out_points: wp.array[wp.vec3]
) -> None:
    """Write ``matrix[0]`` applied to every point of ``points`` into ``out_points``."""
    _launch.launch(
        kernel_transform.apply_transform_mat44,
        dim=points.size,
        inputs=[points, matrix, out_points],
        device=points.device,
    )


def _resolve_initial(
    initial: wp.array[wp.mat44] | wp.mat44 | None, device: wp.DeviceLike
) -> wp.array[wp.mat44]:
    """Normalize ``initial`` to a ``(1,)`` ``wp.mat44`` device array."""
    if initial is None:
        return _identity_mat44(device)
    if isinstance(initial, wp.array):
        return _launch.clone(initial)
    # A ``wp.mat44`` is a ctypes array, so NumPy views its 16 floats in place (its stub does not
    # declare the buffer protocol, hence the cast); a one-element list of it would make NumPy walk
    # the matrix row by row.
    host = np.frombuffer(cast("bytes", initial), dtype=np.float32).reshape(1, 4, 4)
    return _launch.array(host, dtype=wp.mat44, device=device)


class _IcpTarget(NamedTuple):
    """The search state of an ICP target, the same through every round."""

    id: wp.uint64
    """The mesh's or the point tree's id; null for a mesh searched by ``tree`` alone."""
    tree: wp.array[wp.vec4] | None
    """[`searched_mesh`][ordito._common.searched_mesh]'s tree of a mesh target."""
    query_max: float
    """The search radius of a mesh target."""
    is_cloud: bool
    """Whether the search is for the nearest vertex and not the closest point of a face."""
    held: wp.Mesh | wp.Bvh | None
    """What ``id`` names, kept alive."""


def _resolve_icp_target(
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32] | None,
    caller: str,
    target_index: wp.Mesh | wp.Bvh | None,
    searches: tuple[int, int],
) -> _IcpTarget:
    """
    Build the loop-invariant search state for whichever target kind was supplied.

    Parameters
    ----------
    target_vertices
        ``(m,)`` target positions.
    target_faces
        Flat triangle index buffer, or ``None`` / empty for a point-cloud target.
    caller
        Calling function's name, for ``require_nonempty_mesh``'s error message.
    target_index
        The caller's prebuilt search structure, used in place of a new one when given.
    searches
        Points a round searches from, and rounds at most.

    Returns
    -------
    _IcpTarget
        The faces' tree for a mesh target, the point tree of
        [`_target_tree`][ordito.registration._target_tree] for a point cloud.

    Raises
    ------
    TypeError
        If ``target_index`` is not the structure the target kind needs: the kernels read its id as
        that structure, so a wrong one would be read as garbage rather than fail.
    """
    if not _is_mesh_target(target_faces):
        if target_index is not None and not isinstance(target_index, wp.Bvh):
            raise TypeError(
                f"{caller}: target_index must be a wp.Bvh over target_vertices for a point-cloud "
                f"target, got {type(target_index).__name__}"
            )
        cloud = target_index if target_index is not None else _target_tree(target_vertices)
        return _IcpTarget(wp.uint64(cloud.id), None, 0.0, True, cloud)

    assert target_faces is not None
    require_nonempty_mesh(target_faces, caller)
    if target_index is not None and not isinstance(target_index, wp.Mesh):
        raise TypeError(
            f"{caller}: target_index must be a wp.Mesh over the target for a mesh target, got "
            f"{type(target_index).__name__}"
        )
    mesh, tree = searched_mesh(target_vertices, target_faces, target_index, *searches)
    # An unbounded closest-point query: the correspondence gate is ``max_distance``, applied to
    # the distance the query returns, so the query itself needs no radius.
    return _IcpTarget(mesh_id(mesh), tree, math.inf, False, mesh)


def _target_tree(target_vertices: wp.array[wp.vec3]) -> wp.Bvh:
    """
    Precompute the nearest-vertex search structure for a point-cloud target.

    Only the *source* moves between ICP iterations, so the target's tree is loop-invariant, and
    hoisting it turns each iteration's correspondence step into a single launch with no host
    synchronisation at all. The search is a nearest-point descent rather than a radius-deepening
    walk: the source sits off the target until the fit converges, and a walk pays for that
    distance where the descent does not -- and it needs neither the bounding box nor the density
    estimate the walk seeds from. One point a leaf, as ``query_nearest`` builds for the same
    search.
    """
    return od.neighbors.bvh_from_points(target_vertices, leaf_size=1)


def _is_mesh_target(target_faces: wp.array[wp.int32] | None) -> bool:
    return target_faces is not None and target_faces.size // 3 > 0
