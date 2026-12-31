"""
Discrete Laplacians on a triangle mesh, and the intrinsic repairs that keep them well-behaved.

Every Laplacian this package builds lives here: the cotangent (stiffness) operator and its
vector-valued sibling, the combinatorial and row-normalized 1-ring operators, and the lumped mass
matrix that pairs with them.

The cotangent operator needs only *edge lengths*, not vertex positions — which is what makes it
repairable without moving anything. A sliver triangle produces a huge cotangent weight and solves
that are ill-conditioned; a *degenerate* one, whose three edge lengths fail the triangle inequality
outright (common after ``float32`` rounding, decimation, or a boolean), has no finite weight at all.
The assembly refuses to divide by such a face's zero area, so it contributes nothing — the operator
stays finite, but that face's edge couplings are simply **missing** from it, which is a wrong
operator rather than an unusable one.

[`mollify_intrinsic`][ordito.laplacian.mollify_intrinsic] (Sharp & Crane 2020) fixes both by adding
one global constant to every edge length — the smallest that restores the triangle inequality with a
margin. The perturbation is slight and uniform, which beats the alternatives: the operator stays
symmetric, no vertex moves, no connectivity changes, and a mesh that is already fine gets
``delta = 0`` and is untouched. Mollification makes the weights *finite*;
[`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay] (in
[`ordito.remesh`][ordito.remesh], beside the extrinsic flipper) makes them *non-negative*.
[`robust_laplacian`][ordito.laplacian.robust_laplacian] combines them.

The **higher-order** operators assembled *from* these -- the integrated k-harmonic form, the two
Hessian smoothness energies, the edge-based Crouzeix-Raviart pair and the LSCM Hessian -- live one
module along in [`ordito.energies`][ordito.energies]. The line is first order against second: this
module builds the operators, that one builds the quadratic forms a solver minimizes. A reader
arriving from libigl, where ``cotmatrix`` and ``crouzeix_raviart_cotmatrix`` sit together, wants
[`crouzeix_raviart_cotmatrix`][ordito.energies.crouzeix_raviart_cotmatrix].
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, Literal, NamedTuple, cast, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    csr_by_rows,
    read_scalar,
    read_values,
    require_indices_below,
    require_same_device,
    sort_row_keys,
)
from ordito.config import is_deterministic
from ordito.constants import TILE_1D, TOLERANCE_MOLLIFY
from ordito.edges import edges_unique, faces_to_edges
from ordito.kernels import array as kernel_array
from ordito.kernels import laplacian as kernel_laplacian
from ordito.kernels import predicates as kernel_predicates
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels import triangles as kernel_triangles
from ordito.kernels.algorithms import corner_rings as kernel_corner_rings
from ordito.tangent_space import halfedge_transport_angles

# Face count from which a mesh operator's pattern is built from undirected keys, each row's lower
# half ordered in place, rather than from one sort of directed keys (``_mesh_operator_pattern``), on
# CUDA and on the CPU. Both give the identical matrix; the undirected build sorts half the keys in
# less memory, for five more launches and a readback. Measured on ``cotmatrix``, undirected against
# directed: CUDA 1.25x at 82 k and 164 k faces, 0.8x at 328 k, 0.5x from 871 k on; CPU 1.5x at 320,
# 0.9x at 5 k, 0.65x at 69 k.
_UNDIRECTED_PATTERN_FROM_FACES = 250_000
_UNDIRECTED_PATTERN_FROM_FACES_CPU = 4_000

# Faces from which an operator given no pattern is built with no keys at all on CUDA
# (``_operator_from_corner_rings``). New/old of ``cotmatrix`` / ``laplacian`` /
# ``graph_laplacian`` / ``face_weighted_laplacian``: 0.80 / 1.01 / 0.83 / 0.76 at 82 k faces, 0.54 /
# 0.78 / 0.51 / 0.50 at 328 k, 0.56 / 0.83 / 0.61 / 0.54 on ``dragon``, 0.33 / 0.43 / 0.34 / 0.29 on
# ``lucy``. Below, 0.84 to 1.04, which is not worth the one readback. A pattern alone
# (``_pattern_from_corner_rings``): 0.80, 0.60, 0.81, 0.49, and 0.75 to 1.0 where it is read.
_CORNER_RINGS_FROM_FACES = 1 << 16

# Corners past which the rings leave the L2 cache. The directed umbrella of a mesh in no index order
# is then the keys', which stream where the rings chase: 2.5x on a scrambled ``lucy``. The other
# operators, twice its keys, are the rings' on it too (0.71-0.83x).
_RINGS_IN_CACHE = 1 << 23

# Corners past which a mesh whose average vertex has a long ring (``RING_CORNERS``: the face
# covers of ``heat.PointCloudHeatSolver``, 18 and 36 corners a vertex) is the keys': its rows
# scan their corners once an entry. A cover's two patterns, rings against keys: 0.22 / 0.29 and
# 0.36 / 0.69 ms at 0.7 M and 1.5 M corners, 0.61 / 0.49 and 1.67 / 1.43 ms at 2.9 M and 5.9 M.
_LONG_RINGS_CORNERS = 1 << 21


def face_gradients(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    values: wp.array[wp.float64],
    *,
    face_normals: wp.array[wp.vec3] | None = None,
    face_areas: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3d]:
    """
    Gradient of a per-vertex scalar field inside each face, as a vector in that face's plane.

    The piecewise-linear gradient is constant per triangle:
    ``grad = 1/(2A) * sum_k values[k] * (n x e_k)``, with ``e_k`` the counter-clockwise edge
    opposite corner ``k``. It satisfies ``dot(grad, e) == values[end] - values[start]`` for every
    edge of the face, which is the property that makes it the discrete gradient rather than a finite
    difference.

    Accumulated in ``float64`` and returned as ``wp.vec3d``: the fields this serves decay
    exponentially (diffused heat, geodesic distance), and a ``float32`` sum of the three cross
    products loses the far field. A degenerate face gets the zero vector rather than a division by
    its zero area.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    values
        ``(n_vertices,)`` scalar field.
    face_normals, face_areas
        ``(n_faces,)`` precomputed per-face unit normals and areas, as returned by
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]. Recomputed when
        either is ``None``.

    Returns
    -------
    wp.array[wp.vec3d]
        ``(n_faces,)`` gradient vectors on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``values``, ``face_normals`` and ``face_areas`` are not all on
        one device.

    Notes
    -----
    ``igl.grad(V, F)`` is the same operator in *matrix* form, a sparse ``(3 * n_faces, n_vertices)``
    map whose product with the field stacks the gradients as ``[all x; all y; all z]``. ordito
    returns the applied result instead of the matrix, because that is what every in-repo consumer
    wants -- the heat method takes the normalized gradient face by face and never needs the operator
    itself. ``tests/test_laplacian.py`` compares the two through that product.

    See Also
    --------
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]
    ``igl.grad``

    Examples
    --------
    The field ``u = x`` on a flat grid has the gradient ``(1, 0, 0)`` in every face:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    x = wp.array(vertices.numpy()[:, 0], dtype=wp.float64)
    gradients = od.laplacian.face_gradients(vertices, faces, x)
    print(gradients.shape)  # (32,)
    print(np.allclose(gradients.numpy(), [1.0, 0.0, 0.0]))  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        values=values,
        face_normals=face_normals,
        face_areas=face_areas,
    )
    device = vertices.device
    n_faces = faces.size // 3
    gradients = _launch.empty(n_faces, dtype=wp.vec3d, device=device)
    if n_faces == 0:
        return gradients

    if face_normals is None or face_areas is None:
        # The normals and areas are formed in the gradient's own thread, so no table is written.
        _launch.launch(
            kernel_triangles.face_gradients_from_positions,
            dim=n_faces,
            inputs=[vertices, faces, values, gradients],
            device=device,
        )
        return gradients
    _launch.launch(
        kernel_triangles.face_gradients,
        dim=n_faces,
        inputs=[vertices, faces, face_normals, face_areas, values, gradients],
        device=device,
    )
    return gradients


@overload
def cotmatrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type[wp.float32] = wp.float32,
    *,
    nonnegative_weights: bool = False,
) -> odt.Array2dFloat32: ...
@overload
def cotmatrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type[wp.float64],
    *,
    nonnegative_weights: bool = False,
) -> odt.Array2dFloat64: ...
def cotmatrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type = wp.float32,
    *,
    nonnegative_weights: bool = False,
) -> odt.Array2dFloat:
    """
    Per-triangle half-cotangent weights.

    For each triangle face, column ``e`` stores ``1/2 * cot(angle at vertex e)`` for the
    edge opposite that vertex. Columns follow igl edge order: opposite vertices 0, 1, 2.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar type of the returned weights: ``wp.float32`` (default) or ``wp.float64``. The weights
        are computed in float32 (the vertex precision) and cast to ``dtype`` on write; request
        ``wp.float64`` to feed a native float64 [`cotmatrix`][ordito.laplacian.cotmatrix] build.
    nonnegative_weights
        Clamp each negative weight -- an obtuse angle's -- to zero. The operator assembled from
        clamped weights has no positive off-diagonal entry, so each free vertex of a harmonic map
        built on it is a convex combination of its neighbors (see
        [`harmonic`][ordito.parametrization.harmonic]).

    Returns
    -------
    odt.Array2dFloat
        ``(n_faces, 3)`` weights on ``faces.device``. Empty ``(0, 3)`` when ``n_faces == 0``.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`cotmatrix_entries_intrinsic`][ordito.laplacian.cotmatrix_entries_intrinsic]
    [`cotmatrix`][ordito.laplacian.cotmatrix]

    Notes
    -----
    Matches ``igl::cotmatrix_entries``, column order included; ``nonnegative_weights=True`` is its
    output with negative entries set to zero.

    Examples
    --------
    A unit square split into two right isosceles triangles: the right angle's weight is
    ``cot(90°) / 2 = 0`` and each 45° angle's ``cot(45°) / 2 = 0.5``:

    ```python
    import ordito as od

    vertices, faces = od.creation.grid(count=(2, 2))
    weights = od.laplacian.cotmatrix_entries(vertices, faces)
    print(weights.shape)  # (2, 3)
    print(weights.numpy().round(4).tolist())  # [[0.5, 0.0, 0.5], [0.5, 0.5, 0.0]]
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    n_faces = faces.size // 3
    device = faces.device
    if n_faces == 0:
        return odt.empty_2d((0, 3), dtype, device=device)

    out_cot = odt.empty_2d((n_faces, 3), dtype, device=device)
    _launch.launch(
        kernel_laplacian.COTMATRIX_ENTRIES[dtype],
        dim=n_faces,
        inputs=[vertices, faces, wp.int32(nonnegative_weights), out_cot],
        device=device,
    )
    return odt.as_array2d(out_cot, dtype)


@overload
def cotmatrix_entries_intrinsic(
    edge_lengths: odt.Array2dFloat32, dtype: type[wp.float32] = wp.float32
) -> odt.Array2dFloat32: ...
@overload
def cotmatrix_entries_intrinsic(
    edge_lengths: odt.Array2dFloat32, dtype: type[wp.float64]
) -> odt.Array2dFloat64: ...
def cotmatrix_entries_intrinsic(
    edge_lengths: odt.Array2dFloat32, dtype: type = wp.float32
) -> odt.Array2dFloat:
    """
    Per-triangle half-cotangent weights from edge lengths.

    (``igl::cotmatrix_entries`` intrinsic overload).

    Each row gives the three edge lengths opposite vertices 0, 1, and 2 of the corresponding
    triangle.

    Parameters
    ----------
    edge_lengths
        ``(n_faces, 3)`` edge lengths on the target device.
    dtype
        Scalar type of the returned weights: ``wp.float32`` (default) or ``wp.float64``.

    Returns
    -------
    odt.Array2dFloat
        ``(n_faces, 3)`` weights on ``edge_lengths.device``. Empty ``(0, 3)`` when ``n_faces == 0``.

    Raises
    ------
    TypeError
        If ``edge_lengths`` is not rank 2 or not ``wp.float32``.

    See Also
    --------
    [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]
    [`cotmatrix`][ordito.laplacian.cotmatrix]

    Examples
    --------
    An equilateral triangle weighs every edge ``cot(60°) / 2``; the 3-4-5 right triangle gives its
    hypotenuse, opposite the right angle, no weight:

    ```python
    import warp as wp

    import ordito as od

    lengths = wp.array([[1.0, 1.0, 1.0], [5.0, 4.0, 3.0]], dtype=wp.float32)
    weights = od.laplacian.cotmatrix_entries_intrinsic(lengths)
    print(weights.numpy()[0].round(4))  # [0.2887 0.2887 0.2887]
    print(weights.numpy()[1].round(4))  # [0.     0.375  0.6667]
    ```
    """
    odt.ensure_ndim(edge_lengths, 2, dtype=wp.float32)
    n_faces = int(edge_lengths.shape[0])
    device = edge_lengths.device
    if n_faces == 0:
        return odt.empty_2d((0, 3), dtype, device=device)

    out_cot = odt.empty_2d((n_faces, 3), dtype, device=device)
    _launch.launch(
        kernel_laplacian.COTMATRIX_ENTRIES_INTRINSIC[dtype],
        dim=n_faces,
        inputs=[edge_lengths, out_cot],
        device=device,
    )
    return odt.as_array2d(out_cot, dtype)


@overload
def cotmatrix(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: odt.Array2dFloat | None = None,
    dtype: type[wp.float32] = wp.float32,
    *,
    pattern: MeshOperatorPattern | None = None,
    nonnegative_weights: bool = False,
) -> odt.BsrMatrix[wp.float32]: ...
@overload
def cotmatrix(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: odt.Array2dFloat | None,
    dtype: type[wp.float64],
    *,
    pattern: MeshOperatorPattern | None = None,
    nonnegative_weights: bool = False,
) -> odt.BsrMatrix[wp.float64]: ...
@overload
def cotmatrix(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: odt.Array2dFloat | None = None,
    *,
    dtype: type[wp.float64],
    pattern: MeshOperatorPattern | None = None,
    nonnegative_weights: bool = False,
) -> odt.BsrMatrix[wp.float64]: ...
def cotmatrix(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: odt.Array2dFloat | None = None,
    dtype: type = wp.float32,
    *,
    pattern: MeshOperatorPattern | None = None,
    nonnegative_weights: bool = False,
) -> odt.BsrMatrix[wp.float32] | odt.BsrMatrix[wp.float64]:
    """
    Cotangent stiffness matrix of the mesh: the discrete Laplace-Beltrami operator.

    Builds the sparse ``(n_vertices, n_vertices)`` matrix from triangle geometry. Diagonal
    entries are **negative** (each row sums to zero); ``-L`` is positive semi-definite on
    closed meshes.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    cot_entries
        ``(n_faces, 3)`` precomputed weights from
        [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]. When ``None``, entries are
        computed from ``vertices`` and ``faces`` in ``dtype``. May be ``float32`` or ``float64``
        regardless of ``dtype``: the assembly kernel casts them to the matrix precision. Must have
        ``shape[0] == n_faces``.
    dtype
        Scalar block type of the assembled matrix: ``wp.float32`` (default) or ``wp.float64``. Use
        ``wp.float64`` when the matrix feeds an ill-conditioned solve (e.g. the biharmonic operator
        in [`harmonic`][ordito.parametrization.harmonic]); the entries are always assembled in
        the requested precision, in one build.
    pattern
        Optional sparsity from [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern]
        (``operator="cotmatrix"``) built on these same ``faces``. Only the values are then
        computed; the returned matrix shares the pattern's ``offsets`` and ``columns``.
    nonnegative_weights
        Assemble from the weights clamped at zero
        ([`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]'s ``nonnegative_weights``),
        so every off-diagonal entry is ``>= 0`` and each row still sums to zero. Only for weights
        computed here, not for ``cot_entries``.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` square cotangent matrix in 1x1-block BSR form on
        ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``cot_entries`` and ``pattern`` are not all on one device.
    ValueError
        If ``cot_entries`` is given and its row count does not match ``faces``' triangle count, if
        it is given with ``nonnegative_weights=True`` (clamp the entries when computing them
        instead), or if ``pattern`` was built for another operator or vertex count.

    See Also
    --------
    [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]
    [`crouzeix_raviart_cotmatrix`][ordito.energies.crouzeix_raviart_cotmatrix]
        The nonconforming-FEM sibling, with the degrees of freedom on edge midpoints instead of
        vertices. libigl keeps the two together; here it lives in
        [`ordito.energies`][ordito.energies] with the operators it is assembled for.
    [`mass_matrix`][ordito.laplacian.mass_matrix]
    [`edges_to_csr`][ordito.graph.edges_to_csr]

    Notes
    -----
    Matches ``igl::cotmatrix``, sign convention included; asserted in ``tests/test_laplacian.py``.

    Examples
    --------
    Every row sums to zero, so constants are in the kernel; on a flat grid the operator also
    annihilates a linear function at every interior vertex (linear precision):

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    L = od.laplacian.cotmatrix(vertices, faces)
    print(L.shape)  # (162, 162)
    ones = wp.full(L.shape[0], 1.0, dtype=wp.float32)
    print(np.abs((L @ ones).numpy()).max() < 1e-5)  # True

    vertices, faces = od.creation.grid(count=(5, 5))
    L = od.laplacian.cotmatrix(vertices, faces)
    x = wp.array(vertices.numpy()[:, 0], dtype=wp.float32)
    interior = (L @ x).numpy().reshape(5, 5)[1:-1, 1:-1]
    print(np.abs(interior).max() < 1e-6)  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        cot_entries=cot_entries,
        pattern=None if pattern is None else pattern.offsets,
    )
    n_vertices = vertices.size
    n_faces = faces.size // 3
    device = vertices.device
    _check_pattern(pattern, "cotmatrix", n_vertices)

    if nonnegative_weights and cot_entries is not None:
        raise ValueError(
            "cotmatrix: nonnegative_weights clamps the weights it computes; pass cot_entries from "
            "cotmatrix_entries(..., nonnegative_weights=True) instead"
        )
    if n_faces == 0:
        return od.array.empty_square_bsr(n_vertices, dtype, device)

    if nonnegative_weights:
        # The clamp is the entry pass's alone; the pattern's fused key pass writes signed weights.
        cot_entries = cotmatrix_entries(vertices, faces, dtype=dtype, nonnegative_weights=True)
    if cot_entries is None and pattern is None and not _corner_rings_fit(faces, n_vertices):
        cot_entries, pattern = _cotmatrix_entries_and_pattern(vertices, faces, dtype)
    elif cot_entries is None:
        cot_entries = cotmatrix_entries(vertices, faces, dtype=dtype)
    elif int(cot_entries.shape[0]) != n_faces:
        raise ValueError(
            f"cot_entries must have shape (n_faces, 3) = ({n_faces}, 3), "
            f"got {(int(cot_entries.shape[0]), int(cot_entries.shape[1]))}"
        )

    # A large mesh's rows are formed from its vertices' own corners. Otherwise the pattern comes
    # from the faces (``_mesh_operator_pattern``) with no triplets in between; one row kernel then
    # forms each off-diagonal from its contributing half-cotangents and the diagonal from the row
    # sum, casting the (float32 or float64) weights to the matrix dtype.
    if pattern is None:
        built = _cotmatrix_from_corner_rings(faces, n_vertices, cot_entries, dtype)
        if built is not None:
            return built
        pattern = _named_operator_pattern(faces, n_vertices, "cotmatrix", rings=False)
    _, _, offsets, columns, run_start, keys, count, order = pattern
    values = _launch.empty(columns.size, dtype=dtype, device=device)
    _launch.launch(
        kernel_laplacian.COTMATRIX_ROWS[cot_entries.dtype, dtype],
        dim=n_vertices,
        inputs=[offsets, columns, run_start, keys, wp.int32(count), order, cot_entries, values],
        device=device,
    )
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


def _cotmatrix_from_corner_rings(
    faces: wp.array[wp.int32], n_vertices: int, cot_entries: odt.Array2dFloat, dtype: type
) -> odt.BsrMatrix[Any] | None:
    """``_operator_from_corner_rings`` for the cotangent Laplacian of ``cot_entries``."""

    def launch_rows(
        long: bool,
        rings: tuple[wp.array[wp.int32], ...],
        outputs: tuple[wp.array[wp.int32], wp.array[Any]],
    ) -> None:
        corner_offsets, corners, offsets = rings
        table = (
            kernel_corner_rings.RING_COTMATRIX_LONG_ROWS
            if long
            else kernel_corner_rings.RING_COTMATRIX_ROWS
        )
        _launch.launch(
            table[cot_entries.dtype, dtype],
            dim=n_vertices,
            inputs=[corner_offsets, corners, faces, cot_entries, offsets],
            outputs=list(outputs),
            device=faces.device,
        )

    return _operator_from_corner_rings(
        faces, n_vertices, kernel_corner_rings.RING_COTMATRIX, dtype, launch_rows
    )


# ``robust_laplacian`` warns when rounding its ``float32`` lengths can move an operator row by more
# than this fraction of the row's scale (``kernels/laplacian.intrinsic_rounding_rows``, a bound the
# measured row error sits about 7x under). Measured 2026-10-08: <= 1e-6 on every needle-free fixture
# and on ``saddle_graded`` (whose needles' rows it puts at 5.4e-7), 2e-4 to 3.9e-4 on
# ``sphere_irregular`` / the irregular tori without the Delaunay flips (measured row error 2.4e-5 to
# 5.6e-5), 9e-6 to 2.6e-5 with them (the flips remove the needles). 1e-4 is ~1.4e-5 of real row
# error, 100x the ``float32`` floor.
_INTRINSIC_ROUNDING_LIMIT = 1e-4

# ``robust_laplacian``'s rounding check filters its rows in ``float32`` from this many faces
# (``kernels/laplacian.flag_rounding_rows``), and on CUDA walks the kept faces with this many
# threads.
_ROUNDING_FILTER_FROM_FACES = 1 << 18
_ROUNDING_LIST_WIDTH = 1 << 18


def robust_laplacian(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    epsilon: float = TOLERANCE_MOLLIFY,
    dtype: type = wp.float32,
    *,
    use_intrinsic_delaunay: bool = True,
    pattern: MeshOperatorPattern | None = None,
    mates: wp.array[wp.int32] | None = None,
) -> odt.BsrMatrix[wp.float32]:
    """
    Cotangent Laplacian that a bad triangulation cannot poison, via mollification and flips.

    Two independent repairs, both intrinsic — no vertex moves, so the surface is unchanged:

    * **mollification** adds one constant to every edge length so that no triangle is degenerate,
      which is what keeps the weights finite at all
      ([`mollify_intrinsic`][ordito.laplacian.mollify_intrinsic]);
    * **intrinsic Delaunay flips** retriangulate toward non-negative cotangent weights, which is
      what makes the operator satisfy a maximum principle
      ([`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay]). Not *until* — that function
      keeps a simplicial output, so it declines a flip whose new edge already joins the same two
      vertices, and a strongly graded surface can leave a handful of negative weights behind that
      no number of rounds removes. See its Notes; check the result rather than assuming it.

    With both on this is ``igl::intrinsic_delaunay_cotmatrix``, and the operator
    ``potpourri3d``'s ``use_robust=True`` solvers build. Turn the flips off for a drop-in
    [`cotmatrix`][ordito.laplacian.cotmatrix] that keeps every edge coupling: the plain operator
    drops the ones belonging to a degenerate face, because a zero-area triangle has no finite
    cotangent to contribute.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    epsilon
        Triangle-inequality margin, relative to the mean edge length. The default ``1e-5`` is
        Sharp & Crane's.
    dtype
        Scalar type of the matrix: ``wp.float32`` (default) or ``wp.float64``.
    use_intrinsic_delaunay
        Flip to the intrinsic Delaunay triangulation first (default), the name and the default
        ``potpourri3d``'s solvers use. The vertex set — and so the matrix's shape and meaning — is
        the same either way; only the edges it sums over change.
    pattern
        A [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern] of ``faces`` for
        ``"cotmatrix"``
        ([`Trimesh.mesh_operator_pattern`][ordito.mesh.Trimesh.mesh_operator_pattern]), which spares
        the assembly its sort. Only with ``use_intrinsic_delaunay=False``: the flips change the
        edges the operator sums over.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces``, handed
        to [`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay] so it pairs no halfedges.
        Trusted, not checked; read only when ``use_intrinsic_delaunay`` is on.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` cotangent stiffness matrix, in ``cotmatrix``'s sign convention
        (negative diagonal, so ``-L`` is positive semi-definite).

    Raises
    ------
    ValueError
        If ``pattern`` is given with ``use_intrinsic_delaunay`` on, or was built for another
        operator or vertex count.
    RuntimeError
        If ``vertices``, ``faces``, ``pattern`` and ``mates`` are not all on one device.

    Warns
    -----
    UserWarning
        When the ``float32`` edge lengths do not determine the weights (see Notes).

    Notes
    -----
    The operator is built from ``float32`` edge lengths, and a needle triangle's cotangents are
    sensitive to its lengths as ``eps * aspect^2``: on a mesh with aspect ratios in the hundreds the
    rounding of the lengths alone moves operator rows by around 1e-5 to 1e-4 of their scale, where
    [`cotmatrix`][ordito.laplacian.cotmatrix], built from positions, stays near ``float32``'s
    1e-7. The call bounds that movement row by row and warns when it exceeds 1e-4. The Delaunay
    flips usually remove such needles; the warning is mostly a hazard of
    ``use_intrinsic_delaunay=False``.

    See Also
    --------
    [`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay]
    [`mollify_intrinsic`][ordito.laplacian.mollify_intrinsic]
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`heat_geodesic`][ordito.heat.heat_geodesic]

    Examples
    --------
    An icosphere is already intrinsically Delaunay and has no degenerate face, so the robust
    operator is the plain cotangent one:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    robust = od.laplacian.robust_laplacian(vertices, faces)
    plain = od.laplacian.cotmatrix(vertices, faces)
    print(robust.shape)  # (162, 162)
    x = wp.array(vertices.numpy()[:, 0], dtype=wp.float32)
    print(np.allclose((robust @ x).numpy(), (plain @ x).numpy(), atol=1e-5))  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        pattern=None if pattern is None else pattern.offsets,
        mates=mates,
    )
    if use_intrinsic_delaunay and pattern is not None:
        raise ValueError("robust_laplacian: pattern needs use_intrinsic_delaunay=False")
    n_vertices = vertices.size
    device = vertices.device
    _check_pattern(pattern, "cotmatrix", n_vertices)
    if use_intrinsic_delaunay:
        intrinsic_faces, lengths, _ = od.remesh.intrinsic_delaunay(
            vertices, faces, epsilon=epsilon, mates=mates
        )
    else:
        intrinsic_faces = faces
        lengths, _ = mollify_intrinsic(vertices, faces, epsilon=epsilon)
    if intrinsic_faces.size == 0:
        return od.array.empty_square_bsr(n_vertices, dtype, device)
    # The rounding pass is queued ahead of the pattern build: the device runs this long ``float64``
    # pass while the host issues the sorts (built first, ``dragon`` paid 1.02-1.03x the call).
    rows = _intrinsic_rounding_rows(n_vertices, intrinsic_faces, lengths)
    if pattern is None and _corner_rings_fit(intrinsic_faces, n_vertices):
        # Large meshes' rows need no pattern. Each table goes as soon as it is read.
        worst = _launch.zeros(1, dtype=wp.float64, device=device)
        _launch.launch(
            kernel_laplacian.worst_rounding_ratio,
            dim=n_vertices,
            inputs=[rows.out, rows.launch_pass, wp.float64(_INTRINSIC_ROUNDING_LIMIT)],
            outputs=[worst],
            device=device,
        )
        del rows
        entries = cotmatrix_entries_intrinsic(lengths, dtype=dtype)
        del lengths
        laplacian = cotmatrix(vertices, intrinsic_faces, entries, dtype)
        _warn_of_rounding(worst)
        return laplacian
    if pattern is None:
        # The half-cotangents are written by the pattern's key pass.
        entries, pattern = _cotmatrix_entries_and_pattern(
            vertices, intrinsic_faces, dtype, edge_lengths=lengths
        )
    else:
        entries = cotmatrix_entries_intrinsic(lengths, dtype=dtype)
    # ``cotmatrix``'s assembly, whose row pass also takes each row's rounding ratio into ``worst``.
    _, _, offsets, columns, run_start, keys, count, order = pattern
    values = _launch.empty(columns.size, dtype=dtype, device=device)
    worst = _launch.zeros(1, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_laplacian.COTMATRIX_ROWS_AND_ROUNDING_RATIO[dtype],
        dim=n_vertices,
        inputs=[
            offsets,
            columns,
            run_start,
            keys,
            wp.int32(count),
            order,
            entries,
            rows.out,
            rows.launch_pass,
            wp.float64(_INTRINSIC_ROUNDING_LIMIT),
        ],
        outputs=[values, worst],
        device=device,
    )
    _warn_of_rounding(worst)
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


def _warn_of_rounding(worst: wp.array[wp.float64]) -> None:
    """Warn when rounding the ``float32`` lengths alone can move an operator row noticeably."""
    # Host readback: the one number the warning decides on.
    ratio = float(read_scalar(worst))
    if ratio > _INTRINSIC_ROUNDING_LIMIT:
        warnings.warn(
            f"robust_laplacian: rounding the float32 edge lengths alone can move an operator row "
            f"by {ratio:.2g} of its scale: needle triangles are not determined by their lengths "
            "to float32 precision. cotmatrix, built from positions, does not have this limit.",
            stacklevel=3,
        )


def _intrinsic_rounding_rows(
    n_vertices: int, faces: wp.array[wp.int32], lengths: odt.Array2dFloat32
) -> _launch.GroupSums:
    """
    Each row's ``(error, scale)``: how far the ``float32`` lengths' rounding can move it.

    Summed into a consumer-fused ``_launch.group_sums`` buffer (``kernels/laplacian``'s
    ``cotmatrix_rows_and_rounding_ratio`` reads it), so with
    [`is_deterministic`][ordito.config.is_deterministic] the rows are summed exactly and the
    ratio, and the warning read from it, repeat bit for bit on CUDA.
    """
    device = faces.device
    n_faces = faces.size // 3
    # A row takes two terms per corner it holds, so ``6 * n_faces`` bound any one component.
    rows = _launch.group_sums(n_vertices, wp.vec2d, 6 * n_faces, device, fused=True)
    # The first pass's terms, for the second (the setting on only).
    terms = None if rows.words is None else odt.empty_2d((n_faces, 2), wp.vec3d, device=device)
    if n_faces < _ROUNDING_FILTER_FROM_FACES:
        _launch.launch_group_sums(
            kernel_laplacian.intrinsic_rounding_rows,
            dim=n_faces,
            inputs=[faces, lengths, None, terms],
            sums=rows,
            device=device,
        )
        return rows
    # The rows a ``float32`` sensitivity cannot keep under the limit: only their faces take the
    # ``float64`` pass, which gives those rows every term and leaves the rest under the limit. The
    # CPU skips the other faces in place; CUDA lists the kept ones, so they fill whole warps.
    listing = not wp.get_device(device).is_cpu
    flags = _launch.zeros(n_vertices, dtype=wp.int32, device=device)
    listed = _launch.empty(n_faces + 1 if listing else 0, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_laplacian.flag_rounding_rows,
        dim=n_faces,
        inputs=[faces, lengths, wp.float32(_INTRINSIC_ROUNDING_LIMIT)],
        outputs=[flags, listed],
        device=device,
    )
    if not listing:
        _launch.launch_group_sums(
            kernel_laplacian.intrinsic_rounding_rows,
            dim=n_faces,
            inputs=[faces, lengths, flags, terms],
            sums=rows,
            device=device,
        )
        return rows
    _launch.launch(
        kernel_laplacian.list_rounding_faces,
        dim=n_faces,
        inputs=[faces, flags],
        outputs=[listed],
        device=device,
    )
    width = min(n_faces, _ROUNDING_LIST_WIDTH)
    _launch.launch_group_sums(
        kernel_laplacian.intrinsic_rounding_rows_listed,
        dim=width,
        inputs=[faces, lengths, listed, width, terms],
        sums=rows,
        device=device,
    )
    return rows


def mollify_intrinsic(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], epsilon: float = TOLERANCE_MOLLIFY
) -> tuple[odt.Array2dFloat32, float]:
    """
    Add the smallest constant to every edge length that makes every triangle non-degenerate.

    Returns the mollified ``(n_faces, 3)`` length table and the constant used. The constant is a
    single global number, which is the point: it keeps the perturbation uniform, so the operators
    built from these lengths stay symmetric and no triangle is treated as a special case.

    ``delta`` is zero, and the lengths unchanged, whenever every triangle already satisfies the
    triangle inequality with margin ``epsilon * mean_edge_length``.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    epsilon
        Required margin, relative to the mean edge length.

    Returns
    -------
    lengths : odt.Array2dFloat32
        ``(n_faces, 3)`` mollified edge lengths, column ``e`` opposite corner ``e``.
    delta : float
        The constant added to every length. Reading it costs one host readback, and it is returned
        because it is the honest measure of how much the geometry had to be changed.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`robust_laplacian`][ordito.laplacian.robust_laplacian]
    [`face_edge_lengths`][ordito.edges.face_edge_lengths]
    [`cotmatrix_entries_intrinsic`][ordito.laplacian.cotmatrix_entries_intrinsic]

    Examples
    --------
    A cube needs no repair; a collinear triangle gets every length lengthened by the same
    ``delta``, which is the margin ``1e-5`` times the mean edge length ``4 / 3``:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    lengths, delta = od.laplacian.mollify_intrinsic(vertices, faces)
    print(lengths.shape, delta)  # (12, 3) 0.0

    vertices = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=wp.vec3)
    faces = wp.array([0, 1, 2], dtype=wp.int32)
    lengths, delta = od.laplacian.mollify_intrinsic(vertices, faces)
    print(f"{delta:.2e}")  # 1.33e-05
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    device = vertices.device
    n_faces = faces.size // 3
    if n_faces == 0:
        return odt.empty_2d((0, 3), wp.float32, device=device), 0.0

    # The margin scales with the *mean* edge length (matching intrinsic_delaunay's docstring and
    # this function's own), not the max: a single long edge on a graded mesh would otherwise inflate
    # delta far past what any degenerate face on the rest of the mesh actually needs. The length
    # sum (``reduce.mean``'s, in either determinism setting) and the smallest triangle margin, which
    # the length pass takes, share one buffer, seeded ``(0, +inf)``, and cross in one read.
    edge_lengths = odt.empty_2d((n_faces, 3), wp.float32, device=device)
    bounds = _launch.pattern([0.0, math.inf], dtype=wp.float32, device=device)
    _launch.launch_tiled(
        kernel_laplacian.face_edge_lengths_and_margin,
        dim=[kernel_reduce.blocks_1d(n_faces)],
        inputs=[vertices, faces],
        outputs=[edge_lengths, bounds],
        block_dim=TILE_1D,
        device=device,
    )
    flat = edge_lengths.flatten()
    od.reduce.sum_of_terms(
        kernel_reduce.ARRAY_SUM, [flat], flat.size, out=_launch.view(bounds, 0, 1)
    )
    # Readback: the margin decides whether anything is added, and the mean scales it.
    total, margin = read_values(bounds, 0, 2)
    epsilon_scaled = np.float32(epsilon * (float(total) / flat.size))
    delta = float(max(epsilon_scaled - np.float32(margin), np.float32(0.0)))
    if delta <= 0.0:
        return odt.as_array2d(edge_lengths, wp.float32), 0.0

    mollified = odt.empty_2d((n_faces, 3), wp.float32, device=device)
    _launch.map(kernel_laplacian.add_constant, edge_lengths, wp.float32(delta), out=mollified)
    return odt.as_array2d(mollified, wp.float32), delta


def connection_laplacian(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    cot_entries: odt.Array2dFloat | None = None,
    transport_angles: wp.array[wp.float64] | None = None,
    *,
    pattern: MeshOperatorPattern | None = None,
) -> odt.BsrMatrix[wp.mat22d]:
    """
    Vector (connection) Laplacian: the cotangent Laplacian for *tangent vector* fields.

    Same cotangent weights and same sparsity as [`cotmatrix`][ordito.laplacian.cotmatrix], but each
    scalar becomes a ``2 x 2`` block and each off-diagonal weight is multiplied by the rotation that
    re-expresses a tangent vector in the neighbouring vertex's frame
    ([`halfedge_transport_angles`][ordito.tangent_space.halfedge_transport_angles]). Without those
    rotations a difference between vectors at two vertices would subtract components measured from
    two unrelated reference directions.

    Assembled ``float64`` and **positive semi-definite** (positive diagonal) — the opposite sign to
    ``cotmatrix``'s igl convention — because its consumers feed it to a conjugate-gradient solve. It
    is symmetric, since transporting from ``i`` to ``j`` and back are inverse rotations.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    cot_entries
        ``(n_faces, 3)`` precomputed half-cotangent weights from
        [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]. Must have
        ``shape[0] == n_faces``.
    transport_angles
        ``(3 * n_faces,)`` precomputed per-halfedge
        [`halfedge_transport_angles`][ordito.tangent_space.halfedge_transport_angles]. Must have
        length ``3 * n_faces``.

        There is deliberately no ``frames`` argument. The gauge is fixed by the one-ring
        flattening — angles are measured from each vertex's reference halfedge, the coordinate
        system [`vertex_tangent_frames`][ordito.tangent_space.vertex_tangent_frames] embeds — so a
        caller-supplied frame cannot change these angles, and solutions are already consistent
        with the frames that convention produces. It is geometry-central's gauge, so the operator
        equals potpourri3d's entry for entry.
    pattern
        Optional sparsity from [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern]
        (``operator="cotmatrix"``, the same pattern ``cotmatrix`` takes) built on these same
        ``faces``. Only the values are then computed.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` matrix of ``wp.mat22d`` blocks on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``cot_entries``, ``transport_angles`` and ``pattern`` are not
        all on one device.
    ValueError
        If ``cot_entries`` or ``transport_angles`` is given and does not match ``faces``' triangle
        count, or ``pattern`` was built for another operator or vertex count.

    See Also
    --------
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`halfedge_transport_angles`][ordito.tangent_space.halfedge_transport_angles]
    [`transport_tangent_vectors`][ordito.heat.transport_tangent_vectors]

    Examples
    --------
    One ``2 x 2`` block per vertex pair, and a positive energy for any tangent field that is not
    parallel:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    L = od.laplacian.connection_laplacian(vertices, faces)
    print(L.nrow, L.block_shape)  # 162 (2, 2)
    rng = np.random.default_rng(0)
    field = wp.array(rng.standard_normal((L.nrow, 2)), dtype=wp.vec2d)
    print(np.sum(field.numpy() * (L @ field).numpy()) > 0.0)  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        cot_entries=cot_entries,
        transport_angles=transport_angles,
        pattern=None if pattern is None else pattern.offsets,
    )
    n_vertices = vertices.size
    n_faces = faces.size // 3
    device = vertices.device
    _check_pattern(pattern, "cotmatrix", n_vertices)
    if n_faces == 0:
        return od.array.empty_square_bsr(n_vertices, wp.mat22d, device)

    if cot_entries is None and pattern is None:
        cot_entries, pattern = _cotmatrix_entries_and_pattern(vertices, faces, wp.float64)
    elif cot_entries is None:
        cot_entries = cotmatrix_entries(vertices, faces, dtype=wp.float64)
    elif int(cot_entries.shape[0]) != n_faces:
        raise ValueError(
            f"cot_entries must have shape (n_faces, 3) = ({n_faces}, 3), "
            f"got {(int(cot_entries.shape[0]), int(cot_entries.shape[1]))}"
        )
    if transport_angles is None:
        transport_angles = halfedge_transport_angles(vertices, faces)
    elif transport_angles.size != 3 * n_faces:
        raise ValueError(
            f"transport_angles must have length 3 * n_faces = {3 * n_faces}, "
            f"got {transport_angles.size}"
        )

    if pattern is None:
        pattern = mesh_operator_pattern(faces, n_vertices)
    _, _, offsets, columns, run_start, keys, count, order = pattern
    rotations = _launch.empty(transport_angles.size, dtype=wp.vec2d, device=device)
    _launch.map(kernel_predicates.polar_unit, transport_angles, out=rotations)
    values = _launch.empty(columns.size, dtype=wp.mat22d, device=device)
    rows = int(kernel_laplacian.CONNECTION_ROWS_PER_BLOCK)
    _launch.launch_tiled(
        kernel_laplacian.CONNECTION_LAPLACIAN_ROWS[cot_entries.dtype],
        dim=(n_vertices + rows - 1) // rows,
        inputs=[
            offsets,
            columns,
            run_start,
            keys,
            wp.int32(count),
            order,
            faces,
            cot_entries,
            rotations,
            values,
        ],
        device=device,
    )
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


class MeshOperatorPattern(NamedTuple):
    """
    The sparsity of a vertex operator on one face buffer, with each entry's contributing corners.

    Built by [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern] and taken as
    ``pattern=`` by [`cotmatrix`][ordito.laplacian.cotmatrix],
    [`connection_laplacian`][ordito.laplacian.connection_laplacian] and
    [`laplacian`][ordito.laplacian.laplacian], so a caller that assembles an operator repeatedly
    over fixed connectivity -- only the geometry moving -- builds the pattern once. Every matrix
    built from one pattern shares its ``offsets`` and ``columns`` arrays.

    Examples
    --------
    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    pattern = od.laplacian.mesh_operator_pattern(faces, vertices.shape[0])
    print(pattern.operator, pattern.n_vertices)  # cotmatrix 162
    ```
    """

    operator: str
    """The operator family the pattern serves: ``"cotmatrix"``, ``"laplacian_symmetric"`` or
    ``"laplacian_directed"``."""
    n_vertices: int
    """Row and column count."""
    offsets: wp.array[wp.int32]
    """``n_vertices + 1`` row bounds, total-terminated."""
    columns: wp.array[wp.int32]
    """Sorted column of each entry, per row; ``offsets[-1]`` are written, and a small mesh's
    buffer may be longer."""
    run_start: wp.array[wp.int32]
    """Each entry's first position in ``order``."""
    keys: wp.array[wp.uint64] | None
    """The sorted entry keys, an entry's contributors its run of equal keys; ``None`` where an
    entry's run ends at the next entry's ``run_start``, which then has ``offsets[-1] + 1``."""
    n_keys: int
    """The number of contributors in ``order``."""
    order: wp.array[wp.int32]
    """Each contributor's corner slot ``3 * f + e`` (the corner opposite the edge), or halfedge."""


# ``MeshOperatorPattern`` from ``offsets`` on.
_PatternTables = tuple[
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.uint64] | None,
    int,
    wp.array[wp.int32],
]

# ``mesh_operator_pattern``'s menu, mapped to ``_mesh_operator_pattern``'s build switches.
_PATTERN_BUILDS: dict[str, tuple[bool, Literal["self", "referenced", "all"]]] = {
    "cotmatrix": (False, "referenced"),
    "laplacian_symmetric": (False, "self"),
    "laplacian_directed": (True, "self"),
}


def mesh_operator_pattern(
    faces: wp.array[wp.int32],
    n_vertices: int,
    *,
    operator: Literal["cotmatrix", "laplacian_symmetric", "laplacian_directed"] = "cotmatrix",
) -> MeshOperatorPattern:
    """
    Sparsity of a vertex operator on ``faces``, reusable while the geometry changes.

    Every entry of the operators [`cotmatrix`][ordito.laplacian.cotmatrix],
    [`connection_laplacian`][ordito.laplacian.connection_laplacian] and
    [`laplacian`][ordito.laplacian.laplacian] build is determined by the connectivity alone, so
    a caller rebuilding one of them over fixed ``faces`` -- a smoothing flow re-linearising on the
    moving surface, or two operators over one mesh -- passes this as their ``pattern=`` and pays
    only for the values.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    n_vertices
        Vertex count; the operator is ``(n_vertices, n_vertices)``.
    operator
        Which operator the pattern serves. ``"cotmatrix"`` (default) serves ``cotmatrix`` and
        ``connection_laplacian`` -- every edge both ways plus every referenced vertex's diagonal.
        ``"laplacian_symmetric"`` and ``"laplacian_directed"`` serve ``laplacian`` with
        ``symmetric=True`` and ``False``: every edge both ways, or one entry per halfedge.

    Returns
    -------
    MeshOperatorPattern
        The pattern, on ``faces.device``.

    Raises
    ------
    ValueError
        If ``operator`` is not one of the three names above.

    See Also
    --------
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`laplacian`][ordito.laplacian.laplacian]

    Examples
    --------
    Build the pattern once, then assemble the operator on moving geometry for the values alone:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    pattern = od.laplacian.mesh_operator_pattern(faces, vertices.shape[0])
    L = od.laplacian.cotmatrix(vertices, faces, pattern=pattern)
    print(L.offsets is pattern.offsets)  # True
    x = wp.array(vertices.numpy()[:, 0], dtype=wp.float32)
    plain = od.laplacian.cotmatrix(vertices, faces)
    print(np.allclose((L @ x).numpy(), (plain @ x).numpy()))  # True
    ```
    """
    if operator not in _PATTERN_BUILDS:
        raise ValueError(f"operator must be one of {list(_PATTERN_BUILDS)}, got {operator!r}")
    return _named_operator_pattern(faces, n_vertices, operator)


def _named_operator_pattern(
    faces: wp.array[wp.int32], n_vertices: int, operator: str, *, rings: bool = True
) -> MeshOperatorPattern:
    """``mesh_operator_pattern``; ``rings=False`` where the corner rings were turned down."""
    halfedges, diagonal = _PATTERN_BUILDS[operator]
    offsets, columns, run_start, keys, count, order = _mesh_operator_pattern(
        faces, n_vertices, halfedges=halfedges, diagonal=diagonal, rings=rings
    )
    return MeshOperatorPattern(
        operator, n_vertices, offsets, columns, run_start, keys, count, order
    )


def cotmatrix_entries_and_pattern(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type = wp.float32,
    *,
    edge_lengths: odt.Array2dFloat32 | None = None,
) -> tuple[odt.Array2dFloat, MeshOperatorPattern]:
    """
    Half-cotangent weights and the ``"cotmatrix"`` pattern, built together.

    The pair a caller assembling its own cotangent operator needs:
    [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries] (or, given ``edge_lengths``,
    [`cotmatrix_entries_intrinsic`][ordito.laplacian.cotmatrix_entries_intrinsic]) and
    [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern] with its default operator.
    The answer is identical to the two calls; built together, the weights are written by the
    pattern's own pass over the faces wherever that pass reads them anyway.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar type of the weights: ``wp.float32`` (default) or ``wp.float64``.
    edge_lengths
        ``(n_faces, 3)`` edge lengths, column ``e`` opposite corner ``e``: the weights are then the
        intrinsic ones of these lengths, and ``vertices`` sets only the vertex count.

    Returns
    -------
    cot_entries : odt.Array2dFloat
        ``(n_faces, 3)`` half-cotangent weights, column ``e`` for the edge opposite corner ``e``.
    pattern : MeshOperatorPattern
        The ``"cotmatrix"`` pattern of ``faces``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``edge_lengths`` are not all on one device.

    See Also
    --------
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern]

    Examples
    --------
    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    cot_entries, pattern = od.laplacian.cotmatrix_entries_and_pattern(vertices, faces)
    print(cot_entries.shape, pattern.operator)  # (320, 3) cotmatrix
    plain = od.laplacian.cotmatrix_entries(vertices, faces)
    print(np.array_equal(cot_entries.numpy(), plain.numpy()))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, edge_lengths=edge_lengths)
    if faces.size == 0:
        return odt.empty_2d((0, 3), dtype, device=faces.device), mesh_operator_pattern(
            faces, vertices.size
        )
    return _cotmatrix_entries_and_pattern(vertices, faces, dtype, edge_lengths=edge_lengths)


def _mesh_operator_pattern(
    faces: wp.array[wp.int32],
    n_vertices: int,
    *,
    halfedges: bool = False,
    diagonal: Literal["self", "referenced", "all"] = "referenced",
    cotangents: tuple[wp.array[wp.vec3] | odt.Array2dFloat32, odt.Array2dFloat] | None = None,
    rings: bool = True,
) -> _PatternTables:
    """
    Build a vertex operator's sparsity on ``faces``, with each entry's contributing corners.

    The pattern is every edge both ways plus every referenced vertex's diagonal, built straight
    from the faces with no triplets. Returns ``(offsets, columns, run_start, keys, count, order)``:
    an off-diagonal entry ``k``'s contributors are the corner slots ``order[p]`` (``3 * f + e``,
    the corner opposite the edge) over the run of equal sorted ``keys[:count]`` that starts at
    ``run_start[k]``, in face order; a diagonal's ``run_start`` is not meaningful. ``offsets[-1]``
    of ``columns`` are entries, all of them on a large mesh and else up to ``6 * n_faces +
    n_vertices``. ``run_start`` may lie in ``keys``' upper half.

    ``halfedges`` builds one entry per halfedge instead (``i -> j`` only, self-edges included; no
    diagonal). ``diagonal`` chooses which rows carry a diagonal: only those of a degenerate face's
    self-edge, those of vertices a face references (an unreferenced vertex's row stays empty), or
    all. A self-edge always lands on its vertex's diagonal entry, whose value is the operator's.

    On CUDA a large mesh's comes from its corner rings, unsorted (``_pattern_from_corner_rings``;
    ``rings=False`` where they were turned down already): it has no ``keys``. Else two builds give
    the identical pattern. Below ``_UNDIRECTED_PATTERN_FROM_FACES`` (``_CPU`` on
    that device) one sort of ``6 * n_faces`` directed keys plus the diagonal slots is cheapest;
    above it one sort of the ``3 * n_faces`` undirected keys, which leaves each row's upper half in
    order, and a pass a row that orders its lower half do less sorting in less memory.

    ``cotangents``, when given, is ``(source, out_cot)``: ``cotmatrix_entries`` of the
    ``vertices`` ``source``, or ``cotmatrix_entries_intrinsic`` of the ``(n_faces, 3)`` edge
    lengths ``source``, is written into ``out_cot`` too, by the directed build's key pass itself.
    """
    device = faces.device
    n_faces = faces.size // 3
    undirected_from = (
        _UNDIRECTED_PATTERN_FROM_FACES
        if wp.get_device(device).is_cuda
        else _UNDIRECTED_PATTERN_FROM_FACES_CPU
    )
    ringed = _pattern_from_corner_rings(faces, n_vertices, halfedges, diagonal) if rings else None
    directed = ringed is None and not halfedges and (n_faces < undirected_from or n_vertices == 0)
    intrinsic = cotangents is not None and cotangents[0].ndim == 2
    if cotangents is not None and not directed:
        source, out_cot = cotangents
        if intrinsic:
            _launch.launch(
                kernel_laplacian.COTMATRIX_ENTRIES_INTRINSIC[out_cot.dtype],
                dim=n_faces,
                inputs=[source, out_cot],
                device=device,
            )
        else:
            _launch.launch(
                kernel_laplacian.COTMATRIX_ENTRIES[out_cot.dtype],
                dim=n_faces,
                inputs=[source, faces, wp.int32(0), out_cot],
                device=device,
            )
    if ringed is not None:
        return ringed
    if halfedges:
        count = 3 * n_faces
        keys, order = od.array.csr_key_buffers(count, device)
        _launch.launch(
            kernel_laplacian.mesh_halfedge_keys,
            dim=count,
            inputs=[faces, wp.int32(n_vertices), keys, order],
            device=device,
        )
        offsets, columns, starts = od.array.csr_from_keys(
            keys, order, count, n_vertices, n_vertices
        )
        return offsets, columns, starts, keys, count, order
    if directed:
        # A self-edge's own keys are its diagonal entry, so ``"self"`` needs no diagonal slots.
        tail = 0 if diagonal == "self" else n_vertices
        count = 6 * n_faces + tail
        keys, order = od.array.csr_key_buffers(count, device)
        mode = {"self": 0, "referenced": 1, "all": 2}[diagonal]
        if mode == 1 and n_vertices > 0:
            # The diagonal slots start as the sentinel: a vertex no face references stays out of
            # the pattern, so its row is empty, as ``cotmatrix``'s callers rely on.
            _launch.fill_(keys[6 * n_faces : count], n_vertices * n_vertices)
        dim = n_faces if mode == 0 else max(n_faces, n_vertices)
        if cotangents is not None:
            source, out_cot = cotangents
            table = (
                kernel_laplacian.COTMATRIX_ENTRIES_INTRINSIC_AND_OPERATOR_KEYS
                if intrinsic
                else kernel_laplacian.COTMATRIX_ENTRIES_AND_OPERATOR_KEYS
            )
            _launch.launch(
                table[out_cot.dtype],
                dim=dim,
                inputs=[source, faces, wp.int32(n_vertices), wp.int32(mode)],
                outputs=[out_cot, keys, order],
                device=device,
            )
        else:
            _launch.launch(
                kernel_laplacian.mesh_operator_keys,
                dim=dim,
                inputs=[faces, wp.int32(n_vertices), wp.int32(mode), keys, order],
                device=device,
            )
        offsets, columns, starts = od.array.csr_from_keys(
            keys, order, count, n_vertices, n_vertices
        )
        return offsets, columns, starts, keys, count, order

    count = 3 * n_faces
    sentinel = n_vertices * n_vertices
    keys, order = od.array.csr_key_buffers(count, device)
    # Rows: per-vertex upper-half count, lower-half count, referenced flag, and a cursor into the
    # lower half; then the scan of the first three.
    tallies = _launch.zeros((4, n_vertices), dtype=wp.int32, device=device)
    upper, lower, referenced, cursors = tallies[0], tallies[1], tallies[2], tallies[3]
    mark = {"self": 2, "referenced": 1, "all": 3}[diagonal]
    _launch.launch(
        kernel_laplacian.mesh_edge_keys,
        dim=max(n_faces, n_vertices) if mark == 3 else n_faces,
        inputs=[faces, wp.int32(n_vertices), wp.int32(mark), keys, order, referenced],
        device=device,
    )
    sort_row_keys(keys, order, count, n_vertices, n_vertices)
    # Scratch in the sort's upper halves, free once it has run: the edge flags in the payload's,
    # and in the key buffer's (``count`` 8-byte slots are exactly ``2 * count`` 4-byte ones) the
    # run starts or, for a hub, its second sort's 32-bit keys.
    flags = _launch.view(order, count, 2 * count)
    spare = _launch.alias(keys, wp.int32, 8 * count, 2 * count)
    # The tallies' scan, then its total and the hub flag, for one read of both.
    scanned = _launch.empty(3 * n_vertices + 2, dtype=wp.int32, device=device)
    before = _launch.view(scanned, 0, 3 * n_vertices).reshape((3, n_vertices))
    long_half = _launch.view(scanned, 3 * n_vertices + 1, 3 * n_vertices + 2)
    long_half.zero_()
    _launch.launch(
        kernel_laplacian.mesh_edge_runs,
        dim=count,
        inputs=[
            keys, wp.uint64(sentinel), wp.int32(n_vertices), flags, upper, lower, long_half,
        ],
        device=device,
    )  # fmt: skip
    _launch.array_scan(flags, out_array=flags, inclusive=True)
    # One exclusive scan of the three tally rows taken as one array places every part of every row
    # (``kernels/laplacian.mesh_row_start``); ``mesh_place_columns`` writes the offsets from it.
    # It runs over the cursors' first zero too, where it leaves the entries' count.
    _launch.array_scan(
        _launch.view(tallies.flatten(), 0, 3 * n_vertices + 1),
        out_array=_launch.view(scanned, 0, 3 * n_vertices + 1),
        inclusive=False,
    )
    # Readback: the count sizes the entries' tables, about half of what the corners bound it by,
    # and whether a hub's lower half is too long to order in place, and sorts instead.
    n_entries, long_lower = read_values(scanned, 3 * n_vertices, 2)
    placed = not long_lower
    second_keys, second_order = None, None
    if not placed:
        second_keys = spare
        second_order = _launch.empty(2 * count, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_laplacian.mesh_second_keys,
            dim=count,
            inputs=[keys, wp.uint64(sentinel), wp.int32(n_vertices), second_keys, second_order],
            device=device,
        )
        _launch.radix_sort_pairs(
            second_keys, second_order, count=count, end_bit=_launch.key_bits(n_vertices + 1)
        )
    offsets = _launch.empty(n_vertices + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(n_entries, dtype=wp.int32, device=device)
    if placed and n_entries <= spare.size:
        run_start = _launch.view(spare, 0, n_entries)
    else:
        run_start = _launch.empty(n_entries, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_laplacian.mesh_place_columns,
        dim=max(count, n_vertices),
        inputs=[
            keys,
            flags,
            wp.uint64(sentinel),
            second_keys,
            second_order,
            wp.int32(count),
            wp.int32(n_vertices),
            tallies,
            before,
            cursors if placed else None,
        ],
        outputs=[offsets, columns, run_start],
        device=device,
    )
    if placed:
        _launch.launch(
            kernel_laplacian.sort_mesh_lower_halves,
            dim=n_vertices,
            inputs=[tallies, before, columns, run_start],
            device=device,
        )
    return offsets, columns, run_start, keys, count, order


def _pattern_from_corner_rings(
    faces: wp.array[wp.int32],
    n_vertices: int,
    halfedges: bool,
    diagonal: Literal["self", "referenced", "all"],
) -> _PatternTables | None:
    """
    ``_mesh_operator_pattern`` from each vertex's own corners, or ``None`` where the keys are due.

    The entries' runs of contributors lie in the entries' order, so the pattern needs no keys:
    ``run_start`` has one more element, and an entry's run ends at the next one's start.
    """
    operator = kernel_corner_rings.RING_UMBRELLA_DIRECTED
    if not halfedges:
        operator = {
            "self": kernel_corner_rings.RING_UMBRELLA,
            "referenced": kernel_corner_rings.RING_COTMATRIX,
            "all": kernel_corner_rings.RING_GRAPH,
        }[diagonal]
    found = _corner_rings(faces, n_vertices, operator)
    if found is None:
        return None
    passes, corner_offsets, corners, offsets, n_entries = found
    device = faces.device
    count = faces.size if halfedges else 2 * faces.size
    columns = _launch.empty(n_entries, dtype=wp.int32, device=device)
    run_start = _launch.empty(n_entries + 1, dtype=wp.int32, device=device)
    order = _launch.empty(count, dtype=wp.int32, device=device)
    for long in passes:
        _launch.launch(
            kernel_corner_rings.ring_pattern_long_rows
            if long
            else kernel_corner_rings.ring_pattern_rows,
            dim=n_vertices,
            inputs=[corner_offsets, corners, faces, wp.int32(operator), offsets],
            outputs=[columns, run_start, order],
            device=device,
        )
    return offsets, columns, run_start, None, count, order


def _cotmatrix_entries_and_pattern(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type,
    edge_lengths: odt.Array2dFloat32 | None = None,
) -> tuple[odt.Array2dFloat, MeshOperatorPattern]:
    """
    [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries] and the ``"cotmatrix"`` pattern.

    For an operator built from the faces alone: in the directed build (small meshes) the
    half-cotangents are written by the pattern's key pass, one launch over the faces for both.
    With ``edge_lengths`` the half-cotangents are
    [`cotmatrix_entries_intrinsic`][ordito.laplacian.cotmatrix_entries_intrinsic]'s of them.
    """
    n_faces = faces.size // 3
    n_vertices = vertices.size
    cot_entries = odt.empty_2d((n_faces, 3), dtype, device=faces.device)
    halfedges, diagonal = _PATTERN_BUILDS["cotmatrix"]
    offsets, columns, run_start, keys, count, order = _mesh_operator_pattern(
        faces,
        n_vertices,
        halfedges=halfedges,
        diagonal=diagonal,
        cotangents=(vertices if edge_lengths is None else edge_lengths, cot_entries),
    )
    pattern = MeshOperatorPattern(
        "cotmatrix", n_vertices, offsets, columns, run_start, keys, count, order
    )
    return odt.as_array2d(cot_entries, dtype), pattern


def _check_pattern(pattern: MeshOperatorPattern | None, operator: str, n_vertices: int) -> None:
    """Raise if a caller's ``pattern`` was not built for ``operator`` over ``n_vertices``."""
    if pattern is None:
        return
    if pattern.operator != operator or pattern.n_vertices != n_vertices:
        raise ValueError(
            f"pattern was built for operator={pattern.operator!r} over {pattern.n_vertices} "
            f"vertices; this operator needs operator={operator!r} over {n_vertices}"
        )


def laplacian_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    equal_weight: bool = True,
    symmetric: bool | None = None,
    dtype: type[odt.Block] = wp.float32,
    edges: odt.Array2dInt32 | None = None,
    *,
    validate: bool = True,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[odt.Block]]:
    """
    Per-edge weight triplets for the 1-ring Laplacian, before assembly.

    The analogue of [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries] for the umbrella
    operator, assembled and row-normalized by [`laplacian`][ordito.laplacian.laplacian].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    equal_weight
        If ``True`` every edge weight is ``1`` (uniform umbrella weights). If ``False`` the
        weight is inverse edge length ``1 / (‖vi - vj‖ + 1e-12)``.
    symmetric
        Adjacency shape. If ``False`` one triplet per directed triangle edge is emitted (trimesh's
        ``mesh.edges``); on meshes with a boundary this is asymmetric. If ``True`` each unique
        undirected edge emits both directed pairs (trimesh's ``vertex_neighbors``), giving a
        symmetric adjacency. When ``None`` (default) the trimesh convention is used:
        ``symmetric = not equal_weight``.
    dtype
        Scalar type of the returned ``vals``: ``wp.float32`` (default) or ``wp.float64``. The
        assembly kernel casts the float32 edge weights to ``dtype`` so the matrix built from these
        triplets is native float32/float64.
    edges
        ``(m, 2)`` precomputed unique undirected edges from
        [`edges_unique`][ordito.edges.edges_unique], used only by the ``symmetric`` branch --
        which is the ``equal_weight=False`` default, so this is the keyword that matters for the
        geometry-weighted operator. When ``None`` the edge set is derived here.

        Worth passing whenever the caller already holds it, because deriving the edge set can
        dominate the whole call on a large mesh. Ignored by the directed branch, which reads
        ``faces`` alone.

        Trusted to already be **unique and undirected**, the way ``edges_unique`` guarantees --
        that invariant is not, and cannot cheaply be, checked (verifying it would mean redoing the
        sort-and-deduplicate pass this argument exists to let a caller skip). A duplicated or
        non-deduplicated array silently doubles or miscounts the affected edges' weights rather
        than raising. ``validate`` below only guards the cheaper, memory-unsafe half of this
        precondition (an out-of-range vertex index), not this one.
    validate
        When ``True`` (default) and a caller-supplied ``edges`` is used (the ``symmetric`` branch
        with ``edges`` not ``None``), check that every index in it falls inside
        ``[0, n_vertices)`` before launching -- a stale ``edges`` array (e.g. from before a
        decimation pass changed the vertex count) otherwise drives the triplet kernel to read
        ``vertices`` out of bounds with no exception. Pass ``False``
        only when ``edges`` is known correct by construction, as this module's own
        [`laplacian`][ordito.laplacian.laplacian] does when it just derived ``edges`` itself.

    Returns
    -------
    tuple of wp.array
        ``(m,)`` triplets ``(rows, cols, vals)`` on ``faces.device``, ``m == 3 * n_faces`` for the
        directed case and ``m == 2 * n_unique_edges`` for the symmetric case.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``edges`` are not all on one device.
    ValueError
        If ``validate`` and a caller-supplied ``edges`` references a vertex index outside
        ``[0, n_vertices)``.

    See Also
    --------
    [`laplacian`][ordito.laplacian.laplacian]
    [`cotmatrix_entries`][ordito.laplacian.cotmatrix_entries]
    [`edges_unique`][ordito.edges.edges_unique]

    Examples
    --------
    A 3 x 3 grid has 8 triangles (24 directed edges) and 16 unique edges (32 directed pairs):

    ```python
    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    rows, cols, weights = od.laplacian.laplacian_entries(vertices, faces)
    print(rows.shape)  # (24,)
    rows, cols, weights = od.laplacian.laplacian_entries(vertices, faces, symmetric=True)
    print(rows.shape)  # (32,)
    ```
    """
    require_same_device(vertices=vertices, faces=faces, edges=edges)
    if symmetric is None:
        symmetric = not equal_weight
    device = faces.device
    edges = _entry_edges(vertices, faces, symmetric, edges, validate)
    m = int(edges.shape[0])
    rows, cols, vals = od.array.triplet_buffers(2 * m if symmetric else m, dtype, device)
    if m > 0:
        _launch.launch(
            kernel_laplacian.LAPLACIAN_TRIPLETS[dtype],
            dim=m,
            inputs=[
                edges,
                vertices,
                wp.int32(1 if equal_weight else 0),
                wp.int32(1 if symmetric else 0),
                rows,
                cols,
                vals,
            ],
            device=device,
        )
    return rows, cols, vals


def laplacian(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    equal_weight: bool = True,
    symmetric: bool | None = None,
    dtype: type[odt.Block] = wp.float32,
    edges: odt.Array2dInt32 | None = None,
    *,
    validate: bool = True,
    pattern: MeshOperatorPattern | None = None,
) -> odt.BsrMatrix[odt.Block]:
    """
    Row-normalized 1-ring averaging operator (uniform / umbrella Laplacian).

    Builds the sparse ``(n_vertices, n_vertices)`` matrix whose row ``i`` holds the weights of
    the neighbors of vertex ``i``, normalized so each row sums to ``1``. Applying it to vertex
    positions replaces each vertex by the weighted mean of its 1-ring, matching
    [`trimesh.smoothing.laplacian_calculation`][] with ``equal_weight``.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    equal_weight
        If ``True`` all neighbors are weighted equally (``1 / degree``). If ``False`` neighbors
        are weighted by inverse edge length before normalization.
    symmetric
        Adjacency shape (see [`laplacian_entries`][ordito.laplacian.laplacian_entries]). If
        ``False`` the directed ``mesh.edges`` adjacency is used (asymmetric on boundaries); if
        ``True`` the symmetric ``vertex_neighbors`` adjacency is used. When ``None`` (default)
        the trimesh convention ``symmetric = not equal_weight`` is used, so the default matches
        [`trimesh.smoothing.laplacian_calculation`][] for both weightings. The two choices differ
        only on meshes with an open boundary.
    dtype
        Scalar block type of the assembled matrix: ``wp.float32`` (default) or ``wp.float64``. Use
        ``wp.float64`` when the operator feeds a linear-system solve; the matrix is built and
        row-normalized natively in the requested precision, in one build.
    edges
        ``(m, 2)`` precomputed unique undirected edges; the operator is assembled from the entries
        [`laplacian_entries`][ordito.laplacian.laplacian_entries] would emit for them. Ignored
        when the adjacency is directed. Without ``edges`` the
        operator's pattern is built straight from ``faces``, which is usually cheaper.
    validate
        As for [`laplacian_entries`][ordito.laplacian.laplacian_entries]: when ``True``
        (default) and ``edges`` is given, check its indices fall in ``[0, n_vertices)`` before
        launching. Pass ``False`` only when ``edges`` is known correct by construction.
    pattern
        Optional sparsity from [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern]
        built on these same ``faces`` -- ``operator="laplacian_symmetric"`` or
        ``"laplacian_directed"``, matching ``symmetric`` -- for a caller that assembles the
        operator repeatedly over fixed connectivity, as
        [`filter_taubin`][ordito.smoothing.filter_taubin] does at ``recompute=True``. Only the
        weights are then computed. Not combined with ``edges``.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` square row-stochastic matrix in 1x1-block BSR form on
        ``vertices.device``. Isolated vertices (empty rows) map to themselves under
        [`filter_laplacian`][ordito.smoothing.filter_laplacian] et al.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``edges`` and ``pattern`` are not all on one device.
    ValueError
        If ``validate`` and ``edges`` references a vertex index outside ``[0, n_vertices)``; if
        both ``edges`` and ``pattern`` are given; or if ``pattern`` was built for another adjacency
        or vertex count.

    See Also
    --------
    [`laplacian_entries`][ordito.laplacian.laplacian_entries]
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`edges_unique`][ordito.edges.edges_unique]
    [`trimesh.smoothing.laplacian_calculation`][]

    Examples
    --------
    Each row averages the 1-ring, so it sums to one:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    A = od.laplacian.laplacian(vertices, faces)
    print(A.shape)  # (162, 162)
    ones = wp.full(A.shape[0], 1.0, dtype=wp.float32)
    print(np.allclose((A @ ones).numpy(), 1.0))  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        edges=edges,
        pattern=None if pattern is None else pattern.offsets,
    )
    n_vertices = vertices.size
    device = vertices.device
    if symmetric is None:
        symmetric = not equal_weight
    if pattern is not None and edges is not None:
        raise ValueError("laplacian: pass edges or pattern, not both")
    operator = "laplacian_symmetric" if symmetric else "laplacian_directed"
    _check_pattern(pattern, operator, n_vertices)
    if edges is None or not symmetric:
        # The adjacency follows from the faces: its pattern is built straight from them and one row
        # kernel writes the weights and normalizes. Directed is one entry per halfedge; symmetric
        # both directions of every edge, plus a degenerate face's self-edge as a diagonal entry.
        if faces.size == 0:
            return od.array.empty_square_bsr(n_vertices, dtype, device)
        if pattern is None:
            built = _umbrella_from_corner_rings(
                vertices,
                faces,
                kernel_corner_rings.RING_UMBRELLA
                if symmetric
                else kernel_corner_rings.RING_UMBRELLA_DIRECTED,
                dtype,
                equal_weight,
            )
            if built is not None:
                return built
            pattern = _named_operator_pattern(faces, n_vertices, operator, rings=False)
        _, _, offsets, columns, run_start, keys, count, _ = pattern
        values = _launch.empty(columns.size, dtype=dtype, device=device)
        _launch.launch(
            kernel_laplacian.LAPLACIAN_ROWS[dtype],
            dim=n_vertices,
            inputs=[
                offsets,
                columns,
                run_start,
                keys,
                wp.int32(count),
                vertices,
                wp.int32(equal_weight),
                wp.int32(symmetric),
                values,
            ],
            device=device,
        )
        return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)
    edges = _entry_edges(vertices, faces, symmetric, edges, validate)
    m = int(edges.shape[0])
    weighting = wp.int32(1 if equal_weight else 0)

    def tally(claims: wp.array[wp.int32], findings: wp.array[wp.int32]) -> None:
        layout = [kernel_array.CSR_FROM_EDGES, edges.flatten(), None, 2, n_vertices, n_vertices]
        _launch.launch(
            kernel_array.count_csr_entries,
            dim=2 * m,
            inputs=[*layout, claims, findings],
            device=device,
        )

    def scatter(
        claims: wp.array[wp.int32], columns: wp.array[wp.int32], values: wp.array[Any]
    ) -> None:
        _launch.launch(
            kernel_laplacian.SCATTER_LAPLACIAN_ENTRIES[dtype],
            dim=m,
            inputs=[edges, vertices, weighting],
            outputs=[claims, columns, values],
            device=device,
        )

    by_rows = csr_by_rows(n_vertices, 2 * m, dtype, device, tally, scatter)
    if by_rows is not None:
        matrix = od.array.bsr_from_csr(n_vertices, n_vertices, *by_rows)
    else:
        # The entries are assembled, never returned, so they are written as their sort keys.
        keys, order = od.array.csr_key_buffers(2 * m, device)
        vals = _launch.empty(2 * m, dtype=dtype, device=device)
        if m > 0:
            _launch.launch(
                kernel_laplacian.LAPLACIAN_KEYS[dtype],
                dim=m,
                inputs=[edges, vertices, weighting, wp.int32(n_vertices)],
                outputs=[keys, order, vals],
                device=device,
            )
        matrix = od.array.csr_from_coo_keys(n_vertices, n_vertices, keys, order, vals)
    if n_vertices > 0 and matrix.nnz > 0:
        _launch.launch(
            kernel_laplacian.ROW_NORMALIZE[matrix.values.dtype],
            dim=n_vertices,
            inputs=[matrix.offsets, matrix.values],
            device=device,
        )
    return matrix


def _entry_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    symmetric: bool,
    edges: odt.Array2dInt32 | None,
    validate: bool,
) -> odt.Array2dInt32:
    """
    Return the edges whose entries [`laplacian_entries`][ordito.laplacian.laplacian_entries] emits.

    Directed: one per triangle edge, matching trimesh's ``edges_to_coo(mesh.edges)``, whatever
    ``edges`` holds. Symmetric: each unique undirected edge, whose two directed pairs match
    trimesh's ``vertex_neighbors`` (every neighbor counted once), taken from ``edges`` (checked
    when ``validate``) or derived from ``faces``.
    """
    if not symmetric:
        return faces_to_edges(faces)
    if edges is None:
        edges, _ = edges_unique(faces, n_vertices=vertices.size, validate=False)
    elif validate and int(edges.shape[0]) > 0:
        n_vertices = vertices.size
        require_indices_below(
            edges, n_vertices, "laplacian_entries: edges must reference vertex indices in"
        )
    return edges


def face_weighted_laplacian(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], dtype: type[odt.Block] = wp.float32
) -> odt.BsrMatrix[odt.Block]:
    """
    Row-normalized averaging operator weighting each neighbour by the faces on its edge.

    The stencil a face-by-face accumulation gives -- MeshLab's coordinate Laplacian smoothing and
    unsharp mask use it -- as opposed to [`laplacian`][ordito.laplacian.laplacian]'s plain 1-ring
    mean. Row ``i`` weights each neighbour by the number of faces holding their edge (two on a
    manifold interior edge) and the vertex itself once, then divides by the sum, so an interior
    vertex of degree ``d`` keeps ``1 / (2 d + 1)`` of itself and gives ``2 / (2 d + 1)`` to each
    neighbour. A **rim** vertex, one with an edge on a single face, averages along the rim only:
    its rim neighbours once each and itself twice, so a boundary is smoothed along itself rather
    than pulled inward. Its interior edges are stored as explicit zeros.

    Pass it as ``laplacian_operator=`` to [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    or [`filter_sharpen`][ordito.smoothing.filter_sharpen] to smooth or sharpen as MeshLab's
    ``apply_coord_laplacian_smoothing`` and ``apply_coord_unsharp_mask`` do.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions; only their count is read.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar block type of the assembled matrix: ``wp.float32`` (default) or ``wp.float64``.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` square row-stochastic matrix in 1x1-block BSR form on
        ``vertices.device``. A vertex no face references has an empty row, so the filters leave it
        in place.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`laplacian`][ordito.laplacian.laplacian]
    [`graph_laplacian`][ordito.laplacian.graph_laplacian]
    [`ordito.smoothing.filter_laplacian`][]

    Examples
    --------
    Every vertex of an icosahedron has five neighbours, so it keeps an eleventh of itself; every
    row still sums to one:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=0)
    A = od.laplacian.face_weighted_laplacian(vertices, faces)
    ones = wp.full(A.shape[0], 1.0, dtype=wp.float32)
    print(np.allclose((A @ ones).numpy(), 1.0))  # True
    first = wp.array(np.eye(A.shape[0], dtype=np.float32)[0], dtype=wp.float32)
    print(f"{(A @ first).numpy()[0]:.4f}")  # 0.0909
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    n_vertices = vertices.size
    device = vertices.device
    if faces.size == 0:
        return od.array.empty_square_bsr(n_vertices, dtype, device)
    built = _umbrella_from_corner_rings(
        vertices, faces, kernel_corner_rings.RING_FACE_WEIGHTED, dtype
    )
    if built is not None:
        return built
    # The cotangent operator's pattern: an edge's run of sorted keys holds one key per face on it,
    # which is the weight, and every referenced vertex has its diagonal slot.
    offsets, columns, run_start, keys, count, _ = _mesh_operator_pattern(
        faces, n_vertices, rings=False
    )
    values = _launch.empty(columns.size, dtype=dtype, device=device)
    _launch.launch(
        kernel_laplacian.FACE_WEIGHTED_LAPLACIAN_ROWS[dtype],
        dim=n_vertices,
        inputs=[offsets, columns, run_start, keys, wp.int32(count), values],
        device=device,
    )
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


def graph_laplacian(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], dtype: type[odt.Block] = wp.float32
) -> odt.BsrMatrix[odt.Block]:
    """
    Combinatorial (graph) Laplacian ``L = A - diag(deg)`` from mesh connectivity.

    Builds the sparse ``(n_vertices, n_vertices)`` matrix with unit off-diagonal weights on every
    undirected edge and the negated vertex degree on the diagonal, ignoring geometry. Mirrors
    libigl's uniform-weight ``igl::harmonic`` variant (``L = A - diag(rowsum(A))`` from
    ``igl::adjacency_matrix``). Diagonal entries are **negative** (each row sums to zero), so ``-L``
    is positive semi-definite — the same sign convention as
    [`cotmatrix`][ordito.laplacian.cotmatrix]. This is the operator behind the Tutte embedding
    [`tutte`][ordito.parametrization.tutte], whose interior block ``-L_uu = diag(deg) - A`` is a
    diagonally dominant M-matrix (hence positive definite for a well-posed Dirichlet problem).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Only the count and device are used; positions do
        not affect the uniform weights.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar block type of the assembled matrix: ``wp.float32`` (default) or ``wp.float64``. Use
        ``wp.float64`` for the higher-power Tutte operator in
        [`tutte`][ordito.parametrization.tutte].

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` square combinatorial Laplacian in 1x1-block BSR form on
        ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`laplacian`][ordito.laplacian.laplacian]
    [`tutte`][ordito.parametrization.tutte]

    Examples
    --------
    A cube's 8 vertices and 18 edges give ``8 + 2 * 18`` stored entries, and every row sums to zero:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    L = od.laplacian.graph_laplacian(vertices, faces)
    print(L.shape, L.nnz_sync())  # (8, 8) 44
    ones = wp.full(L.shape[0], 1.0, dtype=wp.float32)
    print(np.abs((L @ ones).numpy()).max())  # 0.0
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    n_vertices = vertices.size
    n_faces = faces.size // 3
    device = vertices.device

    if n_faces == 0:
        return od.array.empty_square_bsr(n_vertices, dtype, device)

    built = _umbrella_from_corner_rings(vertices, faces, kernel_corner_rings.RING_GRAPH, dtype)
    if built is not None:
        return built
    # ``A - diag(deg)`` with ``A`` the unit-weight adjacency of ``igl::adjacency_matrix``: the mesh
    # pattern with every vertex's diagonal (an unreferenced vertex keeps a zero one), and one row
    # kernel writing the ones and minus their count.
    offsets, columns, _, _, _, _ = _mesh_operator_pattern(
        faces, n_vertices, diagonal="all", rings=False
    )
    values = _launch.empty(columns.size, dtype=dtype, device=device)
    _launch.launch(
        kernel_laplacian.GRAPH_LAPLACIAN_ROWS[dtype],
        dim=n_vertices,
        inputs=[offsets, columns, values],
        device=device,
    )
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


def _umbrella_from_corner_rings(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    operator: int,
    dtype: type,
    equal_weight: bool = True,
) -> odt.BsrMatrix[Any] | None:
    """``_operator_from_corner_rings`` for the operators whose weights are no cotangents."""

    def launch_rows(
        long: bool,
        rings: tuple[wp.array[wp.int32], ...],
        outputs: tuple[wp.array[wp.int32], wp.array[Any]],
    ) -> None:
        corner_offsets, corners, offsets = rings
        table = (
            kernel_corner_rings.RING_UMBRELLA_LONG_ROWS
            if long
            else kernel_corner_rings.RING_UMBRELLA_ROWS
        )
        _launch.launch(
            table[dtype],
            dim=vertices.size,
            inputs=[
                corner_offsets, corners, faces, vertices, wp.int32(equal_weight),
                wp.int32(operator), offsets,
            ],
            outputs=list(outputs),
            device=faces.device,
        )  # fmt: skip

    return _operator_from_corner_rings(faces, vertices.size, operator, dtype, launch_rows)


def _operator_from_corner_rings(
    faces: wp.array[wp.int32],
    n_vertices: int,
    operator: int,
    dtype: type,
    launch_rows: Callable[
        [bool, tuple[wp.array[wp.int32], ...], tuple[wp.array[wp.int32], wp.array[Any]]], None
    ],
) -> odt.BsrMatrix[Any] | None:
    """
    Build a vertex operator from each vertex's own corners, or ``None`` where the keys are due.

    ``launch_rows(long, (corner_offsets, corners, offsets), (columns, values))`` launches the
    operator's row kernel of ``kernels/algorithms/corner_rings.py``, or its long rows'.
    """
    rings = _corner_rings(faces, n_vertices, operator)
    if rings is None:
        return None
    passes, corner_offsets, corners, offsets, n_entries = rings
    columns = _launch.empty(n_entries, dtype=wp.int32, device=faces.device)
    values = _launch.empty(n_entries, dtype=dtype, device=faces.device)
    for long in passes:
        launch_rows(long, (corner_offsets, corners, offsets), (columns, values))
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values)


def _corner_rings(
    faces: wp.array[wp.int32], n_vertices: int, operator: int
) -> (
    tuple[tuple[bool, ...], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32], int] | None
):
    """
    List each vertex's corners and lay out an operator's rows, or ``None`` where the keys are due.

    Returns ``(passes, corner_offsets, corners, offsets, n_entries)``: whether each launch the
    row kernels take is the long rows', the corners by vertex and the operator's row bounds. On
    CUDA, from ``_CORNER_RINGS_FROM_FACES``; a vertex of more than ``RING_LONG_CORNERS`` corners
    sends the mesh to the sorted keys (``_mesh_operator_pattern``), whose rows these are bit for
    bit.
    """
    device = faces.device
    if not _corner_rings_fit(faces, n_vertices):
        return None
    if operator == kernel_corner_rings.RING_UMBRELLA_DIRECTED and faces.size > _RINGS_IN_CACHE:
        sampled = (faces.size // 3 - 1) // kernel_corner_rings.FAR_FACE_STRIDE
        far = _launch.zeros(1, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_corner_rings.count_far_faces,
            dim=sampled,
            inputs=[faces, wp.int32(n_vertices)],
            outputs=[far],
            device=device,
        )
        # Readback: whether the faces come in the vertices' order.
        if 4 * int(read_scalar(far)) > sampled:
            return None
    # ``kernels/array.claim_row_slot``'s offsets, then the long rows' two flags.
    buffer = _launch.zeros(n_vertices + 4, dtype=wp.int32, device=device)
    claims = _launch.view(buffer, 0, n_vertices + 2)
    counts = _launch.view(buffer, 2, n_vertices + 2)
    _launch.launch(
        kernel_scatter.count_occurrences, dim=faces.size, inputs=[faces, counts], device=device
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    corners = _launch.empty(faces.size, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_corner_rings.scatter_corners,
        dim=faces.size,
        inputs=[faces, claims, corners],
        device=device,
    )
    corner_offsets = _launch.view(buffer, 0, n_vertices + 1)
    # The entries' offsets, their count at the end, then the flags: one read of all three.
    scanned = _launch.zeros(n_vertices + 3, dtype=wp.int32, device=device)
    entry_counts = _launch.view(scanned, 1, n_vertices + 1)
    _launch.launch(
        kernel_corner_rings.count_ring_entries,
        dim=n_vertices,
        inputs=[corner_offsets, corners, faces, wp.int32(operator)],
        outputs=[entry_counts, _launch.view(scanned, n_vertices + 1, n_vertices + 3)],
        device=device,
    )
    _launch.array_scan(entry_counts, out_array=entry_counts, inclusive=True)
    # Readback: the count sizes the matrix, and the flags say whether any row takes the long rows'
    # pass or is too long for it.
    n_entries, long_rows, too_long = read_values(scanned, n_vertices, 3)
    if too_long:
        return None
    offsets = _launch.view(scanned, 0, n_vertices + 1)
    return (False, True) if long_rows else (False,), corner_offsets, corners, offsets, n_entries


def _corner_rings_fit(faces: wp.array[wp.int32], n_vertices: int) -> bool:
    """Whether ``_corner_rings`` tries a mesh of this size on this device."""
    if not wp.get_device(faces.device).is_cuda or faces.size < 3 * _CORNER_RINGS_FROM_FACES:
        return False
    long_rings = faces.size > kernel_corner_rings.RING_CORNERS * n_vertices
    return not (long_rings and faces.size > _LONG_RINGS_CORNERS)


@overload
def mass_matrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type[wp.float32] = wp.float32,
    *,
    face_areas: wp.array[wp.float32] | wp.array[wp.float64] | None = None,
) -> wp.array[wp.float32]: ...
@overload
def mass_matrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type[wp.float64],
    *,
    face_areas: wp.array[wp.float32] | wp.array[wp.float64] | None = None,
) -> wp.array[wp.float64]: ...
def mass_matrix_entries(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type = wp.float32,
    *,
    face_areas: wp.array[wp.float32] | wp.array[wp.float64] | None = None,
) -> wp.array[wp.float32] | wp.array[wp.float64]:
    """
    Per-vertex barycentric lumped mass: a third of each incident triangle's area.

    Each triangle donates a third of its area to each of its three vertices, so entry ``i`` is
    the summed one-third incident-face area at vertex ``i``. This is the
    ``MASSMATRIX_TYPE_BARYCENTRIC`` lumping; it is the diagonal of
    [`mass_matrix`][ordito.laplacian.mass_matrix].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar type of the returned diagonal: ``wp.float32`` (default) or ``wp.float64``. Request
        ``wp.float64`` to feed a float64 solve (e.g. geodesic heat method, implicit fairing)
        without a downstream recast.
    face_areas
        ``(n_faces,)`` triangle areas
        ([`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]), or ``None``. The
        lumping reads nothing else off ``vertices``, so passing them is the whole geometry pass this
        function would otherwise repeat --
        [`Trimesh.face_areas`][ordito.mesh.Trimesh.face_areas] has them cached.
        ``wp.float32`` or ``wp.float64``, converted to ``dtype`` as it is read.

    Returns
    -------
    wp.array[wp.float32] | wp.array[wp.float64]
        ``(n_vertices,)`` diagonal on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``face_areas`` are not all on one device.
    ValueError
        If ``face_areas`` is given and its length does not match ``faces``' triangle count.

    See Also
    --------
    [`mass_matrix`][ordito.laplacian.mass_matrix]
    [`Trimesh.mass_matrix_entries`][ordito.mesh.Trimesh.mass_matrix_entries]

    Notes
    -----
    This is the diagonal of ``igl::massmatrix`` under ``MASSMATRIX_TYPE_BARYCENTRIC``.

    Reproducible bit for bit on both devices when the areas are computed here or given in
    ``float32``: each vertex sums its faces' ``float32`` areas exactly in ``float64`` -- whatever
    order the device commits them in -- and is divided by three once. Given ``float64`` areas, no
    sum is exact: under the deterministic setting ([`ordito.config`][ordito.config]) each vertex
    sums its thirds in ascending face order over one sort of the faces, and with it off they are
    committed in arrival order, reproducible only to rounding on CUDA.

    Examples
    --------
    The lumped masses sum to the surface area: 6 for the unit cube, close to ``4 * pi`` for a unit
    icosphere:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    mass = od.laplacian.mass_matrix_entries(vertices, faces)
    print(mass.shape, mass.numpy().sum())  # (8,) 6.0
    vertices, faces = od.creation.icosphere(subdivisions=3)
    mass = od.laplacian.mass_matrix_entries(vertices, faces)
    print(f"{mass.numpy().sum():.4f}")  # 12.5065
    ```
    """
    require_same_device(vertices=vertices, faces=faces, face_areas=face_areas)
    n_vertices = vertices.size
    device = vertices.device
    n_faces = faces.size // 3
    if n_faces == 0:
        return _launch.zeros(n_vertices, dtype=dtype, device=device)
    sums = _exact_area_sums(vertices, faces, face_areas)
    if sums is None:
        # ``float64`` areas have no exact ``float64`` sum: rounded thirds, committed atomically,
        # or under the deterministic setting summed in ascending corner order over one stable sort.
        assert face_areas is not None
        if is_deterministic():
            sorted_vertices, corner_order = od.array.sort_and_argsort(
                faces, end_bit=_launch.key_bits(n_vertices)
            )
            mass = _launch.empty(n_vertices, dtype=dtype, device=device)
            _launch.launch(
                kernel_scatter.SUM_SORTED_FACE_THIRDS[face_areas.dtype, dtype],
                dim=n_vertices,
                inputs=[sorted_vertices, corner_order, face_areas, dtype(3.0)],
                outputs=[mass],
                device=device,
            )
            return mass
        mass = _launch.zeros(n_vertices, dtype=dtype, device=device)
        _launch.launch(
            kernel_scatter.SCATTER_FACE_THIRDS[face_areas.dtype, dtype],
            dim=n_faces,
            inputs=[faces, face_areas, dtype(3.0), mass],
            device=device,
        )
        return mass
    # Divided by three once, in the requested precision.
    mass = sums if dtype == wp.float64 else _launch.empty(n_vertices, dtype=dtype, device=device)
    _launch.launch(
        kernel_scatter.SCALE_FACE_SUMS[dtype],
        dim=n_vertices,
        inputs=[sums, wp.float64(3.0), mass],
        device=device,
    )
    return mass


def mass_matrix(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dtype: type[odt.Block] = wp.float32,
    *,
    face_areas: wp.array[wp.float32] | wp.array[wp.float64] | None = None,
) -> odt.BsrMatrix[odt.Block]:
    """
    Diagonal barycentric lumped mass matrix of the mesh.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dtype
        Scalar block type of the assembled matrix: ``wp.float32`` (default) or ``wp.float64``. Use
        ``wp.float64`` when the mass matrix feeds a float64 linear-system solve.
    face_areas
        ``(n_faces,)`` precomputed triangle areas, or ``None``, forwarded to
        [`mass_matrix_entries`][ordito.laplacian.mass_matrix_entries].

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_vertices, n_vertices)`` square diagonal matrix in 1x1-block BSR form on
        ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``face_areas`` are not all on one device.

    See Also
    --------
    [`mass_matrix_entries`][ordito.laplacian.mass_matrix_entries]
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`crouzeix_raviart_massmatrix`][ordito.energies.crouzeix_raviart_massmatrix]
        The edge-based sibling, in [`ordito.energies`][ordito.energies].

    Notes
    -----
    Matches ``igl::massmatrix`` under ``MASSMATRIX_TYPE_BARYCENTRIC``.

    Examples
    --------
    One diagonal entry per vertex, summing to the surface area:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    M = od.laplacian.mass_matrix(vertices, faces)
    print(M.shape, M.nnz_sync())  # (642, 642) 642
    ones = wp.full(M.shape[0], 1.0, dtype=wp.float32)
    print(f"{(M @ ones).numpy().sum():.4f}")  # 12.5065
    ```
    """
    require_same_device(vertices=vertices, faces=faces, face_areas=face_areas)
    n_vertices = vertices.size
    device = vertices.device
    if n_vertices == 0:
        return od.array.empty_square_bsr(0, dtype, device)
    # The diagonal written straight into compressed rows: the values, their columns and offsets in
    # one launch after the area sums, with no diagonal array copied into a matrix.
    offsets = _launch.empty(n_vertices + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(n_vertices, dtype=wp.int32, device=device)
    sums = _exact_area_sums(vertices, faces, face_areas)
    if sums is None:
        # ``mass_matrix_entries`` resolves its return by overload, which a ``Block`` cannot select.
        values = cast(
            "wp.array[odt.Block]",
            mass_matrix_entries(vertices, faces, dtype=cast("type", dtype), face_areas=face_areas),
        )
        _launch.launch(
            kernel_laplacian.diagonal_pattern,
            dim=n_vertices,
            inputs=[],
            outputs=[offsets, columns],
            device=device,
        )
    else:
        values = cast(
            "wp.array[odt.Block]",
            sums if dtype == wp.float64 else _launch.empty(n_vertices, dtype=dtype, device=device),
        )
        _launch.launch(
            kernel_laplacian.MASS_DIAGONAL_ROWS[dtype],
            dim=n_vertices,
            inputs=[sums, wp.float64(3.0)],
            outputs=[offsets, columns, values],
            device=device,
        )
    return od.array.bsr_from_csr(n_vertices, n_vertices, offsets, columns, values, nnz=n_vertices)


def _exact_area_sums(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_areas: wp.array[wp.float32] | wp.array[wp.float64] | None,
) -> wp.array[wp.float64] | None:
    """
    Each vertex's summed incident ``float32`` face areas, exact in ``float64``, or ``None``.

    The same bits whatever order the atomics commit in. ``None`` for ``float64`` ``face_areas``,
    which have no exact ``float64`` sum. Raises ``ValueError`` if ``face_areas`` is not one entry
    a face.
    """
    n_faces = faces.size // 3
    if face_areas is not None and n_faces > 0 and face_areas.size != n_faces:
        raise ValueError(f"face_areas must have length n_faces={n_faces}, got {face_areas.size}")
    if face_areas is not None and face_areas.dtype != wp.float32:
        return None
    sums = _launch.zeros(vertices.size, dtype=wp.float64, device=vertices.device)
    if n_faces > 0:
        _launch.launch(
            kernel_scatter.scatter_face_areas_exact,
            dim=n_faces,
            inputs=[vertices, faces, face_areas, sums],
            device=vertices.device,
        )
    return sums
