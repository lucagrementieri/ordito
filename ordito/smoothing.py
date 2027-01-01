"""
Laplacian smoothing filters, for vertex positions and for per-vertex scalar fields.

Most of the module moves *geometry*: [`filter_laplacian`][ordito.smoothing.filter_laplacian],
[`filter_taubin`][ordito.smoothing.filter_taubin],
[`filter_humphrey`][ordito.smoothing.filter_humphrey],
[`filter_neighborhood_average`][ordito.smoothing.filter_neighborhood_average],
[`filter_mut_dif_laplacian`][ordito.smoothing.filter_mut_dif_laplacian] and
[`filter_implicit_fairing`][ordito.smoothing.filter_implicit_fairing] all diffuse vertex positions
through the same row-stochastic 1-ring operator, differing in the time integration and in what they
do to counteract shrinkage. [`smooth_region`][ordito.smoothing.smooth_region] and its
sharp-boundary variant instead solve a Dirichlet problem over a *region*, holding the rest of the
mesh fixed.

Three functions work on the *normal* field instead of positions, which is what lets them keep a
crease sharp: [`filter_normals`][ordito.smoothing.filter_normals] diffuses face normals with a
crease gate, [`filter_two_step`][ordito.smoothing.filter_two_step] then refits the vertices to
them, and [`filter_sharpen`][ordito.smoothing.filter_sharpen] runs the whole idea backwards to
*sharpen*.

A second group relaxes toward something *other* than a Laplacian residual, which is what lets each
member fix a failure the filters above cannot see:
[`equalize_triangle_areas`][ordito.smoothing.equalize_triangle_areas] evens out triangle areas,
[`relax_keep_volume`][ordito.smoothing.relax_keep_volume] removes the shrinkage locally instead of
rescaling it away at the end, [`relax_approx`][ordito.smoothing.relax_approx] fits a plane or a
quadric to a whole geodesic neighbourhood rather than averaging a 1-ring, and
[`filter_spikes`][ordito.smoothing.filter_spikes] moves only the vertices that fail an angle test.
The first three take a vertex ``mask`` and a ``max_displacement`` bound, so a relaxation can be
confined to where it is wanted and kept within a tolerance of the surface it started from;
``filter_spikes`` needs neither, because the set it touches is the answer to its own test.
[`smooth_region_boundary`][ordito.smoothing.smooth_region_boundary] completes the region trio by
smoothing the region's *rim curve*, where the two above it smooth across the rim or inside it.

**The verb tracks the mechanism, not the group.** ``filter_*`` runs a fixed operator to a schedule
-- an assembled Laplacian, a normal-field pass, a windowed Taubin pair -- so the answer is a
function of the operator and the iteration count. ``relax_*`` iterates against a *geometric*
objective and re-derives its target every pass, which is why those take a ``max_displacement``
bound: nothing in the mechanism keeps the result near the input. ``equalize_triangle_areas`` and
``smooth_region*`` name their objective outright because there is only one of each. By that axis
[`filter_spikes`][ordito.smoothing.filter_spikes] is correctly a ``filter_*``: it runs the same
fixed 1-ring operator, and only its *selection* is geometric.

[`filter_scalar_laplacian`][ordito.smoothing.filter_scalar_laplacian] runs the same operator over a
per-vertex **scalar** field rather than positions. Capping how fast such a field may vary along an
edge -- the other half of turning a raw scalar into a usable sizing field -- is not a smoothing
filter at all but a one-sided Lipschitz projection, and lives in
[`shortest_path_envelope`][ordito.graph.shortest_path_envelope].
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Literal, NamedTuple, TypeAlias, cast, overload

import warp as wp
import warp.optim.linear as wpl

import ordito as od
import ordito.linalg as twl
import ordito.typing as odt
from ordito import _launch, _serial_mesh, laplacian
from ordito._common import (
    MeshPiece,
    accumulate_and_normalize,
    face_neighbor_lists,
    mesh_piece,
    offsets_buffer,
    read_scalar,
    read_values,
    recordable_stream,
    require_same_device,
    scan_count,
    scan_count_checked,
    scoped_capture,
)
from ordito.cholesky import SparseCholesky, sparse_cholesky
from ordito.config import is_deterministic
from ordito.constants import TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import boundary as kernel_boundary
from ordito.kernels import curvature as kernel_curvature
from ordito.kernels import laplacian as kernel_laplacian
from ordito.kernels import measures as kernel_measures
from ordito.kernels import normals as kernel_normals
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels import selection as kernel_selection
from ordito.kernels import smoothing as kernel_smoothing
from ordito.kernels import triangles as kernel_triangles
from ordito.normals import mean_vertex_normals
from ordito.triangles import face_normals_and_areas

# Free-vertex counts between which ``smooth_region`` factors its normal equations (ordered by the
# free vertices' positions, which halves its cost or better) instead of iterating, the first per
# device. ``smooth_region`` on the top of bunny, dragon and lucy, factored over iterated: CUDA
# cotangent 0.37-0.86x from 1 500 to 3 000 free vertices, 0.35-0.48x at 10 000, 0.19-0.32x at
# 100 000, 0.16-0.43x at 300 000; unit 0.75-0.95x, 0.60-0.72x, 0.45-0.65x, 0.87-1.03x; both
# 1.1-1.7x at 500 (but 1.0x on dragon's cotangent). A cap of a regular sphere, which iterates in
# few rounds, 1.15-1.29x at 5 000 and par from 10 000. CPU 0.65-0.83x at 200, 0.17-0.27x at 1 000,
# 0.06x at 22 000. Past the second count the factorization would not fit its memory budget.
_SMOOTH_REGION_FACTOR_FROM_CUDA = 2_000
_SMOOTH_REGION_FACTOR_FROM_CPU = 200
_SMOOTH_REGION_FACTOR_TO = 300_000

# Free-vertex count from which ``smooth_region`` preconditions its normal equations with a V-cycle
# on the free rows' Laplacian (``squared_laplacian_preconditioner(method="multigrid")``) instead of
# the setup-free Chebyshev polynomial.
_SMOOTH_REGION_MULTIGRID_FROM = 30_000

# The V-cycle is built on ``L_ff + (_SMOOTH_REGION_MULTIGRID_SHIFT / n_free) D`` rather than on
# ``L_ff``: a free component with no fixed neighbour (a scan's floating fragment inside the region)
# makes ``L_ff`` singular, and a V-cycle on it diverges. The system pins such a component's rows
# (``kernels/smoothing.normal_equations_values``), but the hierarchy is built over the whole free
# block. The shift sits below the smallest eigenvalue of ``D^-1 L_ff`` on the anchored components,
# which falls as about ``5 / n_free``.
_SMOOTH_REGION_MULTIGRID_SHIFT = 5.0

# The V-cycle form's ``L_ff`` also lifts its diagonal by ``lead`` times ``D`` on the first free
# ring (the free vertices with a fixed neighbour), times ``decay`` every ring inward for
# ``kernels/smoothing.RIM_RINGS`` rings (the rim lift), per weighting as ``(lead, decay)``.
# ``L_ff⁻¹ D² L_ff⁻¹`` inverts the free rows' square but not the rim's own rows, which clamp the
# surface across the rim; their absence sets an iteration floor that grows with the region even
# under exact solves (lucy's top 5 %, unit: 81-87), and the stiffened band stands in for them,
# below that floor. Measured on lucy's top regions, CUDA. A lift on the first ring alone took
# 0.74-0.79x the solve time of none; rings halving from 0.15, 8 deep, 0.34-0.46x (more rings no
# better). Slower decays need more rings and pay more the larger the region: cotangent at
# ``(0.13, 0.6)`` against that halving profile 1.00x / 0.96x / 0.85x on lucy's top 2 / 10 / 25 %;
# unit's iterations by decay 0.5 / 0.6 / 0.65 / 0.7 / 0.75 (32 rings), dragon 37 / 33 / 33 / 35 /
# 39, lucy 2 % 37 / 32 / 30 / 29 / 29, 10 % - / 68 / 65 / 61 / 67, 25 % - / 60 / 57 / 55 / 51, so
# 0.7 is within 1.07x of each size's best. Decays of 0.85 and slower lost at every size, cotangent
# at 0.75 lost 1.07-1.16x below 1 M free. A lift proportional to each ring vertex's weight to the
# rim lost 1.02-1.04x to a flat one.
_SMOOTH_REGION_RIM_UNIT = (0.09, 0.7)
_SMOOTH_REGION_RIM_COTAN = (0.13, 0.6)

# Free-vertex count from which the polynomial form (below ``_SMOOTH_REGION_MULTIGRID_FROM``) takes
# the same rim lift in its factor ``D⁻¹ L_ff``. CUDA harness rows, new/old: ``smooth_region`` on
# bunny (9 k free) 0.69x, bunny_decimated (4 k) 0.85x; but the hole fills' refined patches and
# ``stitch_smooth``'s band (about 1 000 free vertices, thin, so the band is most of the region) lost
# 1.06-1.18x and 2.16x, and sphere_small's 640 free 1.05x.
_SMOOTH_REGION_RIM_POLYNOMIAL_FROM = 4_000

# Free-vertex counts from which ``smooth_region``'s V-cycle form raises its Chebyshev degree
# (``squared_laplacian_preconditioner``'s ``degree``) by one, per weighting: cotangent 3 -> 4, unit
# 2 -> 3. With the rim lift (``_SMOOTH_REGION_RIM``), CUDA, the higher degree's time over the
# lower's: cotangent 1.10x at lucy's top 5 % (701 k free), 0.98x at 1.4 M, 0.88x at 2.1 M, 0.80x
# at 3.5 M, and degree 2 0.94x degree 3 on dragon but 1.9x at 701 k; unit 1.00x at 701 k, 0.77x at
# 3.5 M, and 1.29x on dragon.
_SMOOTH_REGION_CHEBYSHEV_FROM_COTAN = 1_000_000
_SMOOTH_REGION_CHEBYSHEV_FROM_UNIT = 2_500_000

# Free-vertex count from which ``smooth_region_fixed_rim`` preconditions its Dirichlet solve with
# the Jacobi-Chebyshev polynomial instead of Jacobi. On a cap region (the top of a jittered
# icosphere, bunny, dragon), CUDA, Chebyshev/Jacobi wall: 1.31-1.61x at 300-600 free vertices,
# 0.82-0.90x at 1 000, 0.47-0.62x at 1 500 and 0.38-0.50x from 5 000. The hole fills' refined
# patches (1 000 free vertices) lost 1.03-1.11x under it, so the gate sits above them.
_FIXED_RIM_CHEBYSHEV_FROM = 1_500

# Free-vertex count from which ``smooth_region_fixed_rim`` preconditions with the smoothed-
# aggregation V-cycle (``preconditioner="multigrid"``), per device. Its rounds stay at 13-17 where
# the polynomial's grow with the region (35 to 290), but its setup is a fixed cost. Top-of-z cap
# regions, multigrid over the default, CUDA: 21-44 k free 1.22-1.66x, 54-87 k 0.61-0.94x, 109-140 k
# 0.40-0.66x, 701 k 0.15x (lucy's top 5 %, 378 -> 55 ms); CPU: 1.5-2.7 k 1.03-1.20x, 3.6 k 0.75x,
# 4.4-22 k 0.42-0.64x, 109-136 k 0.16x (2026-11-11). Measured once the unanchored components were
# pinned: on dragon's top quarter, singular on its 79 islands, the V-cycle had not converged.
_FIXED_RIM_MULTIGRID_FROM_CUDA = 50_000
_FIXED_RIM_MULTIGRID_FROM_CPU = 3_500

# Free-vertex count from which ``smooth_region_fixed_rim`` factors its system on the CPU, ordered by
# the free vertices' positions, and iterates only where that is refused. Factored over iterated, the
# top of bunny and dragon: 1.4-1.8x at 200, 1.14-1.22x at 500, 0.73-0.77x at 1 000, 0.17-0.3x from
# 2 000 to 20 000. CUDA iterates at every size: 1.4-3x below 20 000, 0.86-1.02x there.
_FIXED_RIM_FACTOR_FROM_CPU = 1_000

# Fraction of the way to the level set each ``smooth_region_boundary`` pass moves. A full step
# overshoots, because the field is rebuilt from the moved positions and the level set moves too.
_ISOLINE_DAMPING = wp.float32(0.75)

# The fixed-point path's step cap, above which a pass solves the assembled system instead: a large
# ``lamb`` pulls the contraction factor towards 1, and the step count grows as ``1 / (1 - q)``.
_IMPLICIT_FIXED_POINT_MAX_STEPS = 400

# Vertices up to which several ``relax_approx`` passes pack the geodesic balls once and reuse them.
# The packed list holds up to ``PER_SOURCE_MAX_NEIGHBORS`` (512) entries a vertex, 4 GiB at this
# count; above it every pass walks again and fits each chunk of balls as the walk leaves it.
_PACKED_BALL_MAX_VERTICES = 1 << 21

# Waves a ``filter_laplacian(method="pyvista")`` sweep issues between two reads of the finished
# count on CUDA, and the fewest a read waits for: a scrambled numbering finishes a sweep in 13-16
# waves, so one read usually ends it; a scan numbering adds its longest increasing path once.
_GAUSS_SEIDEL_WAVE_BATCH = 16
_GAUSS_SEIDEL_MIN_BATCH = 128

# Relative residuals the Mumford-Shah solves stop at (``method="meshlib"``): the face system's and
# the two-step vertex system's. Both are well conditioned whatever the mesh (the face system's
# couplings are at most ``gamma / 2`` against a unit diagonal, the vertex system is ``I + M^T M``),
# so the round count follows the tolerance, and the vertex system is iterated, not factored. Against
# ``1e-10`` solves with the vertex system factored: CUDA 0.25x (sphere_large) to 0.62x
# (happy_buddha), dragon and lucy 0.50x / 0.56x, bunny 1.06x, 5 k faces 0.97x; CPU 0.56x to 0.86x.
# The output moves by its ``float32`` rounding (at most 5.2e-7 of the diagonal), except at a few
# vertices of happy_buddha (4 of 543 k, 2.5e-6), which move by more under a tighter iterated vertex
# solve (5.6e-6 at ``1e-10``): sensitivity to rounding, not a residual; the reference output is as
# far from the old solve there (5.6e-6 at worst on both). Looser lost: a ``1e-6`` face
# tolerance moved ``filter_normals`` 4x as far as this one from its parity reference, a ``1e-6``
# vertex tolerance moved dragon 2e-5. Factoring the vertex system (at a ``1e-6`` face tolerance)
# lost 1.2-2.4x on every mesh but bunny (0.76x) and 5 k faces.
_MUMFORD_SHAH_NORMAL_TOLERANCE = 1e-7
_MUMFORD_SHAH_POINT_TOLERANCE = 1e-8


def filter_laplacian(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lamb: float = 0.5,
    iterations: int = 10,
    implicit_time_integration: bool = False,
    volume_constraint: bool = True,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    method: Literal["jacobi", "trimesh", "pyvista"] = "jacobi",
    edge_angle: float = 15.0,
    rim_smoothing: bool = True,
    mask: wp.array[wp.bool] | None = None,
    weights: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Laplacian mesh smoothing (Vollmer et al.; Desbrun et al. implicit fairing).

    Diffuses each vertex toward the mean of its 1-ring neighbors. With ``implicit_time_integration``
    the diffusion is solved implicitly (backward Euler, unconditionally stable); otherwise an
    explicit forward-Euler step is used (stable for ``lamb <= 1``). Mirrors
    [`trimesh.smoothing.filter_laplacian`][] but returns a new vertex array instead of mutating
    the mesh in place.

    ``method="pyvista"`` moves the vertices one at a time instead, in index order, each toward
    the mean of its neighbours as they stand, so a vertex sees the lower-numbered ones already
    moved in the same pass (a Gauss-Seidel sweep): VTK's ``vtkSmoothPolyDataFilter``
    (``pyvista.PolyData.smooth``) with ``relaxation_factor=lamb`` and ``n_iter=iterations``,
    without feature-edge smoothing. Its neighbours are VTK's: the whole 1-ring of an interior
    vertex; for a vertex on a rim edge or an edge of three or more faces, its two neighbours along
    such edges, unless there are not exactly two, the path through them turns by more than
    ``edge_angle``, or (on a rim) ``rim_smoothing`` is off, in which case it stays fixed. The
    answer depends on the vertex numbering, as VTK's does; the passes run in parallel on CUDA all
    the same.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    lamb
        Diffusion speed. ``0`` leaves the mesh unchanged; larger values smooth faster.
    iterations
        Number of smoothing passes.
    implicit_time_integration
        If ``True`` solve ``((1 + lamb) I - lamb L) V' = V`` each pass. The system is strictly
        diagonally dominant for a row-stochastic ``L``, so it is solved by a fixed-point iteration
        whose step count follows from ``lamb`` and ``L``'s row sums -- ``L`` is not symmetric on a
        mesh with a boundary, so a symmetric Krylov method does not apply -- falling back to
        BiCGSTAB when that count is large or ``L`` is not a contraction. If ``False`` apply the
        explicit step ``V' = V + lamb (L V - V)``. An unreferenced vertex, whose row of ``L`` is
        empty, stays where it is on both paths.
    volume_constraint
        If ``True`` rescale the mesh after each pass to preserve its initial volume, counteracting
        Laplacian shrinkage.
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Autogenerated (uniform weights) when ``None``.
        Must be ``None`` under ``method="pyvista"``, whose neighbours are its own.
    method
        The update.

        - ``"jacobi"`` (default) — every vertex at once, from the previous pass's positions.
        - ``"trimesh"`` — the same as ``"jacobi"``, under the name of the library it
          reproduces ([`trimesh.smoothing.filter_laplacian`][]).
        - ``"pyvista"`` — vertex by vertex in index order, VTK's (see above). Explicit only.

        ``"jacobi"`` is the default because its answer does not depend on how the vertices are
        numbered, and it alone takes the implicit step and a supplied operator: ``"pyvista"`` moves
        each vertex from neighbours already moved in the same pass, so renumbering the mesh changes
        its result.
    edge_angle
        Under ``method="pyvista"``, the largest turn, in degrees, of the path through a rim or
        crowded vertex's two neighbours that still lets it slide along them. Unread otherwise.
    rim_smoothing
        Under ``method="pyvista"``, slide rim vertices along the rim; when off they stay fixed
        (VTK's ``boundary_smoothing``). Unread otherwise.
    mask
        ``(n_vertices,)`` the vertices to smooth: only those it marks move, and a moving vertex
        next to an unmarked one sees it where it is. ``None`` (default) smooths every vertex.
    weights
        ``(n_vertices,)`` each vertex's share of its step, clamped to ``[0, 1]``: 0 holds it in
        place, 1 moves it as unweighted smoothing would. The graded form of ``mask``; pass at most
        one of the two. Either needs ``volume_constraint=False``, since the rescale moves every
        vertex, and is not taken under ``method="pyvista"``. On the implicit path a held vertex
        holds to the solve's tolerance.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``method`` is not ``"jacobi"``, ``"trimesh"`` or ``"pyvista"``, under
        ``method="pyvista"`` if ``implicit_time_integration`` is set or ``laplacian_operator``,
        ``mask`` or ``weights`` is given, if ``mask`` or ``weights`` is given with
        ``volume_constraint``, if both are given, or if either does not have one entry per vertex.
    TypeError
        If ``mask`` is not a ``wp.bool`` array or ``weights`` not a ``wp.float32`` one.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``weights`` are not all on one device.

    See Also
    --------
    [`filter_taubin`][ordito.smoothing.filter_taubin]
    [`filter_humphrey`][ordito.smoothing.filter_humphrey]
    [`filter_implicit_fairing`][ordito.smoothing.filter_implicit_fairing]
    [`trimesh.smoothing.filter_laplacian`][]

    Examples
    --------
    Plain Laplacian smoothing shrinks a closed surface; the default volume constraint rescales
    it back:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    shrunk = od.smoothing.filter_laplacian(vertices, faces, volume_constraint=False)
    print(od.measures.volume(shrunk, faces) < od.measures.volume(vertices, faces))  # True
    kept = od.smoothing.filter_laplacian(vertices, faces)
    print(f"{od.measures.volume(vertices, faces):.3f}")  # 4.153
    print(f"{od.measures.volume(kept, faces):.3f}")  # 4.153
    ```

    VTK's in-place sweep moves a vertex further per pass than the simultaneous step, so the
    surface shrinks faster:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    jacobi = od.smoothing.filter_laplacian(vertices, faces, volume_constraint=False)
    sweep = od.smoothing.filter_laplacian(
        vertices, faces, volume_constraint=False, method="pyvista"
    )
    print(od.measures.volume(sweep, faces) < od.measures.volume(jacobi, faces))  # True
    ```

    A mask smooths only the vertices it marks; the rest do not move:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    top = wp.array(vertices.numpy()[:, 2] > 0.5, dtype=wp.bool)
    smoothed = od.smoothing.filter_laplacian(
        vertices, faces, volume_constraint=False, mask=top
    )
    moved = np.linalg.norm(smoothed.numpy() - vertices.numpy(), axis=1) > 0.0
    print(bool(np.all(moved <= top.numpy())), bool(moved.any()))  # True True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, weights=weights)
    if method not in ("jacobi", "trimesh", "pyvista"):
        raise ValueError(f"method must be 'jacobi', 'trimesh' or 'pyvista', got {method!r}")
    if method == "pyvista" and implicit_time_integration:
        raise ValueError("method='pyvista' is explicit: implicit_time_integration must be False")
    if method == "pyvista" and laplacian_operator is not None:
        raise ValueError(
            "method='pyvista' builds its own neighbours: laplacian_operator must be None"
        )
    region = _check_region(mask, weights, vertices.size)
    if region is not None and method == "pyvista":
        raise ValueError(
            "method='pyvista' builds its own neighbours: mask and weights must be None"
        )
    if region is not None and volume_constraint:
        raise ValueError(
            "mask and weights hold vertices in place, which the volume constraint's rescale of "
            "the whole mesh would move: pass volume_constraint=False"
        )
    # This six-line prologue is shared by five of the filters (here, ``filter_humphrey``,
    # ``filter_taubin``, ``filter_neighborhood_average`` and ``filter_mut_dif_laplacian``), but a
    # shared helper is not worth it: the two halves have no common consumer.
    # ``filter_implicit_fairing`` needs the guard and ``_as_vec3d`` but builds no operator,
    # ``filter_neighborhood_average`` needs the operator built ``symmetric=True``, and a helper
    # returning both would have to hand back an optional operator that three of the six callers
    # immediately unwrap.
    device = vertices.device
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)
    if method == "pyvista":
        # In-place sweeps over VTK's stencils, in ``float64``. The volume rescale reads every
        # vertex after a whole sweep, so with the constraint on the sweeps run one at a time;
        # without it, or on a closed mesh, where one rescale after the last is the same
        # (``_is_closed`` below), they all run in one schedule, where a vertex starts its next sweep
        # as soon as its neighbours allow.
        stencil = _umbrella_stencils(
            vertices, faces, edge_angle, rim_smoothing, crowded_slides=True
        )
        positions = _as_vec3d(vertices)
        factor = wp.float64(lamb)
        if not volume_constraint:
            _gauss_seidel_sweeps(positions, stencil, factor, iterations)
            return _as_vec3(positions)
        several = iterations > 1
        constraint = _anchor_volume(_volume_constraint(faces, device), vertices, certify=several)
        out = _launch.empty(n, dtype=wp.vec3, device=device)
        if several and _is_closed(constraint):
            _gauss_seidel_sweeps(positions, stencil, factor, iterations)
            _apply_volume_constraint(constraint, positions, out=out)
            return out
        # Every sweep runs the first one's schedule, so the later ones issue its waves and read
        # nothing. Recording it costs the first sweep's waves 5-14 %, so a single sweep does not.
        waves = None
        for index in range(iterations):
            waves = _gauss_seidel_sweeps(positions, stencil, factor, 1, waves, record=several)
            _apply_volume_constraint(
                constraint, positions, out=out if index == iterations - 1 else None
            )
        return out

    operator = _averaging_rows(vertices, faces, laplacian_operator, region=region)
    coeff = wp.float64(lamb)
    if not implicit_time_integration and not volume_constraint:
        # Explicit passes with nothing between them: the first reads the ``float32`` input and the
        # last writes the ``float32`` answer.
        return _vec3_passes(
            vertices,
            iterations,
            lambda _index, src, dst: _diffuse_pass(operator, coeff, src, dst),
            serial=_SerialPasses(kernel_smoothing.PASS_DIFFUSE, operator, lamb, lamb),
        )
    fixed_point = _implicit_fixed_point_steps(operator, lamb) if implicit_time_integration else None
    steps, long_rows = (None, False) if fixed_point is None else fixed_point
    # With nothing to anchor, the fixed-point passes start from the ``float32`` input itself: the
    # first pass reads it widened as each entry is read, and its last step writes the ``float64``
    # iterate, so no widening copy is made.
    widen_on_read = steps is not None and not volume_constraint
    # The *initial* volume and centre of mass, captured once here rather than inside the loop --
    # see ``kernel_smoothing.volume_rescale`` for why the rescale has to stay anchored to
    # this one fixed point rather than the mesh's current (already-moved) centre of mass.
    constraint = None
    if volume_constraint:
        certify = (
            laplacian_operator is None
            and not implicit_time_integration
            and iterations >= _CERTIFY_CLOSED_FROM
        )
        constraint = _anchor_volume(_volume_constraint(faces, device), vertices, certify=certify)
        if not implicit_time_integration:
            return _volume_kept_passes(
                vertices, operator, coeff, iterations, constraint, laplacian_operator is None
            )
    positions = (
        _launch.empty(n, dtype=wp.vec3d, device=device) if widen_on_read else _as_vec3d(vertices)
    )

    if steps is not None:
        # ``(1 + lamb) I - lamb L`` is strictly diagonally dominant for a row-stochastic ``L``, so
        # the fixed-point iteration converges at a rate known in advance, symmetric or not -- and
        # the uniform operator is *not* symmetric on a mesh with a boundary, which conjugate
        # gradient needs. So each pass is a fixed number of fused launches with no reduction and
        # no convergence test, the same launch sequence every pass: issued once, then recorded and
        # replayed where the device has graphs.
        scratch = [_launch.empty(n, dtype=wp.vec3d, device=device) for _ in range(2)]
        graph = None
        for index in range(iterations):
            if graph is not None:
                wp.capture_launch(graph)
            elif index > 0 and wp.get_device(device).is_cuda:
                with scoped_capture(device) as capture:
                    _implicit_fixed_point_pass(
                        operator, coeff, steps, long_rows, positions, scratch
                    )
                graph = capture.graph
                assert graph is not None
                wp.capture_launch(graph)
            else:
                source = vertices if widen_on_read and index == 0 else None
                _implicit_fixed_point_pass(
                    operator, coeff, steps, long_rows, positions, scratch, source
                )
            if constraint is not None:
                _apply_volume_constraint(constraint, positions)
    else:
        # The fixed-point step count past its cap, or an operator that is not a contraction: solve
        # the assembled system instead, with a Krylov method that does not need it symmetric --
        # conjugate gradient on this system diverges on a mesh with a boundary at a large ``lamb``.
        # ``nnz_sync()``, never ``operator.nnz``: after ``bsr_from_triplets`` the ``nnz`` field is
        # a stale cache holding the triplet *capacity* it was handed, duplicates included, and
        # only a ``nnz_sync()`` repairs it (no other operation does, so whether ``nnz`` reads
        # correctly depends on unrelated earlier code). The uniform default is duplicate-free so
        # the two agree there, but a caller-supplied ``cotmatrix`` operator can overshoot it, and
        # that gap in these ``wp.empty`` buffers would reach ``bsr_from_triplets`` uninitialized.
        # Out-of-range garbage indices are dropped silently, but any landing in ``[0, n)``
        # accumulate a garbage value into a real entry. One host readback per call, not per pass.
        if isinstance(operator, _OperatorRows):
            operator = _resolved_operator(vertices, faces, None, region=region)
        nnz = operator.nnz_sync()
        rows, cols, vals = od.array.triplet_buffers(nnz + n, wp.float64, device)
        _launch.launch(
            kernel_smoothing.implicit_laplacian_triplets,
            dim=n,
            inputs=[
                operator.offsets,
                operator.columns,
                operator.values,
                wp.float64(lamb),
                wp.int32(nnz),
                rows,
                cols,
                vals,
            ],
            device=device,
        )
        system = od.array.csr_from_triplets(n, n, rows, cols, vals)
        preconditioner = wpl.preconditioner(system, "diag")
        components = _component_columns(n, device)
        solutions = _component_columns(n, device)
        component_rows = [odt.as_dense(components[column]) for column in range(3)]
        solution_rows = [odt.as_dense(solutions[column]) for column in range(3)]
        for _ in range(iterations):
            _launch.map(kernel_smoothing.extract_components, positions, out=component_rows)
            # Seeded with the right-hand side, which is the current position component.
            _launch.copy(solutions, components)
            for column in range(3):
                with recordable_stream(device):
                    wpl.bicgstab(
                        system,
                        component_rows[column],
                        solution_rows[column],
                        tol=twl.CG_TOLERANCE,
                        atol=0.0,
                        maxiter=10 * n,
                        M=preconditioner,
                    )
            _launch.map(
                kernel_smoothing.combine_components,
                solution_rows[0],
                solution_rows[1],
                solution_rows[2],
                out=positions,
            )
            if constraint is not None:
                _apply_volume_constraint(constraint, positions)

    return _as_vec3(positions)


# Passes from which ``filter_laplacian`` asks whether the mesh is closed, to rescale it once: the
# hash of every edge and the readback cost an open mesh about what two passes' rescales do.
_CERTIFY_CLOSED_FROM = 4


def _volume_kept_passes(
    vertices: wp.array[wp.vec3],
    operator: _Averaging,
    coeff: wp.float64,
    iterations: int,
    constraint: _VolumeConstraint,
    averages: bool,
) -> wp.array[wp.vec3]:
    """
    Run ``filter_laplacian``'s explicit passes, each rescaled to the anchored volume.

    ``averages`` says every row of the operator sums to one. A pass and a rescale about a fixed
    point then give the same positions in either order. On a closed mesh the volume moves with the
    cube of a scale wherever the centre is, so the last pass's volume alone sets the product of the
    rescales, and one stands for all (the anchor was asked to ``certify`` from
    ``_CERTIFY_CLOSED_FROM`` passes). With a boundary each pass's volume is needed, but on CUDA the
    next pass applies the rescale as it writes. The first pass reads the ``float32`` input and the
    last rescale writes the ``float32`` answer.
    """
    n, device = vertices.size, vertices.device
    rescale_once = averages and iterations >= _CERTIFY_CLOSED_FROM and _is_closed(constraint)
    rescale_as_written = averages and wp.get_device(device).is_cuda
    buffers = _launch.carve(wp.vec3d, (n,) * min(2, iterations), device)
    _diffuse_pass(operator, coeff, vertices, buffers[0])
    for index in range(1, iterations):
        source, target = buffers[(index - 1) % 2], buffers[index % 2]
        if rescale_once:
            _diffuse_pass(operator, coeff, source, target)
        elif rescale_as_written:
            _measure_volume(constraint, source)
            _launch.launch(
                kernel_smoothing.diffuse_rescaled_pass,
                dim=n,
                inputs=[
                    operator.offsets,
                    operator.columns,
                    operator.values,
                    source,
                    coeff,
                    constraint.state,
                ],
                outputs=[target],
                device=device,
            )
        else:
            _apply_volume_constraint(constraint, source)
            _diffuse_pass(operator, coeff, source, target)
    out = _launch.empty(n, dtype=wp.vec3, device=device)
    _apply_volume_constraint(constraint, buffers[(iterations - 1) % 2], out=out)
    return out


def _implicit_fixed_point_steps(operator: _Averaging, lamb: float) -> tuple[int, bool] | None:
    """
    Count the steps of ``x' = (b + lamb L x) / (1 + lamb)`` bounding the error at the tolerance.

    Returned with whether ``L`` has a long row (``kernels/array.csr_row_long``), which the same
    pass over the rows finds and which picks the step kernel.

    The iteration contracts by ``q = lamb ||L||_inf / (1 + lamb)`` in the infinity norm, and
    ``||x*||_inf <= ||b||_inf`` for a row-stochastic ``L``, so from ``x_0 = b`` the error after
    ``k`` steps is at most ``2 q^k ||b||_inf``. ``None`` when ``L`` is not a contraction at this
    ``lamb`` (a caller-supplied operator whose rows sum past 1) or the count passes the cap.
    """
    n_rows = operator.offsets.size - 1
    device = operator.offsets.device
    norm = _launch.zeros(2, dtype=wp.float64, device=device)
    if n_rows > 0:
        rows_per_block, blocks = kernel_reduce.spanned_blocks_1d(n_rows, device)
        _launch.launch_tiled(
            kernel_smoothing.operator_max_row_abs_sum,
            dim=[blocks],
            inputs=[operator.offsets, operator.values, wp.int32(rows_per_block)],
            outputs=[norm],
            block_dim=TILE_1D,
            device=device,
        )
    # The step count and the step kernel are host control flow, so the norm and the long-row flag
    # are read back, together.
    norm_value, long_flag = read_values(norm, 0, 2)
    long_rows = float(long_flag) > 0.0
    if operator.values is None:
        norm_value = 1.0
    contraction = lamb * float(norm_value) / (1.0 + lamb)
    if contraction <= 0.0:
        # ``lamb == 0``: the system is the identity and two steps reproduce ``b`` exactly.
        return 2, long_rows
    if contraction >= 1.0:
        return None
    steps = math.ceil(math.log(0.5 * twl.CG_TOLERANCE) / math.log(contraction))
    # At least two, so the last step never reads the buffer it writes.
    return (max(steps, 2), long_rows) if steps <= _IMPLICIT_FIXED_POINT_MAX_STEPS else None


def _implicit_fixed_point_pass(
    operator: _Averaging,
    coeff: wp.float64,
    steps: int,
    long_rows: bool,
    positions: wp.array[wp.vec3d],
    scratch: list[wp.array[wp.vec3d]],
    start: wp.array[wp.vec3] | None = None,
) -> None:
    """
    One backward-Euler pass in place: ``steps`` fixed-point steps from ``positions`` itself.

    Given ``start``, the pass is from ``start`` instead, which its steps read widened, and the last
    writes ``positions`` (which they never read). With ``long_rows`` the steps take the kernel that
    walks a long row with a block's lanes.
    """
    rhs: _Positions = positions if start is None else start
    if wp.get_device(positions.device).is_cpu:
        # The CPU device runs a launch's threads one after another: the same steps and rotation
        # in one launch (``implicit_laplacian_steps_serial``), to the bit.
        _launch.launch(
            kernel_smoothing.IMPLICIT_LAPLACIAN_STEPS_SERIAL[rhs.dtype],
            dim=1,
            inputs=[operator.offsets, operator.columns, operator.values, coeff, steps, rhs],
            outputs=[*scratch, positions],
            device=positions.device,
        )
        return
    rows_per_block = int(kernel_smoothing.IMPLICIT_ROWS_PER_BLOCK)
    for step in range(steps):
        source = rhs if step == 0 else scratch[(step - 1) % 2]
        target = positions if step == steps - 1 else scratch[step % 2]
        inputs = [operator.offsets, operator.columns, operator.values, coeff, rhs, source]
        if long_rows:
            _launch.launch_tiled(
                kernel_smoothing.IMPLICIT_LAPLACIAN_STEP_LONG_ROWS[rhs.dtype, source.dtype],
                dim=[-(-positions.size // rows_per_block)],
                inputs=inputs,
                outputs=[target],
                block_dim=rows_per_block,
                device=positions.device,
            )
        else:
            _launch.launch(
                kernel_smoothing.IMPLICIT_LAPLACIAN_STEP[rhs.dtype, source.dtype],
                dim=positions.size,
                inputs=inputs,
                outputs=[target],
                device=positions.device,
            )


def _gauss_seidel_sweeps(
    positions: wp.array[wp.vec3d],
    stencil: tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.vec2i]],
    factor: wp.float64,
    sweeps: int,
    waves: int | None = None,
    *,
    record: bool = False,
) -> int | None:
    """
    Run ``sweeps`` in-place sweeps over ``positions``, serially on the CPU, as waves on CUDA.

    The wavefront does more work than the serial order (every wave visits every vertex), which a
    CPU thread pays in full, so the CPU device runs the plain loop; both compute the same values.
    The wave count is the dataflow's critical path: 13-16 waves a sweep on a scrambled numbering,
    and on a scan's its longest increasing neighbour path plus about 17 a sweep (dragon: 1 301
    waves for 10 sweeps). Waves are issued in batches and the finished count read after each; a
    wave past the fixpoint changes nothing.

    The schedule depends on the stencil and ``sweeps`` alone, so under ``record`` the waves record
    its length and the call returns it (on CUDA; ``None`` otherwise), and a later call over both
    passes it as ``waves`` and issues exactly that many with no readback.
    """
    device = wp.get_device(positions.device)
    n = positions.size
    if device.is_cpu:
        _launch.launch(
            kernel_smoothing.gauss_seidel_sweeps,
            dim=1,
            inputs=[positions, *stencil, factor, sweeps],
            device=device,
        )
        return None
    # The sweep counts' ping-pong with the waves run in a trailing slot (written whole by the
    # start), and the finished count and the number of waves that finished it, zeroed.
    counts, spare, done = _launch.carve(wp.int32, (n + 1, n + 1, 2), device, zeroed=True)
    _launch.launch(
        kernel_smoothing.gauss_seidel_wave_start,
        dim=n,
        inputs=[stencil[2], sweeps],
        outputs=[counts, done],
        device=device,
    )
    known = waves is not None
    wave = (
        kernel_smoothing.gauss_seidel_wave_counted
        if record and not known
        else kernel_smoothing.gauss_seidel_wave
    )
    batch = (
        waves
        if waves is not None
        else max(_GAUSS_SEIDEL_WAVE_BATCH * sweeps, _GAUSS_SEIDEL_MIN_BATCH)
    )
    while True:
        for _ in range(batch):
            _launch.launch(
                wave,
                dim=n,
                inputs=[positions, counts, *stencil, factor, sweeps],
                outputs=[done, spare],
                device=device,
            )
            counts, spare = spare, counts
        if known:
            return waves
        # Readback: the wave count is the numbering's critical path, known once it has run.
        if not record:
            if read_scalar(done, 0) == n:
                return None
            continue
        finished, length = read_values(done, 0, 2)
        if finished == n:
            # No wave finishes a vertex when every one is fixed: the start counted them all.
            return length


def inflate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    pressure: float,
    *,
    iterations: int = 3,
    pre_smooth: bool = True,
    gradual: bool = True,
    lamb: float = 0.5,
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> wp.array[wp.vec3]:
    """
    Inflate a surface under uniform pressure: normal displacement alternating with smoothing.

    The "balloon" flow. Each pass moves every vertex along its own
    [`vertex_normals`][ordito.normals.vertex_normals] at ``weighting="area"`` and then relaxes
    with one Laplacian pass, which is what keeps the triangles from shearing as the surface grows.
    Uses of it: puffing a thin shell out to a printable thickness, opening a collapsed scan, and
    supplying a starting surface a fitting loop can shrink back onto data.

    Like any displacement along vertex normals it can fold the surface at a sharp vertex, one with
    an incident face turned more than 90 degrees from its normal;
    [`ordito.validation.face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask]
    names the faces.

    ``pressure`` is an absolute distance per pass, in the mesh's own units, so scale it off
    something intrinsic -- a fraction of the mean edge length is the usual choice. With ``gradual``
    pass ``k`` of ``n`` uses ``pressure * (k + 1) / n`` rather than the full amount, which is
    gentler on a mesh with fine triangles: the early passes let the relaxation redistribute
    before the later ones push hard.

    !!! note "Not the implicit formulation"
        The reference inflations displace and then solve an *implicit* Laplacian system, where
        this runs one explicit pass -- so the two produce different surfaces from the same
        ``pressure``, and the tests compare the properties an inflation must have (volume grows,
        the displacement is normal-aligned) rather than positions. Pass the result through
        [`filter_implicit_fairing`][ordito.smoothing.filter_implicit_fairing] if you want that
        formulation; it costs a conjugate-gradient solve per pass, which is why it is not the
        default here.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    pressure
        Distance to move along the normal per pass. Negative deflates.
    iterations
        Number of displace-and-relax passes.
    pre_smooth
        Run one relaxation pass *before* the first displacement. Worth it on a noisy input, where
        the normals are what the noise corrupts and displacing along them amplifies it.
    gradual
        Ramp the pressure linearly across the passes instead of applying it in full each time.
    lamb
        Relaxation strength of each Laplacian pass, as
        [`filter_laplacian`][ordito.smoothing.filter_laplacian] takes it.
    vertex_faces
        ``(3 * n_faces,)`` and ``(n_vertices + 1,)`` optional precomputed
        [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency] as
        ``(vertex_faces, offsets)``. Depends on the connectivity alone -- which this flow never
        changes -- so one CSR serves every call over the same mesh, and
        [`Trimesh.vertex_face_adjacency`][ordito.mesh.Trimesh.vertex_face_adjacency] has it cached.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` inflated positions on ``vertices.device``. The connectivity is untouched,
        so ``faces`` remains valid.

    Raises
    ------
    ValueError
        If ``iterations`` is negative.
    RuntimeError
        If ``vertices``, ``faces`` and ``vertex_faces`` are not all on one device.

    See Also
    --------
    [`offset_mesh`][ordito.levelset.offset_mesh]
        The *exact* outward offset, through a signed distance field -- it changes the connectivity
        and cannot self-intersect, where this keeps the mesh and can.
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
        The relaxation half of each pass.
    [`thicken_mesh`][ordito.levelset.thicken_mesh]
        Turns a surface into a solid shell, which is the other way to give it thickness.

    Examples
    --------
    A positive pressure grows a sphere:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    inflated = od.smoothing.inflate(vertices, faces, 0.05)
    print(od.measures.volume(inflated, faces) > od.measures.volume(vertices, faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, vertex_faces=vertex_faces)
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    device = faces.device
    n_vertices = vertices.size
    if n_vertices == 0 or faces.size == 0 or iterations == 0:
        return _launch.clone(vertices)

    # The relaxation operator is built once: ``filter_laplacian`` builds the uniform operator per
    # call, and at ``equal_weight=True`` that operator is the mesh's topology, which no pass
    # changes.
    #
    # Each pass is the displacement and then one ``filter_laplacian`` pass with its volume
    # constraint, written out so that nothing is allocated per pass: the displacement gathers each
    # vertex's normal over its corners, and every buffer and the constraint's device state are
    # reused. Same arithmetic as the composed calls, up to the normal sums' order. Both passes read
    # the corners listed by vertex, or under a fixed order of summation (``_averaging_rows``), or
    # with ``vertex_faces`` given, the matrix and that table.
    operator: _Averaging
    preceding = None
    if vertex_faces is None and (not is_deterministic() or wp.get_device(device).is_cpu):
        operator, preceding = _corner_rows(faces, n_vertices, both_sides=True)
    else:
        operator = _averaging_rows(vertices, faces, None)
        if vertex_faces is None:
            vertex_faces = od.adjacency.vertex_face_adjacency(faces, n_vertices=n_vertices)
    positions = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    displaced = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    wide, diffused = _launch.carve(wp.vec3d, (n_vertices, n_vertices), device)
    constraint = _volume_constraint(faces, device, anchors=iterations + int(pre_smooth))
    coeff = wp.float64(lamb)

    def relax(constraint: _VolumeConstraint, anchor: wp.array[wp.vec3]) -> _VolumeConstraint:
        # One ``filter_laplacian`` pass of ``wide`` (``anchor`` widened) into ``positions``: the
        # constraint anchored to it, one diffusion pass, rescaled and narrowed as it is written.
        constraint = _anchor_volume(constraint, anchor)
        _diffuse_pass(operator, coeff, wide, diffused)
        _apply_volume_constraint(constraint, diffused, out=positions)
        return constraint

    # Without the pre-smoothing pass the first displacement reads the input itself.
    current = vertices
    if pre_smooth:
        od.array.copyto(wide, vertices)
        constraint = relax(constraint, vertices)
        current = positions
    for step in range(iterations):
        amount = pressure * (step + 1) / iterations if gradual else pressure
        if vertex_faces is None:
            kernel = kernel_smoothing.inflate_displace_by_corners
            table = [operator.offsets, operator.columns, preceding]
        else:
            kernel = kernel_smoothing.inflate_displace
            table = [faces, vertex_faces[1], vertex_faces[0]]
        _launch.launch(
            kernel,
            dim=n_vertices,
            inputs=[current, *table, wp.float32(amount)],
            outputs=[displaced, wide],
            device=device,
        )
        constraint = relax(constraint, displaced)
        current = positions
    return positions


def filter_humphrey(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    alpha: float = 0.1,
    beta: float = 0.5,
    iterations: int = 10,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    method: Literal["vollmer", "trimesh", "meshlab"] = "vollmer",
    mask: wp.array[wp.bool] | None = None,
    weights: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Laplacian smoothing with Humphrey (HC) filtering (Vollmer et al.).

    Each pass performs a Laplacian smoothing step and then pushes the vertices partway back
    toward their original and pre-smoothing positions, strongly reducing the shrinkage of plain
    Laplacian smoothing. Mirrors [`trimesh.smoothing.filter_humphrey`][].

    With ``q = L v`` the smoothed positions and ``b = q - (alpha * o + (1 - alpha) * v)`` the
    correction, ``o`` the input positions, a pass writes ``q - (beta * b + (1 - beta) * L b)``.
    ``method="meshlab"`` writes ``q - beta * b + (1 - beta) * L b`` instead, adding the
    neighbours' mean correction where Vollmer et al. subtract it: that is MeshLab's
    ``apply_coord_hc_laplacian_smoothing``, which is this method at ``alpha=0``, ``beta=0.5`` and
    one pass per filter call.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    alpha
        Shrinkage control in ``[0, 1]``: ``0`` ignores the original positions, ``1`` disables
        smoothing.
    beta
        Correction aggressiveness in ``[0, 1]``: ``0`` disables smoothing, ``1`` is most aggressive.
    iterations
        Number of smoothing passes.
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Autogenerated (uniform weights) when ``None``:
        trimesh's directed 1-ring under ``method="vollmer"``, under which a rim vertex averages
        one of its two rim neighbours, and the symmetric 1-ring (``symmetric=True``), MeshLab's,
        under ``method="meshlab"``. The two agree on a closed mesh.
    method
        The update.

        - ``"vollmer"`` (default) — Vollmer et al.'s, as trimesh implements it.
        - ``"trimesh"`` — the same as ``"vollmer"``, under the name of the library it
          reproduces ([`trimesh.smoothing.filter_humphrey`][]).
        - ``"meshlab"`` — MeshLab's, with the sign of the neighbours' term reversed (see above).

        ``"vollmer"`` is the default because it is the update Vollmer et al. derive, whose second
        step pushes each vertex back against the shrinkage of the first; MeshLab's adds the
        neighbours' mean correction where the derivation subtracts it.
    mask
        ``(n_vertices,)`` the vertices to smooth: only those it marks move, and a moving vertex
        next to an unmarked one sees it where it is. ``None`` (default) smooths every vertex.
    weights
        ``(n_vertices,)`` each vertex's share of its step, clamped to ``[0, 1]``: 0 holds it in
        place, 1 moves it as unweighted smoothing would. The graded form of ``mask``; pass at most
        one of the two. A weight scales both the smoothing step and the push back.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``method`` is not ``"vollmer"``, ``"trimesh"`` or ``"meshlab"``, if ``mask`` and
        ``weights`` are both given, or if either does not have one entry per vertex.
    TypeError
        If ``mask`` is not a ``wp.bool`` array or ``weights`` not a ``wp.float32`` one.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``weights`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`trimesh.smoothing.filter_humphrey`][]

    Examples
    --------
    HC smoothing loses less volume than the plain Laplacian filter it corrects:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    humphrey = od.smoothing.filter_humphrey(vertices, faces)
    laplacian = od.smoothing.filter_laplacian(vertices, faces, volume_constraint=False)
    print(od.measures.volume(humphrey, faces) > od.measures.volume(laplacian, faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, weights=weights)
    if method not in ("vollmer", "trimesh", "meshlab"):
        raise ValueError(f"method must be 'vollmer', 'trimesh' or 'meshlab', got {method!r}")
    region = _check_region(mask, weights, vertices.size)
    device = vertices.device
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)

    meshlab = method == "meshlab"
    operator = (
        _symmetric_rows(vertices, faces, laplacian_operator, region=region)
        if meshlab
        else _averaging_rows(vertices, faces, laplacian_operator, region=region)
    )
    # ``L.v`` and ``b``, then (CPU, below) the passes' two ``float64`` buffers: one allocation.
    serial = iterations >= 2 and wp.get_device(device).is_cpu
    lv, b, *scratch = _launch.carve(
        wp.vec3d, (n, n, *((n,) * min(2, iterations - 1) if serial else ())), device
    )
    alpha64 = wp.float64(alpha)
    beta64 = wp.float64(beta)
    sign64 = wp.float64(-1.0 if meshlab else 1.0)
    rows = (operator.offsets, operator.columns, operator.values)

    def humphrey_pass(_index: int, src: _Positions, dst: _Positions) -> None:
        # Two launches rather than four: each applies the operator in the thread that consumes its
        # row. ``lv`` still crosses between them -- the update needs ``L.v`` *and* ``L.b`` -- but
        # ``L.b`` never leaves a register. ``src`` doubles as the previous-iterate ``q`` (it is
        # only read this pass), and the input ``vertices`` is the ``original`` every pass reads.
        _launch.launch(
            kernel_smoothing.HUMPHREY_RESIDUAL_PASS[src.dtype],
            dim=n,
            inputs=[*rows, src, vertices, alpha64],
            outputs=[lv, b],
            device=device,
        )
        _launch.launch(
            kernel_smoothing.HUMPHREY_UPDATE_PASS[dst.dtype],
            dim=n,
            inputs=[*rows, lv, b, beta64, sign64],
            outputs=[dst],
            device=device,
        )

    if serial:
        # The CPU device runs a launch's threads one after another: every pass in one launch
        # (``humphrey_passes_serial``), ``_vec3_passes``' rotation and the pass kernels' rows, to
        # the bit.
        out = _launch.empty(n, dtype=wp.vec3, device=device)
        _launch.launch(
            kernel_smoothing.humphrey_passes_serial,
            dim=1,
            inputs=[*rows, vertices, alpha64, beta64, sign64, iterations],
            outputs=[lv, b, scratch[0], scratch[-1], out],
            device=device,
        )
        return out
    return _vec3_passes(vertices, iterations, humphrey_pass)


@overload
def filter_spikes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    min_angle_sum: float,
    *,
    max_iter: int = 10,
    return_count: Literal[False] = False,
) -> wp.array[wp.vec3]: ...
@overload
def filter_spikes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    min_angle_sum: float,
    *,
    max_iter: int = 10,
    return_count: Literal[True],
) -> tuple[wp.array[wp.vec3], int]: ...
def filter_spikes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    min_angle_sum: float,
    *,
    max_iter: int = 10,
    return_count: bool = False,
) -> wp.array[wp.vec3] | tuple[wp.array[wp.vec3], int]:
    """
    Pull needle-like vertices back onto the surface, leaving every other vertex untouched.

    A *spike* is a vertex whose incident corner angles sum to less than ``min_angle_sum``. On a
    flat surface that sum is ``2 * pi``; the sharper the cone, the smaller it gets, and a vertex on
    a thin needle -- the classic scan and reconstruction artifact -- has a sum near zero. So the
    threshold is read in radians against a full turn, and a value like ``0.5 * pi`` selects
    genuinely degenerate cones while leaving ordinary sharp features alone.

    Each pass replaces the flagged vertices by the average of their closed 1-rings and **nothing
    else moves**: this is not a smoothing filter restricted to a region, it is a repair that touches
    only the vertices that fail the test. Flattening a spike changes its neighbours' angle sums, so
    the pass repeats -- a needle whose base is itself spiky needs more than one -- and stops as soon
    as a pass finds none.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    min_angle_sum
        Angle-sum threshold in radians. A vertex is a spike when its incident angles sum below it.
        Compare against ``2 * pi``, the flat value.
    max_iter
        Cap on the number of passes.
    return_count
        If ``True``, also return ``flattened``.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` repaired positions on ``vertices.device``. Connectivity is untouched, so
        ``faces`` stays valid.
    flattened : int, optional
        Present when ``return_count=True``. How many vertex moves were made, summed over the passes
        -- so a vertex fixed twice counts twice, which makes it a report rather than a count of
        anything in the output. Zero means nothing was flagged and the buffer is the input's. The
        pass loop stops itself as soon as a pass finds no spike, so the default return is a bare
        position buffer that drops into a filter chain like every other function here.

    Raises
    ------
    ValueError
        If ``max_iter`` is negative.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`filter_neighborhood_average`][ordito.smoothing.filter_neighborhood_average]
        The unrestricted version of the move this makes, over every vertex.
    [`vertex_defects`][ordito.curvature.vertex_defects]
        ``2 * pi`` minus the same angle sum, which is what the threshold is read against.
    [`validation.face_defective_mask`][ordito.validation.face_defective_mask]
        Flags the *faces* a spike produces, where this flags the vertex itself.

    Examples
    --------
    A vertex of a sphere pulled out to three times the radius is a spike; it is moved to the
    average of its closed 1-ring, and no other vertex moves:

    ```python
    import math

    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    spiky = vertices.numpy()
    spiky[0] *= 3.0
    spiky = wp.array(spiky, dtype=wp.vec3)
    repaired, flattened = od.smoothing.filter_spikes(
        spiky, faces, 0.5 * math.pi, return_count=True
    )
    print(flattened)  # 1
    print(f"{float((repaired.numpy()[0] ** 2).sum() ** 0.5):.2f}")  # 1.30
    print((repaired.numpy()[1:] == spiky.numpy()[1:]).all())  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if max_iter < 0:
        raise ValueError(f"max_iter must be non-negative, got {max_iter}")
    device = faces.device
    n_vertices = vertices.size
    if n_vertices == 0 or faces.size == 0 or max_iter == 0:
        cloned = _launch.clone(vertices)
        return (cloned, 0) if return_count else cloned

    positions = _launch.clone(vertices)
    flattened = 0
    spikes = _launch.empty(n_vertices, dtype=wp.bool, device=device)
    # The uniform closed 1-ring average of a spike reads only its row of
    # ``laplacian.laplacian(symmetric=True)``. At ``equal_weight=True`` the operator reads no
    # positions -- every off-diagonal weight is ``1`` before the row normalization -- so it is the
    # mesh's *topology*, which no pass changes: built once, on the first pass that needs it, when
    # the spikes are many. When they are few, a pass instead sorts only the spike rows' neighbour
    # keys (``_flatten_few_spikes``), which costs a face pass rather than a whole-mesh operator.
    operator: odt.BsrMatrix[wp.float32] | None = None
    # A pass is three launches over buffers allocated here: the corner angles summed per vertex as
    # they are formed, the spikes marked and counted (re-zeroing the sums for the next pass), and
    # the spikes alone replaced by their closed 1-ring average -- one
    # ``filter_neighborhood_average`` pass and a select, with the same arithmetic, so the same
    # answer.
    angle_sums = _launch.zeros(n_vertices, dtype=wp.float32, device=device)
    # Two zeroed counters per pass, so no pass clears one: the spike count and the cursor of the
    # first neighbour-key collection ``_flatten_few_spikes`` runs.
    counts = _launch.zeros(2 * max_iter, dtype=wp.int32, device=device)
    # The whole-mesh passes' other buffer, allocated by the first such pass.
    nxt: wp.array[wp.vec3] | None = None
    n_faces = faces.size // 3
    # The spike test is ``angle_sum < min_angle_sum``, applied to the angle *defect*
    # ``2 * pi - angle_sum`` instead: ``defect > 2 * pi - min_angle_sum``, the quantity
    # ``curvature.vertex_defects`` returns.
    min_defect = wp.float32(2.0 * math.pi - min_angle_sum)
    for index in range(max_iter):
        _launch.launch(
            kernel_curvature.scatter_corner_angles,
            dim=n_faces,
            inputs=[positions, faces, angle_sums],
            device=device,
        )
        _launch.launch(
            kernel_smoothing.mark_spikes,
            dim=n_vertices,
            inputs=[angle_sums, min_defect, 2 * index, spikes, counts],
            device=device,
        )
        # One readback per pass, and it is the stopping test: whether any vertex is still a spike is
        # a device-side fact that a Python loop cannot branch on otherwise.
        n_spikes = int(read_scalar(counts, index=2 * index))
        if n_spikes == 0:
            break
        flattened += n_spikes
        if n_spikes * _FEW_SPIKES_RATIO <= n_vertices:
            _flatten_few_spikes(positions, faces, spikes, n_spikes, counts, 2 * index + 1)
            continue
        if operator is None:
            operator = laplacian.laplacian(vertices, faces, symmetric=True)
        if nxt is None:
            nxt = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
        _launch.launch(
            kernel_smoothing.flatten_spikes_pass,
            dim=n_vertices,
            inputs=[operator.offsets, operator.columns, operator.values, spikes, positions, nxt],
            device=device,
        )
        positions, nxt = nxt, positions
    return (positions, flattened) if return_count else positions


# ``filter_spikes`` builds only the spike rows of its operator, from a sort of their neighbour keys,
# while the spikes number at most this fraction of the vertices; above it, one whole-mesh operator
# serves every pass. A spike row costs one face pass, a small sort and an extra readback against an
# operator build that is a few sorts of every halfedge: the rows win by a wide margin at a handful
# of spikes on a large mesh and lose once a pass has to repeat the face pass over many.
_FEW_SPIKES_RATIO = 64


def _flatten_few_spikes(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    spikes: wp.array[wp.bool],
    n_spikes: int,
    counts: wp.array[wp.int32],
    slot: int,
) -> None:
    """
    Replace each spike in ``positions`` by its closed 1-ring average, in place.

    ``filter_spikes``' pass from the spike rows alone: the rows' neighbour keys are collected and
    sorted, every row is averaged from the old positions and then written back -- the uniform
    symmetric operator's rows and arithmetic, so the same positions as the whole-mesh operator.
    The collection's cursor is ``counts[slot]``, which arrives zeroed.
    """
    device = positions.device
    n_vertices = positions.size
    base = wp.uint64(n_vertices)
    # A spike's row holds two keys per incident face; room for a valence of 16 on the first try,
    # and the exact count, read back, when that was short.
    capacity = 32 * n_spikes
    while True:
        keys, order = _launch.sort_buffers(capacity, wp.uint64, device)
        _launch.launch(
            kernel_smoothing.spike_neighbor_keys,
            dim=faces.size // 3,
            inputs=[faces, spikes, base, slot, counts, keys, order],
            device=device,
        )
        # Sizes the sort, and says whether the keys fit.
        n_keys = int(read_scalar(counts, index=slot))
        if n_keys <= capacity:
            break
        capacity = n_keys
        # The retry counts afresh.
        _launch.zero_(counts[slot : slot + 1])
    if n_keys == 0:
        # Every spike is unreferenced: an empty 1-ring leaves a vertex where it is.
        return
    _launch.radix_sort_pairs(
        keys, order, count=n_keys, end_bit=_launch.key_bits(n_vertices * n_vertices)
    )
    rows = _launch.empty(n_keys, dtype=wp.int32, device=device)
    averaged = _launch.empty(n_keys, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_smoothing.average_spike_rows,
        dim=n_keys,
        inputs=[odt.as_dense(keys[:n_keys]), base, positions, rows, averaged],
        device=device,
    )
    _launch.launch(
        kernel_smoothing.apply_spike_rows,
        dim=n_keys,
        inputs=[rows, averaged, positions],
        device=device,
    )


# From this many halfedges a CUDA ``equalize_triangle_areas`` finds the boundary vertices from their
# own faces; below it the halfedges pair in one launch off the same rows, with no readback.
_RIM_OFF_FACES_FROM_HALFEDGES = 1 << 18


def equalize_triangle_areas(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iterations: int = 1,
    force: float = 0.5,
    no_shrinkage: bool = False,
    mask: wp.array[wp.bool] | None = None,
    max_displacement: float | None = None,
    *,
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> wp.array[wp.vec3]:
    """
    Even out triangle *areas* by moving vertices, without touching the connectivity.

    Every other filter in this module drives the surface toward a Laplacian residual of zero, which
    equalizes *edge* directions and says nothing about area: a patch of long thin triangles beside a
    patch of fat ones is already Laplacian-smooth. This one minimizes the summed squared areas of
    each vertex's incident triangles instead, which is the objective that actually redistributes
    them -- a vertex sitting close to one of its opposite edges is pushed away from it.

    Twice a triangle's area is ``|(x - p) x (q - p)|`` for the free vertex ``x`` over its opposite
    edge ``(p, q)``, so the per-vertex objective is a sum of quadratic forms and its minimum is one
    3x3 solve. Each pass steps a fraction ``force`` of the way there, from the *previous* pass's
    positions, so the whole mesh moves at once and the result does not depend on a vertex ordering.
    a vertex ordering.

    Boundary vertices are held where they are. A boundary vertex's triangles form an open fan,
    whose total area no motion of that vertex preserves, so its minimum would collapse the fan onto
    the rim rather than even it out; the rim's triangles are evened out by their interior vertices
    instead.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    iterations
        Number of passes. ``0`` returns a copy.
    force
        Fraction of the way to the per-vertex minimum each pass moves. ``1.0`` jumps straight there
        and oscillates on an irregular mesh; the default is the usual under-relaxation.
    no_shrinkage
        Constrain each vertex to the tangent plane through its current position, so it slides
        across the surface instead of sinking into it. The unconstrained minimum of *squared* area
        pulls the whole 1-ring inward, so leave this on when the shape matters and off when only
        the triangle quality does.
    mask
        ``(n_vertices,)`` mask of the vertices allowed to move. ``None`` moves every interior
        vertex. Vertices outside it stay exactly where they are, and are still read as neighbours;
        boundary vertices stay put whether or not it includes them.
    max_displacement
        Clamp every vertex into a ball of this radius around its **input** position, applied after
        each pass. ``None`` leaves the relaxation unbounded. Use it when the surface has to stay
        within a tolerance of the scan it came from.
    vertex_faces
        ``(3 * n_faces,)`` and ``(n_vertices + 1,)`` optional precomputed
        [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency] as
        ``(vertex_faces, offsets)``. Depends on the connectivity alone -- which this filter never
        changes -- so one CSR serves every call over the same mesh, and
        [`Trimesh.vertex_face_adjacency`][ordito.mesh.Trimesh.vertex_face_adjacency] has it cached.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` relaxed positions on ``vertices.device``. Connectivity is untouched, so
        ``faces`` stays valid.

    Raises
    ------
    ValueError
        If ``iterations`` is negative, if ``max_displacement`` is negative, or if ``mask`` is not
        a length-``n_vertices`` ``wp.bool`` array.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``vertex_faces`` are not all on one device.

    See Also
    --------
    [`relax_keep_volume`][ordito.smoothing.relax_keep_volume]
        The other member of this group: a uniform relax that does not shrink the shape.
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
        The plain diffusion this is the area-driven alternative to.
    [`isotropic_remesh`][ordito.remesh.isotropic_remesh]
        Equalizes edge *lengths*, by changing the connectivity as well.

    Notes
    -----
    !!! note "It equalizes areas, not shapes"
        Nothing here bounds a triangle's aspect ratio, and a long thin triangle can have exactly the
        right area. For shape, flip the triangulation
        ([`flip_by_objective`][ordito.remesh.flip_by_objective]) or remesh
        ([`isotropic_remesh`][ordito.remesh.isotropic_remesh]); this moves vertices only.

    Examples
    --------
    Moving the centre vertex of a 3 x 3 grid off-centre makes its eight triangles uneven;
    equalizing moves it back to the centre, where all eight have the same area:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    shifted = vertices.numpy()
    shifted[4] += [0.3, 0.2, 0.0]
    shifted = wp.array(shifted, dtype=wp.vec3)
    equalized = od.smoothing.equalize_triangle_areas(shifted, faces, iterations=20)
    print(f"{abs(equalized.numpy()[4]).max():.3f}")  # 0.000
    _, areas = od.triangles.face_normals_and_areas(equalized, faces)
    print(f"{areas.numpy().std():.3f}")  # 0.000
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, vertex_faces=vertex_faces)
    device = vertices.device
    n_vertices = vertices.size
    active, limit = _relaxation_state(vertices, iterations, mask, max_displacement)
    if not active:
        return _launch.clone(vertices)

    vf_indices, offsets = (
        vertex_faces
        if vertex_faces is not None
        else od.adjacency.vertex_face_adjacency(faces, n_vertices=n_vertices)
    )
    # ``mask`` (every vertex when ``None``) less the boundary vertices. A boundary vertex's
    # incident triangles form an open fan, whose summed area is not invariant under any motion of
    # that vertex, so the per-vertex minimum collapses the fan toward the neighbouring rim instead
    # of evening it out (in the tangent plane, a vertex with one incident triangle is sent onto the
    # line of its opposite edge, which can be arbitrarily far away). The vertices are held instead;
    # their incident triangles are still evened out by the interior vertices around them. No index
    # list of the boundary is needed, so nothing is scanned.
    mask = (
        _launch.full(n_vertices, True, dtype=wp.bool, device=device)
        if mask is None
        else _launch.clone(mask)
    )
    held = False
    if faces.size >= _RIM_OFF_FACES_FROM_HALFEDGES and wp.get_device(device).is_cuda:
        held = _write_rim_vertices(faces, vf_indices, offsets, False, mask)
    if not held:
        mates = od.halfedge.halfedge_mates(faces, n_vertices, vertex_faces=(vf_indices, offsets))
        _launch.launch(
            kernel_boundary.write_boundary_vertices,
            dim=mates.size,
            inputs=[mates, faces, False],
            outputs=[mask],
            device=device,
        )

    def equalize_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
        _launch.launch(
            kernel_smoothing.equalize_area_step,
            dim=n_vertices,
            inputs=[
                src,
                faces,
                offsets,
                vf_indices,
                mask,
                vertices,
                wp.float32(force),
                no_shrinkage,
                limit,
                dst,
            ],
            device=device,
        )

    def equalize_serial(first: wp.array[wp.vec3], second: wp.array[wp.vec3]) -> None:
        _launch.launch(
            kernel_smoothing.equalize_area_steps_serial,
            dim=1,
            inputs=[
                faces,
                offsets,
                vf_indices,
                mask,
                vertices,
                wp.float32(force),
                no_shrinkage,
                limit,
                iterations,
            ],
            outputs=[first, second],
            device=device,
        )

    return _float32_passes(vertices, iterations, equalize_pass, equalize_serial)


def _write_rim_vertices(  # cuda only
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    value: bool,
    mask: wp.array[wp.bool],
) -> bool:
    """
    Write ``value`` into ``mask`` at the boundary vertices, each found from its own faces.

    ``False`` when a vertex has too many faces for that: some boundary vertices may then be missing,
    and the rest are written.
    """
    # Lazy: a module most of what loads this one never reaches.
    from ordito.kernels.algorithms import corner_rings as kernel_corner_rings

    too_long = _launch.zeros(1, dtype=wp.int32, device=mask.device)
    _launch.launch(
        kernel_corner_rings.write_rim_vertices_of_rows,
        dim=mask.size,
        inputs=[faces, vertex_faces, offsets, value],
        outputs=[mask, too_long],
        device=mask.device,
    )
    # Host readback: whether a vertex was left undecided picks what runs next.
    return read_scalar(too_long) == 0


def relax_keep_volume(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iterations: int = 1,
    force: float = 0.5,
    mask: wp.array[wp.bool] | None = None,
    max_displacement: float | None = None,
    *,
    unique_edges: odt.Array2dInt32 | None = None,
) -> wp.array[wp.vec3]:
    """
    Uniform relaxation with the shrinkage taken out **locally**, rather than rescaled away.

    A plain 1-ring average moves every vertex toward the inside of the surface it curves around,
    so a closed shape loses volume with every pass.
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]'s ``volume_constraint`` answers that
    by rescaling the whole mesh at the end, which restores the total and is wrong everywhere the
    shrinkage was not uniform. This answers it per vertex instead: the relax displacement is
    computed as a *field*, and each vertex then has its own neighbourhood's **average
    displacement** subtracted from its own.

    That difference is the whole method. A translation shared by a neighbourhood -- which is what
    shrinkage locally is -- cancels exactly, while the high-frequency part of the displacement,
    which is the noise the relax was for, survives untouched. No global rescale, and a mesh with a
    flat region and a curved one is treated correctly in both.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    iterations
        Number of passes. ``0`` returns a copy.
    force
        Fraction of the way to the 1-ring average each pass moves before the correction.
    mask
        ``(n_vertices,)`` mask of the vertices allowed to move. ``None`` moves every one.
        A neighbour outside the mask contributes its position to the average but no displacement
        to the correction, so a vertex on the masked area's edge is corrected by less than an
        interior one -- which is what stops that area from tearing away from the rest.
    max_displacement
        Clamp every vertex into a ball of this radius around its **input** position, applied after
        each pass. ``None`` leaves the relaxation unbounded.
    unique_edges
        ``(n_edges, 2)`` [`edges_unique`][ordito.edges.edges_unique] of ``faces``
        ([`Trimesh.edges_unique`][ordito.mesh.Trimesh.edges_unique]), the edges the neighbour
        rows are built from, to spare the edge sort. Trusted, not checked.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` relaxed positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``iterations`` is negative, if ``max_displacement`` is negative, or if ``mask`` is not
        a length-``n_vertices`` ``wp.bool`` array.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``unique_edges`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
        The plain diffusion, whose ``volume_constraint`` is the *global* rescale this replaces.
    [`filter_taubin`][ordito.smoothing.filter_taubin]
        The other anti-shrinkage answer: alternate a shrinking pass with an inflating one.
    [`equalize_triangle_areas`][ordito.smoothing.equalize_triangle_areas]

    Examples
    --------
    Smoothing a unit sphere whose radii were jittered by up to 3 % removes most of the jitter, and
    unlike a plain relaxation it keeps the volume:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    noise = np.random.default_rng(0).uniform(0.97, 1.03, (vertices.shape[0], 1))
    noisy = wp.array(vertices.numpy() * noise, dtype=wp.vec3)
    smoothed = od.smoothing.relax_keep_volume(noisy, faces, iterations=10)
    print(np.linalg.norm(smoothed.numpy(), axis=1).std() < 0.5 * noise.std())  # True
    ratio = od.measures.volume(smoothed, faces) / od.measures.volume(noisy, faces)
    print(abs(ratio - 1.0) < 0.01)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, unique_edges=unique_edges)
    device = vertices.device
    n_vertices = vertices.size
    active, limit = _relaxation_state(vertices, iterations, mask, max_displacement)
    if not active:
        return _launch.clone(vertices)

    # Sorted rows: the ring sums below run in row order, and sorted rows are exactly the CSR
    # structure a triplet build would give, with no sort of every edge twice.
    if unique_edges is None:
        columns, offsets = face_neighbor_lists(faces, n_vertices)
    else:
        columns, offsets = od.graph.edges_to_neighbor_lists(
            n_vertices, unique_edges, validate=False, sort_rows=True
        )
    push = _launch.empty(n_vertices, dtype=wp.vec3, device=device)

    def relax_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
        _launch.launch(
            kernel_smoothing.ring_push_forces,
            dim=n_vertices,
            inputs=[src, offsets, columns, mask, wp.float32(force), push],
            device=device,
        )
        _launch.launch(
            kernel_smoothing.apply_push_keeping_volume,
            dim=n_vertices,
            inputs=[src, offsets, columns, mask, push, vertices, limit, dst],
            device=device,
        )

    def relax_serial(first: wp.array[wp.vec3], second: wp.array[wp.vec3]) -> None:
        _launch.launch(
            kernel_smoothing.relax_keeping_volume_serial,
            dim=1,
            inputs=[offsets, columns, mask, vertices, wp.float32(force), limit, iterations],
            outputs=[push, first, second],
            device=device,
        )

    return _float32_passes(vertices, iterations, relax_pass, relax_serial)


def relax_approx(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    dilate_radius: float,
    iterations: int = 1,
    force: float = 0.5,
    fit: Literal["planar", "quadric"] = "planar",
    mask: wp.array[wp.bool] | None = None,
    max_displacement: float | None = None,
    method: Literal["geodesic_ball", "meshlib"] = "geodesic_ball",
) -> wp.array[wp.vec3]:
    """
    Move each vertex onto a surface fitted to its **neighbourhood**, rather than toward its 1-ring.

    Every diffusion filter here is a 1-ring operator, so the largest feature it can see is one edge
    across and its idea of "where the surface is" is the average of six neighbours. This fits a
    local surface -- a least-squares plane, or a quadric graph over that plane -- to every vertex
    inside a geodesic ball of ``dilate_radius`` and moves the vertex onto it. The ball is what makes
    it different in kind: noise smaller than the radius is averaged out in one pass instead of being
    diffused away over many, and the fitted surface is not pulled off the shape by the vertex being
    fitted.

    ``fit="planar"`` flattens: it is the strongest of the two and will take the curvature out of a
    genuinely curved surface if the radius is large. ``fit="quadric"`` keeps curvature, because a
    curved surface *is* in its model space, and is the one to use on anything but a plate.

    The neighbourhood is a **geodesic** ball ([`geodesic_ball`][ordito.neighbors.geodesic_ball]),
    not a Euclidean one, so the opposite wall of a thin tube is excluded even when it is close --
    which is exactly the case that corrupts a fit. ``method="meshlib"`` takes the stricter ball of
    vertices reached along mesh edges within ``dilate_radius`` of path length, rebuilt from the
    moved positions on every pass.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    dilate_radius
        Radius of the neighbourhood ball, in world units. It has no scale-free default: below one
        edge length the ball is the vertex alone and the call is a no-op, and the useful range
        starts at a small multiple of the mean edge length
        ([`edges_unique_length`][ordito.edges.edges_unique_length]).
    iterations
        Number of passes. ``0`` returns a copy. Under ``method="geodesic_ball"`` the
        neighbourhoods are built **once**, from the input positions, and reused -- the ball's
        membership is a topological choice and rebuilding it per pass would cost more than the fit.
    force
        Fraction of the way to the fitted surface each pass moves.
    fit
        ``"planar"`` for a least-squares plane, ``"quadric"`` for a 6-coefficient quadric graph over
        it.
    mask
        ``(n_vertices,)`` mask of the vertices allowed to move. ``None`` moves every one.
        Vertices outside it still populate their neighbours' balls.
    max_displacement
        Clamp every vertex into a ball of this radius around its **input** position, applied after
        each pass. ``None`` leaves the relaxation unbounded.
    method
        ``"geodesic_ball"`` for the edge-connected part of the Euclidean ball of ``dilate_radius``
        around each vertex, built once from the input. ``"meshlib"`` for every vertex whose
        shortest path along mesh edges is at most ``dilate_radius`` long (path lengths summed in
        ``float32``, the radius inclusive), rebuilt from each pass's starting positions. A path is
        never shorter than the straight line, so this ball is the smaller of the two; walking it
        again every pass is what the option costs.

        ``"geodesic_ball"`` is the default because it builds the neighbourhoods once, so further
        passes cost only the fits, and under ``fit="quadric"`` its surface lies at least as close to
        the underlying shape as ``"meshlib"``'s. Under ``fit="planar"`` the smaller ball of
        ``"meshlib"`` flattens a curved surface less.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` relaxed positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``iterations`` is negative, if ``dilate_radius`` is not positive, if
        ``max_displacement`` is negative, if ``fit`` or ``method`` is not one of its two
        names, or if ``mask`` is not a length-``n_vertices`` ``wp.bool`` array.
    RuntimeError
        If ``vertices``, ``faces`` and ``mask`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
        The 1-ring diffusion this replaces with a neighbourhood fit.
    [`principal_curvature`][ordito.curvature.principal_curvature]
        Fits a quadric over the same geodesic balls, to measure rather than to move.
    [`geodesic_ball`][ordito.neighbors.geodesic_ball]

    Notes
    -----
    !!! note "A vertex with too small a ball does not move"
        A plane fit needs three independent points and the quadric six, so a vertex whose ball holds
        fewer than six vertices is left exactly where it is rather than fitted to whatever it has.
        On a mesh whose edges are longer than ``dilate_radius`` that is *every* vertex and the call
        returns the input -- check the result moved before concluding the parameters were right.

    Examples
    --------
    A plane fitted over a ball of radius 0.2 flattens noise on a flat grid in a few passes:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(17, 17))
    noisy = vertices.numpy()
    noisy[:, 2] = np.random.default_rng(0).uniform(-0.01, 0.01, noisy.shape[0])
    noisy = wp.array(noisy, dtype=wp.vec3)
    smoothed = od.smoothing.relax_approx(noisy, faces, 0.2, iterations=3, fit="planar")
    print(smoothed.numpy()[:, 2].std() < 0.5 * noisy.numpy()[:, 2].std())  # True
    along_edges = od.smoothing.relax_approx(noisy, faces, 0.2, 3, method="meshlib")
    print(along_edges.numpy()[:, 2].std() < 0.5 * noisy.numpy()[:, 2].std())  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask)
    if fit not in ("planar", "quadric"):
        raise ValueError(f"fit must be 'planar' or 'quadric', got {fit!r}")
    if method not in ("geodesic_ball", "meshlib"):
        raise ValueError(f"method must be 'geodesic_ball' or 'meshlib', got {method!r}")
    if dilate_radius <= 0.0:
        raise ValueError(f"dilate_radius must be positive, got {dilate_radius}")
    device = vertices.device
    n_vertices = vertices.size
    active, limit = _relaxation_state(vertices, iterations, mask, max_displacement)
    if not active:
        return _launch.clone(vertices)

    # Which vertices are in the ball is a decision about the surface's connectivity, made from the
    # input positions on every pass: the relaxation moves everything by less than the radius anyway.
    # ``min_count=1`` disables the nearest-neighbour backfill: a ball too small to fit is a
    # documented no-op here, and backfilling would quietly fit something else instead.
    #
    # The fit is a per-vertex reduction over the ball, so it reads each chunk of the walk's queue
    # rows as the walk leaves them and the neighbour lists are never packed: a list that can reach
    # ``PER_SOURCE_MAX_NEIGHBORS`` entries a vertex outgrows the device on a large scan at a radius
    # of a few percent of its size. Several passes over a mesh whose packed list is bounded small
    # build it once and reuse it, since a walk per pass costs more than a fit.
    def relax_launch(
        src: wp.array[wp.vec3],
        dst: wp.array[wp.vec3],
        neighbor_indices: wp.array[wp.int32],
        neighbor_offsets: wp.array[wp.int32],
        row_stride: wp.int32,
        start: int,
        dim: int,
    ) -> None:
        _launch.launch(
            kernel_smoothing.relax_approx_step,
            dim=dim,
            inputs=[
                src,
                neighbor_indices,
                neighbor_offsets,
                row_stride,
                wp.int32(start),
                mask,
                vertices,
                wp.float32(force),
                fit == "quadric",
                limit,
                dst,
            ],
            device=device,
        )

    if method == "meshlib":
        # Each pass walks its balls over the positions it starts from, so the ball follows the
        # surface as it moves; a fit reads each chunk's rows as the walk leaves them.
        path_walk = od.neighbors.EdgePathBallWalk(faces, n_vertices, dilate_radius)
        path_rows = cast("wp.array[wp.int32]", path_walk.rows.flatten())
        path_stride = wp.int32(path_walk.rows.shape[1])

        def relax_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
            for start, m in path_walk.chunks(src):
                relax_launch(src, dst, path_rows, path_walk.counts, path_stride, start, m)

    elif iterations > 1 and n_vertices <= _PACKED_BALL_MAX_VERTICES:
        neighbor_indices, neighbor_offsets, _ = od.neighbors.geodesic_ball(
            vertices, faces, dilate_radius, min_count=1
        )

        def relax_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
            relax_launch(src, dst, neighbor_indices, neighbor_offsets, wp.int32(0), 0, n_vertices)

    else:
        walk = od.neighbors.GeodesicBallWalk(vertices, faces, dilate_radius, 1)
        # ``kernels/algorithms/bfs.ball_row_bounds`` reads the rows flat at their stride.
        rows_flat = cast("wp.array[wp.int32]", walk.rows.flatten())
        row_stride = wp.int32(walk.rows.shape[1])

        def relax_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
            for start, m in walk.chunks():
                relax_launch(src, dst, rows_flat, walk.counts, row_stride, start, m)

    return _float32_passes(vertices, iterations, relax_pass)


def _relaxation_state(
    vertices: wp.array[wp.vec3],
    iterations: int,
    mask: wp.array[wp.bool] | None,
    max_displacement: float | None,
) -> tuple[bool, wp.float32]:
    """
    Validate the axes the relaxation family shares.

    Returns ``(False, ...)`` when there is nothing to do, so each caller's early return is one line.
    The kernels read a ``None`` mask as every vertex (``kernels/smoothing.in_region``), so no
    all-``True`` mask is materialized.
    The displacement limit is carried as a ``float32`` with **negative meaning unbounded**, which is
    how ``None`` crosses into a kernel without a second launch path.
    """
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    if max_displacement is not None and max_displacement < 0.0:
        raise ValueError(f"max_displacement must be non-negative, got {max_displacement}")
    n_vertices = vertices.size
    limit = wp.float32(-1.0 if max_displacement is None else max_displacement)
    # Validate before the do-nothing early return, so a malformed ``mask`` raises whatever
    # ``iterations`` happens to be -- ``smooth_region_boundary`` orders it this way too, and a
    # validation a caller can switch off by asking for zero passes is not one.
    if mask is not None and (
        len(mask.shape) != 1 or mask.size != n_vertices or mask.dtype is not wp.bool
    ):
        raise ValueError(
            f"mask must be a length-{n_vertices} wp.bool array, got shape {tuple(mask.shape)} "
            f"of {mask.dtype}"
        )
    return n_vertices > 0 and iterations > 0, limit


def filter_taubin(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lamb: float = 0.5,
    nu: float = 0.5,
    iterations: int = 10,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    recompute: bool = False,
    mask: wp.array[wp.bool] | None = None,
    weights: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Taubin lambda/nu mesh smoothing (Vollmer et al.).

    Alternates a shrinking diffusion step (``+lamb``) on even passes with an inflating step
    (``-nu``) on odd passes, so the low-frequency shape is preserved while high-frequency noise is
    removed with little volume loss. Mirrors [`trimesh.smoothing.filter_taubin`][].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    lamb
        Shrinking step size in ``[0, 1]``.
    nu
        Inflating step size in ``[0, 1]``; typically chosen so ``0 < 1/lamb - 1/nu < 0.1``.
    iterations
        Number of smoothing passes (shrink and inflate alternate by pass index).
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Autogenerated (uniform weights) when ``None``.
        Passing one *and* setting ``recompute`` is a contradiction and raises.
    recompute
        Reassemble the inverse-distance operator from the *current* positions before every pass,
        instead of applying one operator throughout. Off by default; see the ``Notes`` — it is a
        different filter and markedly more expensive per pass.
    mask
        ``(n_vertices,)`` the vertices to smooth: only those it marks move, and a moving vertex
        next to an unmarked one sees it where it is. ``None`` (default) smooths every vertex.
    weights
        ``(n_vertices,)`` each vertex's share of its step, clamped to ``[0, 1]``: 0 holds it in
        place, 1 moves it as unweighted smoothing would. The graded form of ``mask``; pass at most
        one of the two. A weight scales both the shrinking and the inflating step.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``recompute`` is set together with ``laplacian_operator``, which would be ignored, if
        ``mask`` and ``weights`` are both given, or if either does not have one entry per vertex.
    TypeError
        If ``mask`` is not a ``wp.bool`` array or ``weights`` not a ``wp.float32`` one.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``weights`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`trimesh.smoothing.filter_taubin`][]
    [`laplacian`][ordito.laplacian.laplacian]
        The operator this applies, and the ``equal_weight`` switch ``recompute`` pins to ``False``.

    Notes
    -----
    ``recompute`` is a different filter, not a tuning of this one:
    ``pytorch3d.ops.taubin_smoothing`` rebuilds its inverse-distance operator from the current
    geometry before each half-pass, and matching that convention is what makes ``recompute=True``
    agree with it, where the fixed operator does not. The default is unchanged and stays the fixed
    operator, which is trimesh's filter and this group's oracle.

    It is pinned to the **inverse-distance** weighting rather than taking a weighting of its own,
    and that is not a simplification: the uniform operator is ``1 / degree`` off the diagonal, a
    function of the connectivity alone, which a position filter never changes -- so recomputing it
    would rebuild the identical matrix every pass and cost without doing anything. Only the
    geometry-dependent branch has anything to recompute.

    ``recompute`` re-derives the weights every pass instead of once, which is more expensive; the
    connectivity never changes, though, so every pass shares one
    [`mesh_operator_pattern`][ordito.laplacian.mesh_operator_pattern] and forms each vertex's
    weights where the pass applies them, with no operator assembled in between.

    Examples
    --------
    Alternating a shrinking and an inflating step loses far less volume than plain Laplacian
    smoothing:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    volume = od.measures.volume(vertices, faces)
    taubin = od.smoothing.filter_taubin(vertices, faces)
    laplacian = od.smoothing.filter_laplacian(vertices, faces, volume_constraint=False)
    print(od.measures.volume(taubin, faces) > od.measures.volume(laplacian, faces))  # True
    print(abs(od.measures.volume(taubin, faces) / volume - 1) < 0.01)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, weights=weights)
    if recompute and laplacian_operator is not None:
        raise ValueError("recompute rebuilds the operator each pass; do not also pass one")
    region = _check_region(mask, weights, vertices.size)
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)

    operator = (
        None if recompute else _averaging_rows(vertices, faces, laplacian_operator, region=region)
    )
    # The recomputed rows are formed inside the pass, so the region's weights scale its step there:
    # the region as ``wp.float32`` weights in ``[0, 1]`` (a mask to 0 and 1).
    step_weights = None
    if recompute and region is not None:
        step_weights = _launch.empty(region.size, dtype=wp.float32, device=region.device)
        _launch.map(kernel_smoothing.region_step_weight, region, out=step_weights)
    # The recompute path reassembles the operator every pass from *moved* positions, but over
    # connectivity that never changes -- so its sparsity is built once here and every pass only
    # writes the weights.
    pattern = (
        laplacian.mesh_operator_pattern(faces, n, operator="laplacian_symmetric")
        if recompute and faces.size > 0
        else None
    )

    def taubin_pass(index: int, src: _Positions, dst: _Positions) -> None:
        # ``filter_laplacian``'s explicit pass, with the step alternating sign.
        coeff = lamb if index % 2 == 0 else -nu
        if pattern is not None:
            # Recomputed: the operator's rows are formed where the pass applies them, from the
            # pass's own positions, with no operator assembled in between.
            _, _, offsets, columns, run_start, keys, count, _ = pattern
            _launch.launch(
                kernel_smoothing.UMBRELLA_DIFFUSE_PASS[src.dtype, dst.dtype],
                dim=n,
                inputs=[
                    offsets,
                    columns,
                    run_start,
                    keys,
                    wp.int32(count),
                    src,
                    wp.int32(0),
                    wp.int32(1),
                    step_weights,
                    wp.float64(coeff),
                ],
                outputs=[dst],
                device=src.device,
            )
            return
        pass_operator = (
            laplacian.laplacian(vertices, faces, equal_weight=False)
            if operator is None
            else operator
        )
        _diffuse_pass(pass_operator, wp.float64(coeff), src, dst)

    serial = (
        None
        if operator is None
        else _SerialPasses(kernel_smoothing.PASS_DIFFUSE, operator, lamb, -nu)
    )
    return _vec3_passes(vertices, iterations, taubin_pass, serial=serial)


def filter_windowed_sinc(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iterations: int = 20,
    pass_band: float = 0.1,
    *,
    edge_angle: float = 15.0,
    rim_smoothing: bool = True,
) -> wp.array[wp.vec3]:
    """
    Windowed-sinc low-pass filter of the vertex positions (Taubin, Zhang and Golub).

    Applies a degree-``iterations`` Chebyshev polynomial of the umbrella Laplacian that
    approximates an ideal low-pass filter, windowed (Nuttall) to damp its ripple and shifted so
    the frequency ``pass_band`` passes unchanged. Unlike
    [`filter_taubin`][ordito.smoothing.filter_taubin], which repeats one shrink-and-inflate pair,
    the polynomial is designed as a whole, so the shape shrinks very little at any pass count.
    This is VTK's ``vtkWindowedSincPolyDataFilter`` (``pyvista.PolyData.smooth_taubin``) without
    feature-edge detection, non-manifold smoothing or coordinate normalization.

    Each vertex averages one stencil: its whole 1-ring; on a rim, its two rim neighbours, unless
    the rim turns there by more than ``edge_angle`` or ``rim_smoothing`` is off; or nothing, if it
    lies on an edge of three or more faces, on more than two rim edges, on one rim edge, is shared
    by 255 faces or more, or is unreferenced.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    iterations
        Degree of the filter polynomial, one Laplacian pass each. ``1`` cannot be normalized and
        scales the shape instead (it warns).
    pass_band
        Pass-band frequency in ``(0, 2]``; lower smooths more.
    edge_angle
        Largest turn, in degrees, of a rim at a vertex that still slides along it.
    rim_smoothing
        Smooth rim vertices along the rim; when off they stay fixed.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``iterations`` is negative or ``pass_band`` is outside ``(0, 2]``.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    Warns
    -----
    RuntimeWarning
        When no offset makes the filter pass ``pass_band`` to within ``1e-3`` (always at
        ``iterations=1``); the polynomial is then applied unnormalized, as VTK does.

    See Also
    --------
    [`filter_taubin`][ordito.smoothing.filter_taubin]
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]

    Notes
    -----
    A fixed vertex is not left in place: its stencil is empty, so the polynomial scales it by the
    filter's response at frequency zero, which the window makes ``1`` only approximately (a few
    parts in ``1e4`` at the defaults). VTK behaves the same way.

    Examples
    --------
    A jittered sphere loses much of its jitter and keeps its volume to a fraction of a per cent:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    rng = np.random.default_rng(0)
    points = vertices.numpy()
    noisy = wp.array(points * rng.uniform(0.97, 1.03, (points.shape[0], 1)), dtype=wp.vec3)
    smoothed = od.smoothing.filter_windowed_sinc(noisy, faces)
    spread = np.ptp(np.linalg.norm(smoothed.numpy(), axis=1))
    print(bool(spread < 0.6 * np.ptp(np.linalg.norm(noisy.numpy(), axis=1))))  # True
    ratio = od.measures.volume(smoothed, faces) / od.measures.volume(vertices, faces)
    print(abs(ratio - 1) < 0.01)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    if not 0.0 < pass_band <= 2.0:
        raise ValueError(f"pass_band must lie in (0, 2], got {pass_band}")
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)
    device = vertices.device
    # The Nuttall-windowed ideal low-pass filter's Chebyshev coefficients, its cut-off shifted by a
    # Newton search until the filter passes ``pass_band`` to within ``1e-3`` (at most 500 steps); a
    # degree-1 filter has no offset to search. VTK's ``CoefficientsWorker``, term for term.
    theta = math.acos(1.0 - 0.5 * pass_band)
    span = math.pi / (iterations + 1)
    window = [
        0.355768
        + 0.487396 * math.cos(i * span)
        + 0.144232 * math.cos(2.0 * i * span)
        + 0.012604 * math.cos(3.0 * i * span)
        for i in range(iterations + 1)
    ]
    cosines = [1.0, 1.0 - 0.5 * pass_band] + [math.cos(i * theta) for i in range(2, iterations + 1)]
    sigma = 0.0
    coefficients: list[float] = []
    response = 0.0
    for _ in range(500):
        coefficients = [window[0] * (theta + sigma) / math.pi] + [
            2.0 * window[i] * math.sin(i * (theta + sigma)) / (i * math.pi)
            for i in range(1, iterations + 1)
        ]
        derivative = [0.0] * (iterations + 1)
        if iterations > 1:
            derivative[iterations - 2] = 2.0 * (iterations - 1) * coefficients[iterations - 1]
        for i in range(iterations - 3, -1, -1):
            derivative[i] = derivative[i + 2] + 2.0 * (i + 1) * coefficients[i + 1]
        response = sum(c * t for c, t in zip(coefficients, cosines, strict=True))
        slope = sum(d * t for d, t in zip(derivative, cosines, strict=True))
        if iterations == 1 or abs(response - 1.0) < 1e-3:
            break
        sigma -= (response - 1.0) / slope
    if not abs(response - 1.0) < 1e-3:
        warnings.warn(
            f"no offset makes the windowed-sinc filter pass {pass_band} at {iterations} "
            "iterations; it is applied unnormalized",
            RuntimeWarning,
            stacklevel=2,
        )

    neighbors, offsets, classes, rim_pairs = _umbrella_stencils(
        vertices, faces, edge_angle, rim_smoothing, crowded_slides=False
    )
    x0, x1, x2, total = _launch.carve(wp.vec3d, (n, n, n, n), device)
    od.array.copyto(x0, vertices)
    stencil = [neighbors, offsets, classes, rim_pairs]
    _launch.launch(
        kernel_smoothing.windowed_sinc_first_pass,
        dim=n,
        inputs=[x0, *stencil, coefficients[0], coefficients[1]],
        outputs=[x1, total],
        device=device,
    )
    for coefficient in coefficients[2:]:
        _launch.launch(
            kernel_smoothing.windowed_sinc_pass,
            dim=n,
            inputs=[x0, x1, *stencil, coefficient],
            outputs=[x2, total],
            device=device,
        )
        x0, x1, x2 = x1, x2, x0
    return od.array.astype(total, wp.vec3)


def _umbrella_stencils(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_angle: float,
    rim_smoothing: bool,
    *,
    crowded_slides: bool,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.vec2i]]:
    """
    Each vertex's smoothing stencil: its sorted 1-ring, its class and its two rim neighbours.

    A unique edge's face count is its run in the edge grouping; the tally scatters, per
    vertex, the corners, rim edges, crowded edges and the first two rim neighbours, and the
    classification reads them. ``crowded_slides`` selects ``vtkSmoothPolyDataFilter``'s rule (a
    crowded edge is slid along like a rim edge) over ``vtkWindowedSincPolyDataFilter``'s (it fixes
    the vertex); ``kernel_smoothing.classify_stencil_vertices`` spells both.
    """
    n = vertices.size
    device = vertices.device
    unique, _, uses = od.edges.edges_unique(faces, n_vertices=n, return_counts=True)
    n_edges = unique.shape[0]
    # Every table in one zeroed allocation: the tallies, which die with the classification, and the
    # rim pairs and classes the stencil keeps.
    corners, rim_counts, crowded_counts, rim_pair_entries, classes = _launch.carve(
        wp.int32, (n, n, n, 2 * n, n), device, zeroed=True
    )
    rim_pairs = rim_pair_entries.reshape((n, 2)).view(wp.vec2i)
    if n_edges > 0:
        _launch.launch(
            kernel_smoothing.tally_stencil_edges,
            dim=n_edges,
            inputs=[unique, uses, int(crowded_slides)],
            outputs=[corners, rim_counts, crowded_counts, rim_pairs],
            device=device,
        )
    _launch.launch(
        kernel_smoothing.classify_stencil_vertices,
        dim=n,
        inputs=[
            vertices,
            corners,
            rim_counts,
            crowded_counts,
            rim_pairs,
            int(rim_smoothing),
            int(crowded_slides),
            wp.float64(math.cos(math.radians(edge_angle))),
        ],
        outputs=[classes],
        device=device,
    )
    # Ascending rows only when the run must repeat: the ring sums in row order.
    neighbors, offsets = od.graph.edges_to_neighbor_lists(
        n, unique, validate=False, sort_rows=is_deterministic()
    )
    return neighbors, offsets, classes, rim_pairs


def filter_neighborhood_average(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    iterations: int = 10,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    mask: wp.array[wp.bool] | None = None,
    weights: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Uniform neighborhood-average smoothing over the closed 1-ring.

    Each pass replaces every vertex by the equal-weight average of itself and its direct
    neighbors, ``v' = (v + sum(v_neighbors)) / (1 + degree)``. Unlike
    [`filter_laplacian`][ordito.smoothing.filter_laplacian] (which averages the open 1-ring,
    excluding the vertex, and scales the result by ``lamb``) this is the simplest possible
    smoother, with no diffusion coefficient. It is the CPU/GPU-portable analogue of Open3D's
    ``TriangleMesh.filter_smooth_simple``.

    Isolated vertices (degree 0) are left unchanged.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    iterations
        Number of smoothing passes.
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Autogenerated (uniform weights) when ``None``.
    mask
        ``(n_vertices,)`` the vertices to smooth: only those it marks move, and a moving vertex
        next to an unmarked one sees it where it is. ``None`` (default) smooths every vertex.
    weights
        ``(n_vertices,)`` each vertex's share of its step, clamped to ``[0, 1]``: 0 holds it in
        place, 1 moves it as unweighted smoothing would. The graded form of ``mask``; pass at most
        one of the two. A weight moves a vertex that share of the way to its average.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``mask`` and ``weights`` are both given, or either does not have one entry per vertex.
    TypeError
        If ``mask`` is not a ``wp.bool`` array or ``weights`` not a ``wp.float32`` one.
    RuntimeError
        If ``vertices``, ``faces``, ``mask`` and ``weights`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`filter_taubin`][ordito.smoothing.filter_taubin]

    Examples
    --------
    Smoothing a unit sphere whose radii were jittered by up to 3 % removes most of the jitter:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    noise = np.random.default_rng(0).uniform(0.97, 1.03, (vertices.shape[0], 1))
    noisy = wp.array(vertices.numpy() * noise, dtype=wp.vec3)
    smoothed = od.smoothing.filter_neighborhood_average(noisy, faces, iterations=5)
    print(np.linalg.norm(smoothed.numpy(), axis=1).std() < 0.5 * noise.std())  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask, weights=weights)
    region = _check_region(mask, weights, vertices.size)
    device = vertices.device
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)

    # Symmetric adjacency (undirected 1-ring) so boundary vertices average over all their
    # neighbors, matching Open3D's ``adjacency_list``; the directed default is asymmetric there.
    operator = _symmetric_rows(vertices, faces, laplacian_operator, region=region, closed_ring=True)
    if region is not None:
        # The localized operator holds the closed-ring average as a blend (``closed_ring``), so a
        # pass is the plain diffusion step at a coefficient of one.
        unit = wp.float64(1.0)
        return _vec3_passes(
            vertices,
            iterations,
            lambda _index, src, dst: _diffuse_pass(operator, unit, src, dst),
            serial=_SerialPasses(kernel_smoothing.PASS_DIFFUSE, operator, 1.0, 1.0),
        )

    def average_pass(_index: int, src: _Positions, dst: _Positions) -> None:
        # The kernel reads its own degree off the CSR row it is already walking:
        # degree(i) = offsets[i + 1] - offsets[i].
        _launch.launch(
            kernel_smoothing.NEIGHBORHOOD_AVERAGE_PASS[src.dtype, dst.dtype],
            dim=n,
            inputs=[operator.offsets, operator.columns, operator.values, src],
            outputs=[dst],
            device=device,
        )

    return _vec3_passes(
        vertices,
        iterations,
        average_pass,
        serial=_SerialPasses(kernel_smoothing.PASS_NEIGHBORHOOD_AVERAGE, operator),
    )


# ``filter_mut_dif_laplacian`` warns above this relative rounding uncertainty of its mean
# coefficient (the largest over its passes). On an exact sphere or torus it is ~2e-5 and a 1e-7
# perturbation of the input moves the result by ~1e-7 of its extent; on every fixture with saddles
# it is 2e-3 to 1e5 and the same perturbation moves the result by 3e-5 to 1e-2.
_MUT_DIF_SENSITIVITY_LIMIT = 1e-3


def filter_mut_dif_laplacian(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lamb: float = 0.5,
    iterations: int = 10,
    volume_constraint: bool = True,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    face_normals: wp.array[wp.vec3] | None = None,
    face_areas: wp.array[wp.float32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Laplacian smoothing with a mutable diffusion coefficient (Barroqueiro et al.).

    Each pass runs a Laplacian diffusion step whose speed is adapted **per vertex**: the
    coefficient ``lamber`` is scaled by how much of the vertex's Laplacian residual lies along
    its normal, so flat regions diffuse quickly while feature regions diffuse slowly. When
    ``volume_constraint`` is set, the mesh is inflated along its vertex normals (rather than
    isotropically rescaled) to counteract shrinkage. Mirrors
    [`trimesh.smoothing.filter_mut_dif_laplacian`][] but returns a new vertex array instead of
    mutating the mesh in place.

    Following the reference, the vertex normals (and the finite-difference step ``eps``) are
    computed once from the input mesh and held constant across all passes.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    lamb
        Diffusion speed. ``0`` leaves the mesh unchanged; larger values smooth faster.
    iterations
        Number of smoothing passes.
    volume_constraint
        If ``True`` inflate the mesh along its vertex normals after each pass to preserve its
        initial volume (meaningful only for watertight meshes).
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Autogenerated (uniform weights) when ``None``.
    face_normals
        ``(n_faces,)`` optional unit face normals and matching areas from
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]; recomputed together
        when either is ``None``. [`Trimesh.face_normals`][ordito.mesh.Trimesh.face_normals] and
        [`Trimesh.face_areas`][ordito.mesh.Trimesh.face_areas] cache the pair.
    face_areas
        ``(n_faces,)`` face areas; see ``face_normals``.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``face_normals`` and ``face_areas`` are not all on one device.

    Warns
    -----
    UserWarning
        When the result is sensitive to rounding-level changes of the input (see Notes).

    Notes
    -----
    Every step divides by the mean of ``1 / |N . (V - L.V)|`` over the vertices. Where a vertex's
    normal residual is near zero -- a saddle, a bump's inflection -- that term dominates the mean
    and its value is set by rounding, so the whole result is chaotically sensitive to its input: a
    1e-7 relative change of the vertices can move it by a percent of the mesh's extent, in the
    reference implementation as here. The call measures the mean's relative uncertainty under the
    input's ``float32`` rounding on every pass and warns when it exceeds 1e-3. On a convex or
    otherwise saddle-free surface it stays near 1e-5.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`filter_humphrey`][ordito.smoothing.filter_humphrey]
    [`filter_taubin`][ordito.smoothing.filter_taubin]
    [`trimesh.smoothing.filter_mut_dif_laplacian`][]

    Examples
    --------
    The volume constraint inflates along the vertex normals after each pass, so a sphere keeps its
    volume instead of shrinking:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    volume = od.measures.volume(vertices, faces)
    kept = od.smoothing.filter_mut_dif_laplacian(vertices, faces)
    print(f"{od.measures.volume(kept, faces) / volume:.3f}")  # 1.000
    shrunk = od.smoothing.filter_mut_dif_laplacian(vertices, faces, volume_constraint=False)
    print(od.measures.volume(shrunk, faces) < volume)  # True
    ```
    """
    require_same_device(
        vertices=vertices, faces=faces, face_normals=face_normals, face_areas=face_areas
    )
    device = vertices.device
    n = vertices.size
    if n == 0 or iterations == 0:
        return _launch.clone(vertices)

    operator = _averaging_rows(vertices, faces, laplacian_operator)
    derive_normals = face_normals is None or face_areas is None
    deterministic = is_deterministic()
    # The call's ``float64`` tables, in one zeroed allocation: the normal sums (when derived), the
    # sensitivity, the constraint's three volumes (each a fixed-order block commit's buffer,
    # ``_signed_volume_into``) and slope and, with determinism off, the per-pass coefficient
    # slots.
    volume_size = _signed_volume_size(faces.size // 3) if volume_constraint else 0
    zeroed = _launch.carve(
        wp.float64,
        (
            3 * n if derive_normals and not deterministic else 0,
            1,
            volume_size,
            volume_size,
            volume_size,
            1 if volume_constraint else 0,
            0 if deterministic else 2 * iterations,
        ),
        device,
        zeroed=True,
    )
    normal_sums_flat, sensitivity, vol_ini, vol_probe, vol_cur, slope, adil_slots = zeroed
    # The ``float64`` iterates, in one allocation: ``L.v``, then under the constraint the widened
    # input, the eps probe and the ping-pong's other buffer; without it the (at most two) buffers
    # the passes between the first and the last ping-pong.
    spares = 1 if volume_constraint else min(iterations - 1, 2)
    iterates = _launch.carve(
        wp.vec3d, (n,) * (1 + (2 if volume_constraint else 0) + spares), device
    )
    lv = iterates[0]
    # The ``float64`` iterate. With no volume constraint the first pass reads the ``float32`` input
    # itself, widened as it is read, and the last writes the ``float32`` answer; the constraint
    # sums the input's own volume in ``float64``, so it starts from a widened copy, and its last
    # correction writes the answer.
    positions: _Positions = vertices
    if volume_constraint:
        positions = iterates[1]
        od.array.copyto(positions, vertices)
    spare_iterates = iterates[1 + (2 if volume_constraint else 0) :]

    # Vertex normals and eps are computed once from the input mesh and reused every pass, matching
    # the trimesh reference (which reads normals off the un-mutated mesh inside its loop).
    if face_normals is None or face_areas is None:
        # ``mean_vertex_normals`` of the derived face normals, which the scatter forms in its own
        # thread, so no normal table is written; the areas only for the constraint's probe step.
        n_faces = faces.size // 3
        normals = accumulate_and_normalize(
            n,
            faces,
            kernel_normals.SCATTER_UNIT_NORMALS[wp.float64],
            [vertices, faces],
            None if deterministic else normal_sums_flat.reshape((n, 3)),
        )
        face_areas = None
        if volume_constraint:
            face_areas = _launch.empty(n_faces, dtype=wp.float32, device=device)
            _launch.launch(
                kernel_triangles.face_areas,
                dim=n_faces,
                inputs=[vertices, faces, face_areas],
                device=device,
            )
    else:
        normals = mean_vertex_normals(n, faces, face_normals)

    out = _launch.empty(n, dtype=wp.vec3, device=device)
    # The other ``float64`` iterate of the ping-pong, taken by the first pass that writes it.
    nxt: wp.array[wp.vec3d] | None = None
    # The three volumes the constraint needs, kept on the device for the whole loop: the input's
    # (fixed), this pass's, and the eps-probe's, with the calibrated slope beside them. Reading any
    # of them back cost a full pipeline drain per smoothing pass -- and the pass count is the whole
    # point of this loop -- for arithmetic the two kernels below do themselves.
    #
    # All three are summed by ``_signed_volume_into``, deliberately the *same* reduction: the
    # correction is ``slope * (vol_ini - vol)``, a difference of two nearly equal volumes, so mixing
    # two summation orders would show up there magnified rather than in the last bits.
    constraint = None
    area_max = None
    if volume_constraint:
        # The largest face area, which sets the probe step ``0.01 * sqrt(max area)`` in the two
        # kernels that use it; areas are non-negative, so a zero seed is the maximum's identity.
        area_max = _launch.zeros(1, dtype=wp.float32, device=device)
        assert face_areas is not None
        if face_areas.size > 0:
            _launch.launch_tiled(
                kernel_reduce.extrema_1d("max", wp.float32, wp.get_device(device)),
                dim=[kernel_reduce.blocks_1d(face_areas.size)],
                inputs=[face_areas, area_max],
                block_dim=TILE_1D,
                device=device,
            )
        probe = iterates[2]
        _signed_volume_into(cast("wp.array[wp.vec3d]", positions), faces, vol_ini)
        constraint = (probe, vol_ini, vol_probe, vol_cur, slope)
    inv_n = wp.float64(1.0 / n)
    rows_per_block = kernel_smoothing.MUT_DIF_ROWS_PER_BLOCK
    n_blocks = (n + rows_per_block - 1) // rows_per_block
    # One ``(coefficients, sensitivity)`` row per block, rewritten by every pass and added in a
    # fixed order into the first two slots, so no pass clears it. With determinism off
    # (``ordito.config``) the commit is two slots the blocks add into by atomics, so each pass
    # takes its own pair of one buffer zeroed once, and no pass clears one.
    if deterministic:
        adil_sum, _ = _launch.block_partials(n_blocks, 2, wp.float64, device)
    else:
        adil_sum = adil_slots
    for index in range(iterations):
        if not deterministic:
            adil_sum = _launch.view(adil_slots, 2 * index, 2 * index + 2)
        # The mean diffusion coefficient is summed on device by the pass that applies the operator
        # and consumed by the step kernel directly, so the loop body issues no host synchronisation.
        _launch.launch_tiled(
            kernel_smoothing.MUT_DIF_ADIL_PASS[positions.dtype],
            dim=[n_blocks],
            inputs=[operator.offsets, operator.columns, operator.values, positions, normals, 2],
            outputs=[lv, adil_sum],
            block_dim=TILE_1D,
            device=device,
        )
        # The volume constraint's first pass also writes the eps probe its slope calibrates on.
        probe = constraint[0] if constraint is not None and index == 0 else None
        last = index == iterations - 1
        if nxt is None and (constraint is not None or not last):
            nxt = spare_iterates.pop()
        dst: _Positions = out if constraint is None and last else cast("wp.array[wp.vec3d]", nxt)
        _launch.launch(
            kernel_smoothing.MUT_DIF_STEP_SCALED[positions.dtype, dst.dtype],
            dim=n,
            inputs=[positions, lv, adil_sum, inv_n, wp.float64(lamb), normals, area_max],
            outputs=[dst, probe, sensitivity],
            device=device,
        )
        # The input is never written: a pass reading it hands the next one a fresh buffer.
        nxt = cast("wp.array[wp.vec3d]", positions) if positions.dtype == wp.vec3d else None
        positions = dst
        if constraint is not None:
            # Under the constraint every pass writes the ``float64`` ping-pong buffer.
            iterate = cast("wp.array[wp.vec3d]", dst)
            probe, vol_ini, vol_probe, vol_cur, slope = constraint
            _signed_volume_into(iterate, faces, vol_cur)
            if index == 0:
                _signed_volume_into(probe, faces, vol_probe)
            _launch.launch(
                kernel_smoothing.mut_dif_volume_correct,
                dim=n,
                inputs=[
                    normals,
                    vol_ini,
                    vol_cur,
                    vol_probe,
                    area_max,
                    wp.int32(1 if index == 0 else 0),
                    slope,
                ],
                outputs=[iterate, out if last else None],
                device=device,
            )

    # Host readback: the one number the warning decides on, read once after every pass is queued.
    uncertainty = float(read_scalar(sensitivity))
    if uncertainty > _MUT_DIF_SENSITIVITY_LIMIT:
        warnings.warn(
            "filter_mut_dif_laplacian: the mean diffusion coefficient every step divides by is "
            f"uncertain to {uncertainty:.2g} of itself from the input's float32 rounding alone: "
            "near-zero normal residuals (saddles, inflections) dominate it, so the result is "
            "sensitive to rounding-level changes of the input; see Notes.",
            stacklevel=2,
        )
    return out


def _signed_volume_size(n_faces: int) -> int:
    """
    Return the length of a [`_signed_volume_into`][ordito.smoothing._signed_volume_into] buffer.

    The fixed-order block commit's whatever the deterministic setting: the result slot, its ticket
    and a row a block (``_launch.block_partials_size`` with the setting on).
    """
    return kernel_reduce.blocks_1d(n_faces) + 2


def _signed_volume_into(
    positions: wp.array[wp.vec3d], faces: wp.array[wp.int32], out_volume: wp.array[wp.float64]
) -> None:
    """
    Sum the mesh's signed volume into ``out_volume[0]``, on the device.

    ``filter_mut_dif_laplacian``'s reduction, so that it reads no volume back to do arithmetic on:
    ``measures.volume``'s tiled kernel folding each block's faces as it forms them, its rows
    added in a fixed order by the last block, which resets its own ticket. ``out_volume`` is a
    zeroed buffer of [`_signed_volume_size`][ordito.smoothing._signed_volume_size] that a call
    overwrites, so it is reused with no clear; at that size the commit takes its fixed order
    whatever the deterministic setting, the same order every call (the per-face table and
    ``wp.utils.array_sum`` it replaced repeated too). An empty face buffer launches nothing and
    zeroes the buffer instead: zero is the honest volume of a mesh with no faces, and the
    correction reads it as "no correction".
    """
    n_faces = faces.size // 3
    if n_faces == 0:
        _launch.zero_(out_volume)
        return
    _launch.launch_tiled(
        kernel_measures.MESH_SIGNED_VOLUME[wp.vec3d],
        dim=[kernel_reduce.blocks_1d(n_faces)],
        inputs=[positions, faces, 1, out_volume],
        block_dim=TILE_1D,
        device=positions.device,
    )


class _VolumeConstraint(NamedTuple):
    """
    ``filter_laplacian``'s volume constraint, held on the device: nothing is read back.

    ``_anchor_volume`` captures the first four of ``measures.moments``' integrals of the input, its
    signed volume and first moment, into the first slots of their block-commit buffer, where they
    stay; ``_measure_volume`` sums the current volume in ``partials`` and forms the scale and the
    fixed initial centre into ``state`` in one launch (``kernel_smoothing.volume_rescale``), and
    ``_apply_volume_constraint`` does that and rescales. The arithmetic is the host
    version's -- the same reductions and the same centre rounding -- so the answer is too.

    The commit buffer is allocated once and re-anchored in place: a reproducible commit
    overwrites its result slots and resets its own ticket. The atomic one (determinism off when
    the constraint was built) adds into its slots, so ``pool`` holds ``anchors`` sets of them,
    zeroed once, and each anchor takes the next; only an anchor past those clears its slots first.
    ``moments`` is the current anchor's slots, ``anchors`` the anchors taken. ``boundary`` is the
    slot an anchor asked to ``certify`` adds the faces' edge hashes to (``_is_closed``).
    """

    faces: wp.array[wp.int32]
    device: wp.DeviceLike
    n_faces: int
    chunk_faces: int
    moment_blocks: int
    moments: wp.array[wp.float64]
    state: wp.array[wp.float64]
    partials: wp.array[wp.float64]
    boundary: wp.array[wp.int64]
    pool: wp.array[wp.float64] | None
    anchors: int


def _volume_constraint(
    faces: wp.array[wp.int32], device: wp.DeviceLike, anchors: int = 1
) -> _VolumeConstraint:
    """Allocate an unanchored constraint over ``faces``, room for ``anchors`` atomic anchors."""
    n_faces = faces.size // 3
    chunk_faces = kernel_measures.moment_chunk_faces(n_faces)
    moment_blocks = -(-n_faces // chunk_faces)
    # One zeroed allocation: the anchor's commit buffer (zeroed, so a constraint over no faces
    # reads a zero anchor: no rescale), the rescale state, the boundary's slot and the current
    # volume's fixed-order commit buffer, whose ticket starts at zero.
    reproducible = is_deterministic()
    moment_size = 4 * anchors
    if reproducible:
        moment_size = _launch.block_partials_size(moment_blocks, 4)
    moments, state, boundary, partials = _launch.carve(
        wp.float64, (moment_size, 4, 1, _signed_volume_size(n_faces)), device, zeroed=True
    )
    return _VolumeConstraint(
        faces,
        device,
        n_faces,
        chunk_faces,
        moment_blocks,
        moments if reproducible else _launch.view(moments, 0, 4),
        state,
        partials,
        _launch.view_as(boundary, wp.int64),
        None if reproducible else moments,
        0,
    )


def _anchor_volume(
    constraint: _VolumeConstraint, vertices: wp.array[wp.vec3], *, certify: bool = False
) -> _VolumeConstraint:
    """
    Return ``constraint`` anchored to the volume and centre of mass of ``vertices``.

    With ``certify`` the pass leaves what ``_is_closed`` reads too; a constraint is asked once.
    """
    if constraint.n_faces == 0:
        return constraint
    moments = constraint.moments
    if constraint.pool is not None and constraint.anchors > 0:
        # The atomic commit adds into its result slots (the reproducible one overwrites them):
        # the next unused set, or the last set cleared once every set has been used.
        k = 4 * constraint.anchors
        if k < constraint.pool.size:
            moments = _launch.view(constraint.pool, k, k + 4)
        else:
            _launch.zero_(moments)
    # Fixed-order block partials, so the anchor (and the rescale it sets) repeats bit for bit on
    # CUDA while determinism is on. The volume is the integrals' first, so it takes no pass of its
    # own.
    _launch.launch_tiled(
        kernel_measures.centroid_integrals,
        dim=[constraint.moment_blocks],
        inputs=[
            vertices,
            constraint.faces,
            constraint.chunk_faces,
            4,
            moments,
            constraint.boundary if certify else None,
        ],
        block_dim=TILE_1D,
        device=constraint.device,
    )
    return constraint._replace(moments=moments, anchors=constraint.anchors + 1)


def _is_closed(constraint: _VolumeConstraint) -> bool:
    """Return whether the faces a ``certify`` anchor read have no boundary."""
    # Host readback: it decides which launches the filter issues.
    return read_scalar(constraint.boundary) == 0


def _measure_volume(constraint: _VolumeConstraint, positions: wp.array[wp.vec3d]) -> None:
    """Form the rescale of ``positions`` back to the anchored volume in ``constraint.state``."""
    if constraint.n_faces == 0:
        # The state's zero scale rescales nothing.
        return
    _launch.launch_tiled(
        kernel_smoothing.volume_rescale,
        dim=[kernel_reduce.blocks_1d(constraint.n_faces)],
        inputs=[
            positions,
            constraint.faces,
            constraint.moments,
            constraint.partials,
            constraint.state,
        ],
        block_dim=TILE_1D,
        device=constraint.device,
    )


def _apply_volume_constraint(
    constraint: _VolumeConstraint,
    positions: wp.array[wp.vec3d],
    *,
    out: wp.array[wp.vec3] | None = None,
) -> None:
    """Rescale ``positions`` back to the anchored volume, in place or narrowed into ``out``."""
    device = constraint.device
    _measure_volume(constraint, positions)
    if out is None:
        _launch.launch(
            kernel_smoothing.rescale_to_volume,
            dim=positions.size,
            inputs=[constraint.state, positions],
            device=device,
        )
    else:
        _launch.launch(
            kernel_smoothing.rescale_to_volume_narrowed,
            dim=positions.size,
            inputs=[constraint.state, positions, out],
            device=device,
        )


def filter_implicit_fairing(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lamb: float = 0.1,
    iterations: int = 10,
    *,
    pin_boundary: bool = True,
    conformalized: bool = False,
) -> wp.array[wp.vec3]:
    """
    Implicit fairing with the cotangent Laplace-Beltrami operator (Desbrun et al.).

    Solves the backward-Euler diffusion ``(M - lamb L) V' = M V`` each pass, where ``L`` is the
    cotangent stiffness matrix ([`cotmatrix`][ordito.laplacian.cotmatrix]) and ``M`` the
    barycentric lumped mass matrix ([`mass_matrix`][ordito.laplacian.mass_matrix]). By default both
    are recomputed from the current geometry every pass, which is mean-curvature flow; with
    ``conformalized`` the stiffness stays the input's and only the mass follows the surface, which
    is the conformalized mean-curvature flow of Kazhdan, Solomon and Ben-Chen (2012; libigl tutorial
    205). A single pass is the same either way. The solve uses ``float64`` throughout.

    Mean-curvature flow develops singularities: thin parts (a neck, an ear, a tube) shrink fastest
    and pinch off in finite time, whatever the time step. As they do, their triangles degenerate,
    the cotangent weights rebuilt from them grow without bound (a zero-area triangle contributes
    none), the system's conditioning collapses -- each pass's solve takes orders of magnitude more
    iterations -- and positions on the collapsing region stop meaning anything. That is the flow,
    not the solver. The conformalized flow keeps the input's weights, so its system stays about as
    well conditioned as the first pass's and a thin part thins without pinching off; it still
    shrinks the surface (toward a point on a closed mesh, toward the pinned rim on an open one), so
    a long enough flow still flattens triangles. Its reference geometry is each call's input:
    continue a conformalized flow by asking for more ``iterations``, since a second call restarts
    it from the first call's output and a sequence of single-pass calls is the ordinary flow.

    On a mesh with an open boundary the flow needs a boundary condition, which is what
    ``pin_boundary`` supplies: without one the unconstrained boundary is pulled inward, collapsing
    the triangles there, and further passes diverge rather than degrade gracefully. Pinning turns
    the pass into a Dirichlet problem over the interior, which is the formulation Desbrun et al.
    give for a surface with boundary.

    A closed mesh has no boundary, so ``pin_boundary`` costs nothing and changes nothing there --
    the solve is over every vertex either way, and curvature flow on a closed surface still shrinks
    it (a sphere contracts toward a point, which is the method working, not failing).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    lamb
        Diffusion time step. Larger values smooth faster; the implicit solve is unconditionally
        stable.
    iterations
        Number of smoothing passes.
    pin_boundary
        Hold boundary vertices at their input positions and solve only for the interior. A no-op on
        a closed mesh. Set ``False`` for the unconstrained flow, which is free to shrink the
        boundary — expect [`solve_spd`][ordito.linalg.solve_spd] to warn once it stops converging.
    conformalized
        Keep the input's cotangent stiffness for every pass and rebuild only the mass: the
        conformalized flow, which stays well posed where the ordinary flow pinches.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`cotmatrix`][ordito.laplacian.cotmatrix]
    [`mass_matrix`][ordito.laplacian.mass_matrix]

    Examples
    --------
    Mean-curvature flow contracts a closed surface, and keeps the pinned rim of an open one in
    place:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    faired = od.smoothing.filter_implicit_fairing(vertices, faces, iterations=5)
    print(od.measures.volume(faired, faces) < od.measures.volume(vertices, faces))  # True

    cap_vertices, cap_faces = od.creation.sphere_cap(subdivisions=2)
    faired_cap = od.smoothing.filter_implicit_fairing(cap_vertices, cap_faces, iterations=5)
    rim = od.boundary.boundary_vertex_indices(cap_vertices, cap_faces).numpy()
    print((faired_cap.numpy()[rim] == cap_vertices.numpy()[rim]).all())  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    device = vertices.device
    n = vertices.size
    n_faces = faces.size // 3
    if n == 0 or n_faces == 0 or iterations == 0:
        return _launch.clone(vertices)

    positions = _as_vec3d(vertices)

    # Boundary topology is fixed for the whole flow, so the partition is built once. ``None`` means
    # "solve over every vertex" -- either the caller asked for the unconstrained flow, or the mesh
    # is closed and there is nothing to pin.
    dirichlet = _dirichlet_state(faces, n, device) if pin_boundary else None
    if dirichlet is not None and dirichlet.n_free == 0:
        # Every vertex is pinned, so the flow has no unknown to move and the pass is the identity.
        return _as_vec3(positions)

    # The sparsity depends on the connectivity alone, so it is built once for every pass.
    pattern = laplacian.mesh_operator_pattern(faces, n)
    # The conformalized flow keeps the input's stiffness for every pass; only the mass follows the
    # surface. The ordinary flow's stiffness is never stored: each pass forms its rows from the
    # half-cotangents inside the system kernel.
    fixed_stiffness = (
        laplacian.cotmatrix(vertices, faces, dtype=wp.float64, pattern=pattern).values
        if conformalized
        else _launch.empty(0, dtype=wp.float64, device=device)
    )
    # Per-face scratch every pass rewrites: the half-cotangents (unread by the conformalized flow)
    # and the exact area sums, which each face pass adds into from zero (the row pass clears every
    # entry it reads).
    cot_entries = odt.empty_2d((0 if conformalized else n_faces, 3), wp.float64, device=device)
    area_sums = _launch.zeros(n, dtype=wp.float64, device=device)
    n_rows = n if dirichlet is None else dirichlet.n_free
    fairing = _FairingSolver(vertices, dirichlet, _fairing_trial_rounds(n_rows, iterations, device))
    # Each pass's system values are a new buffer (the solver's state for one pass's operator must
    # not see the next one's), over a pattern fixed for the whole flow: the mesh pattern, or for the
    # Dirichlet pass its interior block, extracted once from it (the values that extraction reads
    # and writes are the first pass's buffer, which that pass then overwrites).
    first_values = _launch.empty(pattern.columns.size, dtype=wp.float64, device=device)
    template = od.array.bsr_from_csr(n, n, pattern.offsets, pattern.columns, first_values)
    if dirichlet is None:
        fixed_mask = free_map = None
        solution_2d = _component_columns(n, device)
    else:
        template, _ = twl.assemble_interior_system(
            template,
            dirichlet.fixed_mask,
            dirichlet.free_map,
            odt.empty_2d((0, n), wp.float64, device=device),
            dirichlet.n_free,
        )
        first_values = template.values
        fixed_mask, free_map = dirichlet.fixed_mask, dirichlet.free_map
        solution_2d = dirichlet.solution
    rhs = _component_columns(n_rows, device)
    # Viewed once: the solution buffer is never rebound.
    solution_rows = [odt.as_dense(solution_2d[column]) for column in range(3)]
    # The first pass reads the input itself: ``positions`` is its exact widening. Every pass then
    # writes the next one's ``wp.vec3`` positions beside its ``wp.vec3d`` ones, and the last pass's
    # are the answer. Two buffers alternate as those positions: a pass reads the last pass's and
    # writes the other.
    current = vertices
    narrowed: list[wp.array[wp.vec3]] = []
    rows_per_block = int(kernel_smoothing.FAIRING_ROWS_PER_BLOCK)
    for index in range(iterations):
        # Two launches assemble a pass: the face pass (half-cotangents of ``current`` -- the
        # ordinary flow re-linearises on the moving surface -- and the exact area sums), then one
        # row pass forming ``M - lamb L`` (or its interior block), the right-hand side and the CG
        # seed.
        _launch.launch(
            kernel_laplacian.cotmatrix_entries_and_area_sums_float64,
            dim=n_faces,
            inputs=[current, faces, wp.int32(not conformalized)],
            outputs=[cot_entries, area_sums],
            device=device,
        )
        if first_values is not None:
            values, first_values = first_values, None
        else:
            values = _launch.empty_like(template.values)
        _launch.launch_tiled(
            kernel_smoothing.fairing_system_rows,
            dim=(n + rows_per_block - 1) // rows_per_block,
            inputs=[
                pattern.offsets,
                pattern.columns,
                pattern.run_start,
                pattern.keys,
                wp.int32(pattern.n_keys),
                pattern.order,
                cot_entries,
                fixed_stiffness,
                area_sums,
                wp.float64(-float(lamb)),
                fixed_mask,
                free_map,
                positions,
                template.offsets,
                template.columns,
            ],
            outputs=[values, rhs, solution_2d],
            block_dim=rows_per_block,
            device=device,
        )
        system = od.array.bsr_with_values(template, values)
        # One batched solve advances all three columns together; ``M - lamb L`` over the whole mesh
        # (or its interior block) is a solve long enough for the polynomial preconditioner.
        fairing = _solve_fairing_pass(fairing, system, rhs, solution_2d, maxiter=10 * n_rows)
        if index < 2:
            narrowed.append(_launch.empty(n, dtype=wp.vec3, device=device))
        current = narrowed[index % 2]
        if dirichlet is None:
            _launch.map(
                kernel_smoothing.combine_components_narrowed,
                solution_rows[0],
                solution_rows[1],
                solution_rows[2],
                out=[positions, current],
            )
        else:
            _launch.launch(
                kernel_smoothing.scatter_free_positions,
                dim=n,
                inputs=[
                    dirichlet.fixed_mask,
                    dirichlet.free_map,
                    solution_rows[0],
                    solution_rows[1],
                    solution_rows[2],
                    positions,
                    current,
                ],
                device=device,
            )

    return current


class _FairingSolver(NamedTuple):
    """
    How ``filter_implicit_fairing``'s passes are solved: by iteration, or a refactored Cholesky.

    Every pass's system has the first one's pattern (the connectivity and the pinned set are fixed),
    so a factorization's analysis is done once and each later pass refactors the new values. An
    iterated pass's Jacobi-Chebyshev round count decides, with one read: at
    ``trial_rounds`` (``_fairing_trial_rounds``) a factorization and the later passes' refactors
    cost less than the iteration, so the pass stops there, is factored and is solved directly from
    its iterate. With none to try, as on the CPU, the first pass is factored at once.

    Every iterated pass decides again until one reaches the threshold: as the surface pinches or
    shrinks, its system's iteration grows by orders of magnitude within a few passes, from a first
    pass that may be well under the threshold (a well-shaped torus at ``lamb=1``: 12, 17, 41, then
    136 rounds). The conformalized flow's does too: its stiffness stays the input's, but its mass
    goes with the surface. A factorization that fails to build (over the memory budget, or its
    pass's system not definite in ``float64``) is not attempted again. A later refactor that fails
    -- a pinched pass's system can be singular to ``float64`` -- leaves that pass to the iteration,
    and the next pass refactors again once an iterated pass is long enough. Held for one call only;
    nothing outlives it.
    """

    vertices: wp.array[wp.vec3]
    dirichlet: _Dirichlet | None
    # One count for the whole call: the recorded iteration is reused under one cap, pass to pass.
    trial_rounds: int
    factor: SparseCholesky | None = None
    # Whether the next pass refactors ``factor``: cleared for the passes after a refactor failed,
    # until an iterated pass is again long enough to make another attempt pay.
    refactor: bool = False
    # Set once no later pass decides: the analysis itself failed.
    decided: bool = False


def _solve_fairing_pass(
    solver: _FairingSolver,
    system: odt.BsrMatrix[wp.float64],
    rhs: odt.Array2dFloat,
    solution: odt.Array2dFloat,
    *,
    maxiter: int,
) -> _FairingSolver:
    """Solve one pass's system for the three coordinate columns; return the next pass's solver."""
    if solver.factor is not None and solver.refactor:
        try:
            solver.factor.refactor(system)
        except ValueError:
            # Not definite in ``float64``: a pinching surface's needles reach that while the
            # iteration still converges. The analysis is kept for a later pass.
            solver = solver._replace(refactor=False)
        else:
            solver.factor.solve(rhs, solution, tol=twl.CG_TOLERANCE)
            return solver
    # A pass that may still be factored iterates only up to the round count that decides it:
    # past that the factorization solves this pass too, from the iterate reached. A long first
    # pass (a time step large against the mesh, whose system is then the Laplacian's) would
    # otherwise iterate to convergence before the decision it has already settled.
    probe = not solver.decided and solver.factor is None
    if not probe or solver.trial_rounds > 0:
        result = twl.solve_spd_columns(
            system,
            rhs,
            solution,
            tol=twl.CG_TOLERANCE,
            maxiter=min(maxiter, solver.trial_rounds) if probe else maxiter,
            preconditioner="chebyshev",
        )
        if solver.decided:
            return solver
        iterations = result[0]
        # One read per iterated pass while a decision is open: whether the iteration is long enough
        # to factor.
        count = int(read_scalar(iterations, 0)) if isinstance(iterations, wp.array) else iterations
        if count < solver.trial_rounds:
            return solver
    solver = solver._replace(refactor=True)
    if solver.factor is not None:
        return solver
    # Ordered by the input's positions: a geometric ordering is cheaper to factor than the
    # pattern's own, and the flow moves the vertices too little to spoil it.
    dirichlet = solver.dirichlet
    coordinates = (
        solver.vertices
        if dirichlet is None
        else twl.free_coordinates(
            solver.vertices, dirichlet.fixed_mask, dirichlet.free_map, dirichlet.n_free
        )
    )
    try:
        factor = sparse_cholesky(system, coordinates)
    except ValueError:
        # The probe stopped at its cap; the iteration finishes the pass from where it stopped.
        twl.solve_spd_columns(
            system, rhs, solution, tol=twl.CG_TOLERANCE, maxiter=maxiter, preconditioner="chebyshev"
        )
        return solver._replace(refactor=False, decided=True)
    factor.solve(rhs, solution, tol=twl.CG_TOLERANCE)
    return solver._replace(factor=factor)


def _fairing_trial_rounds(n_rows: int, iterations: int, device: wp.DeviceLike) -> int:
    """
    Jacobi-Chebyshev rounds a pass of ``iterations`` may take before its system is factored.

    What a later pass costs in rounds once refactored and solved, and the analysis and first
    factorization shared among the passes. Zero on the CPU, which factors from the first pass on.
    """
    if not wp.get_device(device).is_cuda:
        return 0
    refactor = _FAIRING_REFACTOR_ROUNDS * max(1.0, (n_rows / _FAIRING_LEVEL_ROWS) ** (1.0 / 3.0))
    return math.ceil(refactor + _FAIRING_ANALYSIS_ROUNDS / iterations)


# What a refactor and a solve are worth in rounds on CUDA, up to how many rows, and growing as the
# cube root of the rows past them; and what the analysis and the first factorization are worth.
_FAIRING_REFACTOR_ROUNDS = 11.0
_FAIRING_LEVEL_ROWS = 41_000
_FAIRING_ANALYSIS_ROUNDS = 49.0


class _Dirichlet(NamedTuple):
    """Everything a boundary-pinned fairing pass needs, built once because the boundary is fixed."""

    fixed_mask: wp.array[wp.bool]
    free_map: wp.array[wp.int32]
    n_free: int
    solution: odt.Array2dFloat
    """``(3, n_free)`` scratch for the reduced solve."""


def _dirichlet_state(faces: wp.array[wp.int32], n: int, device: wp.DeviceLike) -> _Dirichlet | None:
    """
    Boundary-pinned solve state, or ``None`` when there is no boundary to pin.

    Returning ``None`` for a closed mesh is deliberate: it routes the caller down the unreduced
    path, so a watertight input runs exactly the same code as it did before pinning existed.
    """
    # The fixed mask straight off the halfedge mates (no index list, scan or readback); "no
    # boundary" is then read off the one readback ``free_partition`` already makes.
    mates = od.halfedge.halfedge_mates(faces, n)
    fixed_mask = _launch.zeros(n, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_boundary.write_boundary_vertices,
        dim=mates.size,
        inputs=[mates, faces, True],
        outputs=[fixed_mask],
        device=device,
    )
    free_map, n_free = twl.free_partition(fixed_mask)
    if n_free == n:
        return None
    # ``n_free == 0`` is *not* folded into the ``None`` above, although it too has nothing to
    # solve: ``None`` means "no boundary, so run unconstrained", and a mesh whose every vertex is
    # on the boundary (a single triangle, a fan, a strip, a small hole patch) would then have the
    # unconstrained flow move every vertex the caller asked to pin. The caller reads ``n_free`` and
    # returns the input unchanged instead.
    # The prescribed values are the pinned vertices' ``positions``, which no pass writes. Every
    # element of the solution is written before it is read: each pass's seed writes every free row
    # before the solve reads it.
    return _Dirichlet(fixed_mask, free_map, n_free, _component_columns(n_free, device))


def _component_columns(n: int, device: wp.DeviceLike) -> odt.Array2dFloat64:
    """
    ``(3, n)`` ``float64`` scratch holding one vertex-position component per row.

    Rank 2 rather than three separate buffers so the whole thing reaches
    [`solve_spd_columns`][ordito.linalg.solve_spd_columns]: the three components share one
    operator, so batching them advances all three in a single Krylov iteration whose count is the
    worst column's rather than the sum of three separate solves. Both that solver and ``wp.map``'s
    multi-output form read the rows as contiguous slices of this one allocation.
    """
    return odt.as_array2d(_launch.empty((3, n), dtype=wp.float64, device=device), wp.float64)


def smooth_region_fixed_rim(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    free_mask: wp.array[wp.bool],
    stabilizer: float = 0.0,
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Reposition a free vertex region as the umbrella-Laplacian solution with a sharp fixed boundary.

    The free vertices (``free_mask``) are moved to the solution of the graph-Laplacian Dirichlet
    system ``(D - W) x = b`` (unit edge weights), where the fixed one-ring neighbours are folded
    into ``b``, so the region rim stays sharp
    (a hard C⁰ constraint). Fixed vertices keep their positions.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    free_mask
        ``(n_vertices,)`` mask of the vertices to reposition.
    stabilizer
        Optional attraction to the original position (adds to the diagonal), which also places a
        free component no fixed vertex touches. Defaults to ``0``.
    unique_edges, inverse
        ``(n_edges, 2)`` and ``(3 * n_faces,)`` [`edges_unique`][ordito.edges.edges_unique] pair
        for ``faces`` when the caller holds it --
        [`Trimesh.edges_unique`][ordito.mesh.Trimesh.edges_unique] and
        [`Trimesh.edges_unique_inverse`][ordito.mesh.Trimesh.edges_unique_inverse] -- to spare the
        edge sort the region's topology starts from. Trusted, not checked. Both must be given
        together; either being ``None`` rebuilds them.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` new vertex positions on ``vertices.device`` (a copy; fixed vertices
        unchanged).

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``free_mask``, ``unique_edges`` and ``inverse`` are not all on
        one device.

    See Also
    --------
    [`smooth_region`][ordito.smoothing.smooth_region]
    [`smooth_region_boundary`][ordito.smoothing.smooth_region_boundary]
        The third case: smooths the rim's own path rather than the surface on either side of it.
    [`fill_smooth`][ordito.holes.fill_smooth]

    Notes
    -----
    A free connected component that touches no fixed vertex is placed by no equation: its
    umbrella rows fix its shape only up to a translation. At ``stabilizer=0`` such a component is
    returned where it was; a positive ``stabilizer`` places it, pulling it toward its input while
    it smooths.

    A free vertex that no face refers to contributes no row, so the solve does not constrain it
    and it is returned where it was. That is what the ``solution`` seed decides rather than the
    system: it is seeded with the current positions, not with zeros.

    Examples
    --------
    The 9 interior vertices of a flat grid are lifted at random; with the flat rim held fixed, the
    smooth solution is the plane again:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    bumpy = vertices.numpy()
    interior = (np.abs(bumpy[:, :2]) < 0.4).all(axis=1)
    bumpy[interior, 2] = np.random.default_rng(0).uniform(-0.2, 0.2, int(interior.sum()))
    bumpy = wp.array(bumpy, dtype=wp.vec3)
    free_mask = wp.array(interior, dtype=wp.bool)
    smoothed = od.smoothing.smooth_region_fixed_rim(bumpy, faces, free_mask)
    print(np.abs(smoothed.numpy()[:, 2]).max() < 1e-5)  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        free_mask=free_mask,
        unique_edges=unique_edges,
        inverse=inverse,
    )
    piece = _region_piece(vertices, faces, free_mask)
    if piece is not None:
        free = od.array.gather(free_mask, piece.vertex_index)
        moved = smooth_region_fixed_rim(piece.vertices, piece.faces, free, stabilizer)
        return _with_piece_vertices(vertices, piece, moved)
    edges = None if unique_edges is None or inverse is None else (unique_edges, inverse)
    region = _region_topology(vertices, faces, free_mask, edges)
    if region is None:
        return _launch.clone(vertices)
    return _solve_region_fixed_rim(vertices, faces, free_mask, region, stabilizer)


def smooth_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    free_mask: wp.array[wp.bool],
    edge_weights: str = "cotan",
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
) -> wp.array[wp.vec3]:
    """
    Reposition a free vertex region so the surface is smooth across the region boundary too.

    Every vertex in the region and its first fixed ring contributes the umbrella equation
    ``p_v = Σ_d (w_vd / ΣW) p_d``; free vertices are unknowns and fixed neighbours move to the
    right-hand side. The normal equations ``(MᵀM) x = Mᵀ b`` are solved per
    coordinate, giving a patch that is smooth (C¹) *across* the region rim, unlike the sharp-rim
    [`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    free_mask
        ``(n_vertices,)`` mask of the vertices to reposition.
    edge_weights
        ``"cotan"`` (default, clamped cotangent weights) or ``"unit"`` (uniform).
    unique_edges, inverse
        ``(n_edges, 2)`` and ``(3 * n_faces,)`` [`edges_unique`][ordito.edges.edges_unique] pair
        for ``faces`` when the caller holds it --
        [`Trimesh.edges_unique`][ordito.mesh.Trimesh.edges_unique] and
        [`Trimesh.edges_unique_inverse`][ordito.mesh.Trimesh.edges_unique_inverse] -- to spare the
        edge sort the region's topology starts from. Trusted, not checked. Both must be given
        together; either being ``None`` rebuilds them.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` new vertex positions on ``vertices.device`` (a copy; fixed vertices
        unchanged).

    Raises
    ------
    ValueError
        If ``edge_weights`` is not ``"cotan"`` or ``"unit"``, or if the normal equations would
        hold more terms than ``int32`` indices address: each neighbour of a vertex gathers that
        vertex's whole row, so the count grows as the square of the largest valences (a fan whose
        apex has tens of thousands of edges).
    RuntimeError
        If ``vertices``, ``faces``, ``free_mask``, ``unique_edges`` and ``inverse`` are not all on
        one device.

    See Also
    --------
    [`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim]
    [`smooth_region_boundary`][ordito.smoothing.smooth_region_boundary]
        The third case: smooths the rim's own path rather than the surface on either side of it.
    [`fill_smooth`][ordito.holes.fill_smooth]

    Notes
    -----
    A free vertex that no face refers to contributes no row, so the least-squares system does not
    constrain it and it is returned where it was. That is what the ``solution`` seed decides rather
    than the system: it is seeded with the current positions, not with zeros.

    A free connected component with no fixed neighbour -- a fragment lying wholly inside the
    region -- is likewise returned where it was: its equations fix its shape only up to a
    translation, so the system does not place it.

    Examples
    --------
    The 9 interior vertices of a flat grid are lifted at random; with the flat rim held fixed, the
    smooth solution is the plane again:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    bumpy = vertices.numpy()
    interior = (np.abs(bumpy[:, :2]) < 0.4).all(axis=1)
    bumpy[interior, 2] = np.random.default_rng(0).uniform(-0.2, 0.2, int(interior.sum()))
    bumpy = wp.array(bumpy, dtype=wp.vec3)
    free_mask = wp.array(interior, dtype=wp.bool)
    smoothed = od.smoothing.smooth_region(bumpy, faces, free_mask, edge_weights="unit")
    print(np.abs(smoothed.numpy()[:, 2]).max() < 1e-5)  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        free_mask=free_mask,
        unique_edges=unique_edges,
        inverse=inverse,
    )
    piece = _region_piece(vertices, faces, free_mask)
    if piece is not None:
        free = od.array.gather(free_mask, piece.vertex_index)
        moved = smooth_region(piece.vertices, piece.faces, free, edge_weights)
        return _with_piece_vertices(vertices, piece, moved)
    edges = None if unique_edges is None or inverse is None else (unique_edges, inverse)
    region = _region_topology(vertices, faces, free_mask, edges)
    if region is None:
        return _launch.clone(vertices)
    return _solve_region_smooth(vertices, faces, free_mask, region, edge_weights)


@overload
def refine_and_smooth_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_vertices_before: int,
    patch_face_mask: wp.array[wp.bool],
    max_edge: float,
    max_edge_splits: int,
    max_angle_change_after_flip: float,
    smooth_curvature: bool,
    smooth_boundary: bool,
    natural_smooth: bool,
    edge_weights: str,
    *,
    refine: Literal["max_edge", "density"] = "max_edge",
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def refine_and_smooth_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_vertices_before: int,
    patch_face_mask: wp.array[wp.bool],
    max_edge: float,
    max_edge_splits: int,
    max_angle_change_after_flip: float,
    smooth_curvature: bool,
    smooth_boundary: bool,
    natural_smooth: bool,
    edge_weights: str,
    *,
    refine: Literal["max_edge", "density"] = "max_edge",
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
def refine_and_smooth_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_vertices_before: int,
    patch_face_mask: wp.array[wp.bool],
    max_edge: float,
    max_edge_splits: int,
    max_angle_change_after_flip: float,
    smooth_curvature: bool,
    smooth_boundary: bool,
    natural_smooth: bool,
    edge_weights: str,
    *,
    refine: Literal["max_edge", "density"] = "max_edge",
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Subdivide the patch and smooth its new vertices.

    Shared finisher of [`fill_smooth`][ordito.holes.fill_smooth] and
    [`stitch_smooth`][ordito.holes.stitch_smooth].

    ``refine`` selects the subdivision criterion, and the two are genuinely different questions
    rather than two tunings of one: ``"max_edge"`` bisects region edges longer than ``max_edge``
    ([`remesh.subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]), and
    ``"density"`` splits region triangles at their centroid while their sampling is coarser than
    the surrounding mesh's -- Liepa's criterion, in
    [`remesh.refine_region_to_density`][ordito.remesh.refine_region_to_density]. ``max_edge`` and
    ``max_edge_splits`` are ignored under ``"density"``, which takes its target from the mesh
    instead of from an argument.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions, patch included.
    faces
        ``(3 * n_faces,)`` triangle index buffer, patch included.
    n_vertices_before
        Vertex count before the patch was appended. Everything at or above this index is a patch
        vertex, which is how the smooth step finds the vertices it may move.
    patch_face_mask
        ``(n_faces,)`` flag marking the patch faces to refine and smooth.
    max_edge
        Target edge length for ``refine="max_edge"``. Ignored under ``"density"``.
    max_edge_splits
        Soft cap on the number of edge splits during subdivision. Ignored under ``"density"``.
    max_angle_change_after_flip
        Dihedral-angle-change gate for the Delaunay flip pass, in radians.
    smooth_curvature
        When ``True``, smooth the new patch vertices after subdivision. When ``False`` the function
        returns straight after refining.
    smooth_boundary
        When ``True``, let the patch rim move as well as its interior.
    natural_smooth
        When ``True``, additionally grow a collar around the patch and smooth it so the patch blends
        into the surrounding surface.
    edge_weights
        Laplacian edge weights for the smooth solve: ``"cotan"`` or ``"unit"``.
    refine
        Subdivision criterion, as above.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_new_vertices,)`` positions, the input's plus whatever subdivision appended, with the
        patch smoothed when ``smooth_curvature``.
    faces : wp.array[wp.int32]
        ``(3 * n_new_faces,)`` flat triangle index buffer of the refined mesh.
    patch_face_mask : wp.array[wp.bool]
        ``(n_new_faces,)`` patch mask carried through the refinement, one flag per face of the
        *returned* buffer -- longer than the input mask, since subdivision adds faces.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: the refinement's, each inserted vertex
        interpolating the vertices of the edge or face it split and each face naming the face it
        was cut from. The smoothing moves vertices without changing where they came from, so a
        float field carried through it is the interpolation the refinement placed them by, not
        the smoothed positions.

    Raises
    ------
    ValueError
        If ``refine`` is neither ``"max_edge"`` nor ``"density"``, or if the smoothing's normal
        equations would hold more terms than ``int32`` indices address
        ([`smooth_region`][ordito.smoothing.smooth_region]).
    RuntimeError
        If ``vertices``, ``faces`` and ``patch_face_mask`` are not all on one device.

    Examples
    --------
    Refine the four central cells of a flat grid to edges of at most 0.1, smoothing the inserted
    vertices; a flat patch stays flat:

    ```python
    import math

    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    corners = vertices.numpy()[faces.numpy().reshape(-1, 3)]
    patch = wp.array((np.abs(corners.mean(axis=1)[:, :2]) < 0.25).all(axis=1), dtype=wp.bool)
    new_vertices, new_faces, new_patch = od.smoothing.refine_and_smooth_region(
        vertices,
        faces,
        vertices.shape[0],
        patch,
        max_edge=0.1,
        max_edge_splits=1000,
        max_angle_change_after_flip=math.radians(30.0),
        smooth_curvature=True,
        smooth_boundary=False,
        natural_smooth=False,
        edge_weights="cotan",
    )
    print(int(patch.numpy().sum()), int(new_patch.numpy().sum()))  # 8 128
    print(np.abs(new_vertices.numpy()[:, 2]).max() < 1e-5)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, patch_face_mask=patch_face_mask)
    device = faces.device
    edges: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None
    provenance: od.interpolation.Provenance | None = None
    if refine == "density":
        if return_provenance:
            vertices, faces, patch_face_mask, provenance = od.remesh.refine_region_to_density(
                vertices,
                faces,
                patch_face_mask,
                max_angle_change=max_angle_change_after_flip,
                return_provenance=True,
            )
        else:
            vertices, faces, patch_face_mask = od.remesh.refine_region_to_density(
                vertices, faces, patch_face_mask, max_angle_change=max_angle_change_after_flip
            )
    elif refine == "max_edge" and smooth_curvature:
        # The refinement already holds the sort of its result's edges, which the smoothing below
        # groups; a mesh large enough to be smoothed by its piece alone has no use for it.
        whole_edges = natural_smooth or not _takes_region_piece(faces, refined=True)
        if return_provenance:
            refined_with = od.remesh.subdivide_region_to_size(
                vertices,
                faces,
                patch_face_mask,
                max_edge=max_edge,
                max_splits=max_edge_splits,
                max_angle_change=max_angle_change_after_flip,
                max_iter=_LONGEST_FIRST_PASSES,
                longest_first=True,
                return_edges=whole_edges,
                return_provenance=True,
            )
            vertices, faces, patch_face_mask, *held, provenance = refined_with
        else:
            refined = od.remesh.subdivide_region_to_size(
                vertices,
                faces,
                patch_face_mask,
                max_edge=max_edge,
                max_splits=max_edge_splits,
                max_angle_change=max_angle_change_after_flip,
                max_iter=_LONGEST_FIRST_PASSES,
                longest_first=True,
                return_edges=whole_edges,
            )
            vertices, faces, patch_face_mask, *held = refined
        if whole_edges:
            unique_edges, inverse = held
            edges = (odt.as_array2d(unique_edges, wp.int32), cast("wp.array[wp.int32]", inverse))
    elif refine == "max_edge":
        if return_provenance:
            vertices, faces, patch_face_mask, provenance = od.remesh.subdivide_region_to_size(
                vertices,
                faces,
                patch_face_mask,
                max_edge=max_edge,
                max_splits=max_edge_splits,
                max_angle_change=max_angle_change_after_flip,
                max_iter=_LONGEST_FIRST_PASSES,
                longest_first=True,
                return_provenance=True,
            )
        else:
            vertices, faces, patch_face_mask = od.remesh.subdivide_region_to_size(
                vertices,
                faces,
                patch_face_mask,
                max_edge=max_edge,
                max_splits=max_edge_splits,
                max_angle_change=max_angle_change_after_flip,
                max_iter=_LONGEST_FIRST_PASSES,
                longest_first=True,
            )
    else:
        raise ValueError(f"unknown refine {refine!r}, expected 'max_edge' or 'density'")
    if not smooth_curvature:
        return _with_provenance(vertices, faces, patch_face_mask, provenance)

    # A small patch in a large mesh is smoothed over the faces around it. The seam's own region
    # (``natural_smooth``) grows over the mesh, and takes all of it.
    whole = vertices, faces
    piece = None
    grown = vertices.size > n_vertices_before
    if grown and not natural_smooth and _takes_region_piece(faces, refined=True):
        new = _launch.zeros(vertices.size, dtype=wp.bool, device=device)
        _launch.view(new, n_vertices_before, vertices.size).fill_(True)
        piece = _region_piece(vertices, faces, new)
    if piece is not None:
        vertices, faces, edges = piece.vertices, piece.faces, None

    n = vertices.size
    # One edge grouping serves the boundary mask and both regions' topology: the solves move
    # vertices, never connectivity.
    counts = None
    if edges is None:
        unique_edges, inverse, counts = od.edges.edges_unique(
            faces, n_vertices=n, validate=False, return_counts=True
        )
        edges = (unique_edges, inverse)
    bd_mask = _boundary_verts_mask(n, edges, device, counts)
    # New (interior patch) vertices are the tail appended by subdivision, minus mesh-boundary verts.
    free = _launch.empty(n, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_smoothing.mark_free_new_vertices,
        dim=n,
        inputs=[
            wp.int32(n_vertices_before),
            None if piece is None else piece.vertex_index,
            bd_mask,
        ],
        outputs=[free],
        device=device,
    )

    # Both solves run over one region of one connectivity, so it is derived once for the pair.
    region = _region_topology(vertices, faces, free, edges)
    # The vertex -> edge incidence is the connectivity's alone, so a second region reuses it.
    incidence = None
    if region is not None:
        incidence = (region.incidence_offsets, region.incident_edges)
        vertices = _solve_region_fixed_rim(vertices, faces, free, region, 0.0)
        if smooth_boundary:
            vertices = _solve_region_smooth(vertices, faces, free, region, edge_weights)

    if piece is not None:
        vertices, faces = _with_piece_vertices(whole[0], piece, vertices), whole[1]
    if natural_smooth:
        edges_bd = od.selection.region_boundary_edges(faces, patch_face_mask, n_vertices=n)
        # A view: the seam table is exact-size and contiguous, so its rows flatten in place.
        endpoints = odt.as_array2d(edges_bd, wp.int32).reshape(-1)
        incident = od.array.indices_to_mask(endpoints, n, device=device)
        incident = od.selection.expand_vertex_mask(faces, incident, 5)
        incident = od.selection.shrink_vertex_mask(faces, incident, 2)
        incident = od.selection.exclude_fully_selected_components(
            faces, incident, n, unique_edges=edges[0]
        )
        # A one-byte-per-vertex device reduction is cheap enough here to prefer over a host
        # readback.
        if od.reduce.any(incident):
            # ``bd_mask`` is still this mesh's: the solves above moved vertices, not connectivity.
            free2 = _launch.empty(n, dtype=wp.bool, device=device)
            _launch.map(kernel_array.mask_and_not, incident, bd_mask, out=free2)
            region = _region_topology(vertices, faces, free2, edges, incidence)
            if region is not None:
                vertices = _solve_region_fixed_rim(vertices, faces, free2, region, 0.0)
                vertices = _solve_region_smooth(vertices, faces, free2, region, edge_weights)

    return _with_provenance(vertices, faces, patch_face_mask, provenance)


# ``refine_and_smooth_region``'s cap on longest-first splitting passes: a hole's patch took at most
# 17 to spend 1 000 splits.
_LONGEST_FIRST_PASSES = 100


def _with_provenance(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    patch_face_mask: wp.array[wp.bool],
    provenance: od.interpolation.Provenance | None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """Return ``refine_and_smooth_region``'s result, with its provenance when one was asked for."""
    if provenance is None:
        return vertices, faces, patch_face_mask
    return vertices, faces, patch_face_mask, provenance


def _boundary_verts_mask(
    n_vertices: int,
    edges: tuple[odt.Array2dInt32, wp.array[wp.int32]],
    device: wp.DeviceLike,
    counts: wp.array[wp.int32] | None = None,
) -> wp.array[wp.bool]:
    """
    Length-``n_vertices`` mask of mesh-boundary vertices, from an ``edges_unique`` grouping.

    A boundary edge is a unique edge one face uses, so the mask is its endpoints: the use counts
    are the grouping's own (``counts``) or else a histogram of its ``inverse``, and no second edge
    grouping is built.
    """
    unique_edges, inverse = edges
    if counts is None:
        counts = _launch.zeros(int(unique_edges.shape[0]), dtype=wp.int32, device=device)
        _launch.launch(
            kernel_scatter.count_occurrences,
            dim=inverse.size,
            inputs=[inverse, counts],
            device=device,
        )
    mask = _launch.zeros(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_smoothing.mark_single_use_edge_vertices,
        dim=int(unique_edges.shape[0]),
        inputs=[counts, unique_edges],
        outputs=[mask],
        device=device,
    )
    return mask


# ---------------------------------------------------------------------------
# Region smoothing solves (Dirichlet umbrella, smooth and sharp boundary)
# ---------------------------------------------------------------------------


# Face count from which a region solve looks for the piece of the mesh it reads (``_region_piece``),
# per device. New/old for a thousandth and a hundredth of the vertices free, fixed rim and smooth:
# CUDA 0.21-0.33x and 0.39-0.71x on lucy (28 M faces), 0.95x and 1.01-1.18x on dragon (871 k),
# 1.14-1.32x on sphere_large (328 k), where the cut's launches and three readbacks are the call;
# CPU 0.08-0.16x on dragon and 0.14-0.20x on sphere_large, for a thousandth.
_REGION_PIECE_FROM_FACES_CUDA = 1 << 20
_REGION_PIECE_FROM_FACES_CPU = 1 << 15
# ``refine_and_smooth_region``'s on the CPU, whose refinement hands over the mesh's edge grouping:
# the piece needs one of its own, and the hole fills of an 82 k-face mesh took 1.07-1.13x, dragon's
# 0.64x.
_REFINED_REGION_PIECE_FROM_FACES_CPU = 1 << 18


def _takes_region_piece(faces: wp.array[wp.int32], refined: bool = False) -> bool:
    """
    Whether a region solve over ``faces`` looks for the piece it reads (``_region_piece``).

    ``refined`` is the solve after a refinement that can return the mesh's edge grouping.
    """
    if wp.get_device(faces.device).is_cpu:
        if refined:
            return faces.size // 3 >= _REFINED_REGION_PIECE_FROM_FACES_CPU
        return faces.size // 3 >= _REGION_PIECE_FROM_FACES_CPU
    return faces.size // 3 >= _REGION_PIECE_FROM_FACES_CUDA


def _region_piece(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], free_mask: wp.array[wp.bool]
) -> MeshPiece | None:
    """
    Cut out what a region solve reads of a mesh much larger than its region, or return ``None``.

    The solves hold a row for each free vertex and each vertex beside one, and a row reads every
    face at its vertex: the faces of two rings about the free ones. The piece keeps the mesh's
    order, so its system is the mesh's, entry for entry.
    """
    if not _takes_region_piece(faces):
        return None
    device = vertices.device
    rows = _launch.zeros(vertices.size, dtype=wp.bool, device=device)
    # Every free vertex with a face is marked with its neighbours; one without has no equation.
    _launch.launch(
        kernel_selection.dilate_vertex_mask,
        dim=faces.size // 3,
        inputs=[faces, free_mask, True],
        outputs=[rows],
        device=device,
    )
    return mesh_piece(vertices, faces, rows)


def _with_piece_vertices(
    vertices: wp.array[wp.vec3], piece: MeshPiece, moved: wp.array[wp.vec3]
) -> wp.array[wp.vec3]:
    """Copy ``vertices`` with the piece's own replaced by ``moved``."""
    out = _launch.clone(vertices)
    _launch.launch(
        kernel_smoothing.scatter_piece_vertices,
        dim=moved.size,
        inputs=[moved, piece.vertex_index],
        outputs=[out],
        device=vertices.device,
    )
    return out


class _RegionTopology(NamedTuple):
    """
    What both region solves derive from the connectivity and the free mask alone.

    Neither depends on the positions, so a caller running both solves over one region -- as
    [`refine_and_smooth_region`][ordito.smoothing.refine_and_smooth_region] does, one after the
    other -- builds it once: the free vertices' compact ranks (a scan and a readback), the unique
    edge table the weights are accumulated over, each vertex's incident unique edges, and the
    free-free sparsity both systems' square blocks share. The cotangent *weights* are recomputed per
    solve, since the first solve moves the vertices they are measured on.
    """

    free_map: wp.array[wp.int32]
    n_free: int
    unique_edges: odt.Array2dInt32
    inverse: wp.array[wp.int32]
    incidence_offsets: wp.array[wp.int32]
    """Length ``n + 1`` offsets of each vertex's run of ``incident_edges``."""
    incident_edges: wp.array[wp.int32]
    """Ascending edge ids per vertex, which is ascending neighbour order (``kernels/smoothing``)."""
    pattern_offsets: wp.array[wp.int32]
    """Length ``n_free + 1`` row offsets of the free-free pattern: diagonal plus free neighbours."""
    pattern_columns: wp.array[wp.int32]
    """The pattern's sorted columns, ``pattern_capacity`` long; the tail past the rows is unused."""
    pattern_capacity: int


def _region_topology(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    free_mask: wp.array[wp.bool],
    edges: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None,
    incidence: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> _RegionTopology | None:
    """
    Derive the region both solves share, or ``None`` when there is nothing to solve.

    ``edges`` is the connectivity's ``edges_unique`` grouping when the caller already has it, and
    ``incidence`` a previous region's ``(incidence_offsets, incident_edges)`` over the same one.
    """
    device = vertices.device
    n = vertices.size
    if faces.size == 0 or n == 0:
        return None
    free_map, n_free = od.array.mask_to_compact_ranks(free_mask)
    if n_free == 0:
        return None
    unique_edges, inverse = (
        edges if edges is not None else od.edges.edges_unique(faces, n_vertices=n, validate=False)
    )
    m = int(unique_edges.shape[0])
    capacity = n_free + 2 * m
    # The region's tables in two allocations, the zeroed offsets and the rest, all of them
    # dropped together: the incidence's offsets (unless a previous region's are given) with the
    # pattern's, and the edge ranks and incident edges (when built here) with the pattern columns.
    own_incidence = incidence is None
    zeroed = _launch.carve(
        wp.int32, ((n + 1,) if own_incidence else ()) + (n_free + 1,), device, zeroed=True
    )
    tables = _launch.carve(
        wp.int32, ((2 * m, 2 * m) if own_incidence else ()) + (capacity,), device, zeroed=False
    )
    pattern_offsets, pattern_columns = zeroed[-1], tables[-1]
    if incidence is None:
        # A counting sort with no global sort in it -- degrees, a scan, a ranked fill -- and one
        # per-row sort, which puts each row in neighbour order (see ``kernels/smoothing``). The
        # offsets are scanned in place and the total, ``2 m`` less any self-loops, is never read.
        incidence_offsets = zeroed[0]
        counts = odt.as_dense(incidence_offsets[1:])
        ranks = odt.as_array2d(tables[0].reshape((m, 2)), wp.int32)
        _launch.launch(
            kernel_smoothing.incident_edge_counts,
            dim=m,
            inputs=[unique_edges],
            outputs=[counts, ranks],
            device=device,
        )
        _launch.array_scan(counts, counts, inclusive=True)
        incident_edges = tables[1]
        _launch.launch(
            kernel_smoothing.scatter_incident_edges,
            dim=m,
            inputs=[unique_edges, incidence_offsets, ranks],
            outputs=[incident_edges],
            device=device,
        )
        # The per-row sort rides the pattern count below.
        sort_incident = 1
    else:
        incidence_offsets, incident_edges = incidence
        sort_incident = 0
    # The free-free pattern, sized without a readback: a free row holds its diagonal and at most
    # its degree of neighbours, so ``n_free + 2 m`` bounds the whole. Every reader walks rows
    # through the offsets, so the unused tail is never touched.
    pattern_counts = odt.as_dense(pattern_offsets[1:])
    pattern_inputs = [incidence_offsets, incident_edges, unique_edges, free_mask, free_map]
    _launch.launch(
        kernel_smoothing.free_pattern_counts,
        dim=n,
        inputs=[
            incidence_offsets,
            incident_edges,
            wp.int32(sort_incident),
            unique_edges,
            free_mask,
            free_map,
        ],
        outputs=[pattern_counts],
        device=device,
    )
    _launch.array_scan(pattern_counts, pattern_counts, inclusive=True)
    _launch.launch(
        kernel_smoothing.free_pattern_columns,
        dim=n,
        inputs=[*pattern_inputs, pattern_offsets],
        outputs=[pattern_columns],
        device=device,
    )
    return _RegionTopology(
        free_map,
        n_free,
        unique_edges,
        inverse,
        incidence_offsets,
        incident_edges,
        pattern_offsets,
        pattern_columns,
        capacity,
    )


def _solve_region_fixed_rim(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    free_mask: wp.array[wp.bool],
    region: _RegionTopology,
    stabilizer: float,
) -> wp.array[wp.vec3]:
    """Solve [`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim] on a region."""
    device = vertices.device
    n = vertices.size
    free_map, n_free = region.free_map, region.n_free
    weights, unit = _edge_weights(vertices, faces, "unit", region)
    # The system's values, then one contiguous (3, n_free) right-hand side and solution: their
    # rows are contiguous 1-D views, so the assembly kernel writes them directly and the three
    # columns solve in one batched CG. Every free row writes all three of its components. One
    # allocation, written whole before it is read.
    values, rhs_flat, sol_flat = _launch.carve(
        wp.float64, (region.pattern_capacity, 3 * n_free, 3 * n_free), device, zeroed=False
    )
    rhs = rhs_flat.reshape((3, n_free))
    # The initial guess, written by the assembly kernel: every free vertex's current position.
    # [`solve_spd_columns`][ordito.linalg.solve_spd_columns] starts from its ``solution``, and
    # seeding it is a **correctness** requirement before it is a warm start: a vertex no face refers
    # to contributes no row, so CG never writes its entry and it keeps whatever the seed held --
    # from zeros it would be silently moved to the origin. Seeded from the current positions it
    # stays put, the only defensible answer for an unknown the system does not constrain.
    sol = sol_flat.reshape((3, n_free))
    on_cpu = wp.get_device(device).is_cpu
    direct = on_cpu and n_free >= _FIXED_RIM_FACTOR_FROM_CPU
    ordering_points = _launch.empty(n_free if direct else 0, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_smoothing.dirichlet_system_values,
        dim=n,
        inputs=[
            region.incidence_offsets,
            region.incident_edges,
            region.unique_edges,
            weights,
            wp.int32(unit),
            free_mask,
            free_map,
            region.pattern_offsets,
            vertices,
            wp.float64(stabilizer),
        ],
        outputs=[values, rhs[0], rhs[1], rhs[2], sol[0], sol[1], sol[2], ordering_points],
        device=device,
    )
    if stabilizer == 0.0:
        # A free component no fixed vertex touches is placed by no equation: its rows are its own
        # vertices' umbrella rows, singular on it, and the solve would pull it onto one point (its
        # seed's mean). Its rows are pinned at the seed instead, as ``smooth_region`` pins them, so
        # it keeps its input position and the system is definite. A stabilizer places it.
        anchored = _launch.zeros(n_free, dtype=wp.int32, device=device)
        labels = _anchored_components(free_mask, region, values, anchored)
        _launch.launch(
            kernel_smoothing.pin_unanchored_dirichlet_rows,
            dim=n,
            inputs=[
                free_mask,
                free_map,
                region.pattern_offsets,
                region.pattern_columns,
                labels,
                anchored,
                sol[0],
                sol[1],
                sol[2],
            ],
            outputs=[values, rhs[0], rhs[1], rhs[2]],
            device=device,
        )
    system = _csr_matrix(n_free, region.pattern_offsets, region.pattern_columns, values)
    if direct:
        factorization = twl.OperatorFactorization(system, ordering_points)
        # Refused past the memory budget, or where a free vertex no face refers to leaves an empty
        # row: the iteration's, which keeps such a vertex at its seed.
        if factorization.factor():
            factorization.solve(rhs, sol, tol=twl.CG_TOLERANCE)
            return _with_free_solution(vertices, free_mask, free_map, sol)
    multigrid_from = _FIXED_RIM_MULTIGRID_FROM_CPU if on_cpu else _FIXED_RIM_MULTIGRID_FROM_CUDA
    if n_free >= multigrid_from:
        rim_preconditioner = "multigrid"
    elif n_free >= _FIXED_RIM_CHEBYSHEV_FROM:
        rim_preconditioner = "chebyshev"
    else:
        rim_preconditioner = "diag"
    twl.solve_spd_columns(
        system,
        odt.as_array2d(rhs, wp.float64),
        odt.as_array2d(sol, wp.float64),
        tol=twl.CG_TOLERANCE,
        maxiter=10 * n_free,
        preconditioner=rim_preconditioner,
    )
    return _with_free_solution(vertices, free_mask, free_map, sol)


def _solve_region_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    free_mask: wp.array[wp.bool],
    region: _RegionTopology,
    edge_weights: str,
    direct: bool = True,
) -> wp.array[wp.vec3]:
    """
    Solve [`smooth_region`][ordito.smoothing.smooth_region] on a derived region.

    By a sparse factorization where the region's size suggests one and ``direct`` allows it, and by
    iteration otherwise, or where the factorization is refused.
    """
    device = vertices.device
    n = vertices.size
    free_map, n_free = region.free_map, region.n_free
    weights, unit = _edge_weights(vertices, faces, edge_weights, region)
    walk = [
        region.incidence_offsets,
        region.incident_edges,
        region.unique_edges,
        weights,
        wp.int32(unit),
    ]
    # The least-squares rows of M, one per vertex of R = the free vertices plus their first fixed
    # ring, kept as the two numbers every entry is recomputed from: the row's weight sum (``0``
    # for a vertex with no row) and its right-hand side. M, its transpose and the product ``M^T M``
    # are never built as matrices of their own -- ``normal_equations_*`` assemble the product's CSR
    # directly from the rows, and ``M^T b`` with it.
    capacity = region.pattern_capacity
    factor_from = (
        _SMOOTH_REGION_FACTOR_FROM_CPU
        if wp.get_device(device).is_cpu
        else _SMOOTH_REGION_FACTOR_FROM_CUDA
    )
    direct = direct and factor_from <= n_free <= _SMOOTH_REGION_FACTOR_TO
    # The preconditioner's form (``_SMOOTH_REGION_MULTIGRID_FROM``): the polynomial takes the
    # factor, its transpose and their ``float32`` copies; the V-cycle takes ``L_ff`` (into
    # ``factor``) and ``D`` (into ``ratios``) alone. A factored solve has no preconditioner, and
    # takes ``L_ff`` for the pattern its components are read off.
    laplacian_form = direct or n_free >= _SMOOTH_REGION_MULTIGRID_FROM
    banded = not direct and (laplacian_form or n_free >= _SMOOTH_REGION_RIM_POLYNOMIAL_FROM)
    polynomial_capacity = 0 if laplacian_form else capacity
    ordering_points = _launch.empty(n_free if direct else 0, dtype=wp.vec3, device=device)
    # The assembly's buffers, dropped together, in one allocation per dtype and initial value.
    # ``float64``: the ``(3, n_free)`` ``M^T b`` (one contiguous block, so the three columns
    # batch; every free row writes all three components), the factor and its transpose, ``D`` and
    # the ``(3, n_free)`` initial guess, seeded as ``_solve_region_fixed_rim``'s is and for the
    # same reason; all written before they are read. The rows' weight sums and right-hand sides
    # (every mesh vertex's) are apart: the product's terms are their last reader, and they are
    # released before the solve. ``int32``, zeroed: the free degrees (written whole) and the
    # three per-row tables the scans and the anchoring count into.
    row_sums, row_rhs_flat = _launch.carve(wp.float64, (n, 3 * n), device)
    wide_sizes = (3 * n_free, capacity, polynomial_capacity, n_free, 3 * n_free)
    if laplacian_form:
        wide = _launch.carve(wp.float64, wide_sizes, device, zeroed=False)
        narrow = _launch.carve(wp.float32, (0, 0), device, zeroed=False)
    else:
        # The polynomial form's ``float32`` factor copies ride the same allocation.
        *wide, narrow_0, narrow_1 = _launch.carve_typed(
            [(wp.float64, size) for size in wide_sizes]
            + [(wp.float32, polynomial_capacity), (wp.float32, polynomial_capacity)],
            device,
        )
        narrow = [narrow_0, narrow_1]
    atb_flat, factor, factor_t, ratios, sol_flat = wide
    factor_narrow, factor_t_narrow = narrow
    row_rhs = row_rhs_flat.reshape((n, 3)).view(wp.vec3d)
    atb = atb_flat.reshape((3, n_free))
    sol = sol_flat.reshape((3, n_free))
    free_degrees, term_offsets, system_offsets, anchored, rim_distance = _launch.carve(
        wp.int32, (n, n_free + 2, n_free + 1, n_free, n_free if banded else 0), device, zeroed=True
    )
    _launch.launch(
        kernel_smoothing.least_squares_rows,
        dim=n,
        inputs=[*walk, free_mask, vertices],
        outputs=[row_sums, row_rhs, free_degrees],
        device=device,
    )
    # The counts past the leading zero; the trailing slot flags a scan that wrapped
    # (``_common.scan_count_checked``).
    term_counts = _launch.view(term_offsets, 1, n_free + 1)
    rim = _SMOOTH_REGION_RIM_UNIT if unit else _SMOOTH_REGION_RIM_COTAN
    # Each free vertex's ring counted from the rim, for the preconditioner's lift; none (an empty
    # distance table) below the polynomial form's gate.
    for level in range(1, kernel_smoothing.RIM_RINGS + 1 if banded else 1):
        _launch.launch(
            kernel_smoothing.rim_distance_level,
            dim=n,
            inputs=[
                region.incidence_offsets,
                region.incident_edges,
                region.unique_edges,
                free_mask,
                free_map,
                row_sums,
                wp.int32(level),
            ],
            outputs=[rim_distance],
            device=device,
        )
    _launch.launch(
        kernel_smoothing.normal_equations_setup,
        dim=n,
        inputs=[
            *walk,
            free_mask,
            free_map,
            row_sums,
            row_rhs,
            free_degrees,
            region.pattern_offsets,
            vertices,
            wp.int32(1 if laplacian_form else 0),
            wp.float64(_SMOOTH_REGION_MULTIGRID_SHIFT / max(n_free, 1)),
            wp.float64(rim[0]),
            wp.float64(rim[1]),
            rim_distance,
        ],
        outputs=[
            term_counts,
            atb[0],
            atb[1],
            atb[2],
            factor,
            factor_t,
            factor_narrow,
            factor_t_narrow,
            ratios,
            sol[0],
            sol[1],
            sol[2],
            ordering_points,
        ],
        device=device,
    )
    # The one readback of the assembly: how many terms the product gathers, which sizes the term
    # buffer and bounds the product's entry count, so its CSR is allocated without a second one.
    # A row's terms are its neighbours' row lengths summed, so a vertex next to a hub that shares
    # an edge with most of a large region (a fan's apex) passes ``2**31`` and wraps the scan.
    n_terms = max(scan_count_checked(term_offsets, "the region's normal equations"), 1)
    # The gathered terms and the product's CSR, each in one allocation: the terms are dead once
    # the product is written, and are released before the solve, where the call peaks.
    row_columns, row_values = _launch.carve_typed(
        ((wp.int32, n_terms), (wp.float64, n_terms)), device
    )
    columns, values = _launch.carve_typed(((wp.int32, n_terms), (wp.float64, n_terms)), device)
    system_counts = odt.as_dense(system_offsets[1:])
    _launch.launch(
        kernel_smoothing.normal_equations_rows,
        dim=n,
        inputs=[*walk, free_mask, free_map, row_sums, term_offsets],
        outputs=[row_columns, row_values, system_counts],
        device=device,
    )
    del row_sums, row_rhs, row_rhs_flat
    _launch.array_scan(system_counts, system_counts, inclusive=True)
    # A free component no fixed vertex touches is placed by no equation, only shaped: its rows are
    # all umbrella rows of its own vertices, so any translation of it solves them as well. Its rows
    # are pinned at the seed as the product is written (``normal_equations_values``), so it keeps
    # its input position, as a vertex with no row does, and its singular block never reaches the
    # solve.
    labels = _anchored_components(free_mask, region, factor, anchored)
    _launch.launch(
        kernel_smoothing.normal_equations_values,
        dim=n,
        inputs=[
            free_mask,
            free_map,
            term_offsets,
            row_columns,
            row_values,
            system_offsets,
            labels,
            anchored,
            atb[0],
            atb[1],
            atb[2],
            sol[0],
            sol[1],
            sol[2],
        ],
        outputs=[columns, values],
        device=device,
    )
    del row_columns, row_values
    system = _csr_matrix(n_free, system_offsets, columns, values)
    if direct:
        try:
            sparse_cholesky(system, ordering_points).solve(atb, sol, tol=twl.CG_TOLERANCE)
        except ValueError:
            # Past the memory budget, or not definite in ``float64``: the iteration's.
            return _solve_region_smooth(vertices, faces, free_mask, region, edge_weights, False)
        return _with_free_solution(vertices, free_mask, free_map, sol)
    # The normal equations here are the worst-conditioned system this package solves: squared,
    # fourth order, so neither Jacobi nor a hierarchy built on ``M^T M`` itself gets near the
    # iteration count of the Laplacian underneath it. The free rows of ``M`` are ``D^-1 L_ff``, and
    # preconditioning with the inverse of their square is what brings it back down. That factor,
    # its transpose and their ``float32`` copies were written by ``normal_equations_setup``.
    pattern = (region.pattern_offsets, region.pattern_columns)
    if laplacian_form:
        # A large region: the polynomial's iteration count grows in proportion to the unknown
        # count (it resolves ``D^-1 L``'s spectrum only down to about ``bound / degree^2``, while
        # the smallest eigenvalue falls as ``1 / n_free``; clamped cotangent weights also inflate
        # the bound, one near-cancelling row setting it), and a V-cycle on ``L_ff`` far less.
        preconditioner = twl.squared_laplacian_preconditioner(
            _csr_matrix(n_free, *pattern, factor),
            ratios,
            method="multigrid",
            degree=_smooth_region_chebyshev_degree(n_free, unit),
        )
    else:
        preconditioner = twl.SquaredLaplacianPreconditioner.from_factors(
            _csr_matrix(n_free, *pattern, factor),
            _csr_matrix(n_free, *pattern, factor_t),
            ratios,
            (factor_narrow, factor_t_narrow),
        )
    # A hole fill's refined patch (about 1 000 free vertices) solves here in one block a column
    # (``linalg._cg_one_block``), 22-52 rounds of ~100 us: the system's mat-vec and the
    # polynomial's 24 steps, a barrier each, in one SM. Declined (2026-11-09, ``fill_smooth`` /
    # ``refill_region`` on rim_short, sphere_small, bunny, holes_many): the multi-block solve
    # 1.05-1.24x; polynomial degree 8 / 6 / 4 against 12, 0.98-1.04x / 0.96-1.03x / 0.96-1.13x;
    # 1 024 lanes against 512, 0.97-1.05x.
    twl.solve_spd_columns(
        system,
        odt.as_array2d(atb, wp.float64),
        odt.as_array2d(sol, wp.float64),
        tol=twl.CG_TOLERANCE,
        maxiter=10 * n_free,
        preconditioner=preconditioner,
    )
    return _with_free_solution(vertices, free_mask, free_map, sol)


def _with_free_solution(
    vertices: wp.array[wp.vec3],
    free_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    solution: odt.ArrayNdFloat64,
) -> wp.array[wp.vec3]:
    """Copy ``vertices`` with the free ones at their column of the ``(3, n_free)`` ``solution``."""
    out = _launch.empty(vertices.size, dtype=wp.vec3, device=vertices.device)
    _launch.launch(
        kernel_smoothing.scatter_free_solution,
        dim=vertices.size,
        inputs=[free_mask, free_map, vertices, solution[0], solution[1], solution[2]],
        outputs=[out],
        device=vertices.device,
    )
    return out


def _anchored_components(
    free_mask: wp.array[wp.bool],
    region: _RegionTopology,
    values: wp.array[wp.float64],
    out_anchored: wp.array[wp.int32],
) -> wp.array[wp.int32]:
    """
    Label the region's free components and flag those a fixed vertex touches.

    The components are those of the free-free pattern (``values`` stored over it; only the
    structure is read), and ``out_anchored``, ``(n_free,)`` and zeroed, gets a ``1`` at the label of
    every component with a fixed neighbour (``kernel_smoothing.mark_anchored_components``). Both
    region solves pin the rest at their seed. Returns the ``(n_free,)`` labels.
    """
    labels = od.graph.connected_component_labels(
        _csr_matrix(region.n_free, region.pattern_offsets, region.pattern_columns, values)
    )
    _launch.launch(
        kernel_smoothing.mark_anchored_components,
        dim=free_mask.size,
        inputs=[
            free_mask,
            region.free_map,
            region.incidence_offsets,
            region.pattern_offsets,
            labels,
        ],
        outputs=[out_anchored],
        device=free_mask.device,
    )
    return labels


def _smooth_region_chebyshev_degree(n_free: int, unit: int) -> int:
    """Return the V-cycle form's Chebyshev degree for a region of ``n_free`` free vertices."""
    start = _SMOOTH_REGION_CHEBYSHEV_FROM_UNIT if unit else _SMOOTH_REGION_CHEBYSHEV_FROM_COTAN
    low = 2 if unit else 3
    return low + 1 if n_free >= start else low


def _csr_matrix(
    n: int, offsets: wp.array[wp.int32], columns: wp.array[wp.int32], values: wp.array[wp.float64]
) -> odt.BsrMatrix[wp.float64]:
    """
    Wrap a square ``float64`` CSR assembled here as a ``BsrMatrix``.

    ``columns`` and ``values`` may run past the last row; the stored-entry count is their length,
    a capacity, and every reader walks rows through ``offsets``.
    """
    # The typed class directly, not ``wps.bsr_zeros``, whose three placeholder arrays and offsets
    # memset would all be replaced; ``notify_nnz_changed`` is Warp's entry point for storage
    # assigned from outside ``warp.sparse``.
    matrix = odt.bsr_matrix_t(wp.float64)()
    matrix.nrow = n
    matrix.ncol = n
    matrix.offsets = offsets
    matrix.columns = columns
    matrix.values = values
    matrix.row_counts = None
    matrix.notify_nnz_changed(nnz=values.size)
    return matrix


def _edge_weights(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_weights: str,
    region: _RegionTopology,
) -> tuple[wp.array[wp.float32] | None, int]:
    """
    Per-unique-edge weights for a region solve, and whether they are all one.

    Unit weights need no array: the row walks read ``1`` instead
    (``kernels/smoothing.edge_weight``). The cotangent weights are summed per edge and clamped as
    they are read. Under [`is_deterministic`][ordito.config.is_deterministic] they are summed
    exactly in ``float64`` and narrowed once (``edge_cotan_add``'s ``float64`` overload), so a
    non-manifold edge's weight is the same on every run; otherwise ``float32`` atomics sum them in
    arrival order.
    """
    if edge_weights == "unit":
        return None, 1
    if edge_weights != "cotan":
        raise ValueError(f"edge_weights must be 'unit' or 'cotan', got {edge_weights!r}")
    device = vertices.device
    n_edges = int(region.unique_edges.shape[0])
    if is_deterministic():
        exact = _launch.zeros(n_edges, dtype=wp.float64, device=device)
        _launch.launch(
            kernel_smoothing.EDGE_COTAN_ADD[wp.float64],
            dim=faces.size // 3,
            inputs=[vertices, faces, region.inverse, exact],
            device=device,
        )
        weights = _launch.empty(n_edges, dtype=wp.float32, device=device)
        od.array.copyto(weights, exact)
        return weights, 0
    weights = _launch.zeros(n_edges, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_smoothing.EDGE_COTAN_ADD[wp.float32],
        dim=faces.size // 3,
        inputs=[vertices, faces, region.inverse, weights],
        device=device,
    )
    return weights, 0


@overload
def smooth_region_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    iterations: int = 4,
    *,
    method: Literal["fixed_topology"] = "fixed_topology",
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> wp.array[wp.vec3]: ...
@overload
def smooth_region_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    iterations: int = 4,
    *,
    method: Literal["meshlib"],
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
def smooth_region_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    iterations: int = 4,
    *,
    method: Literal["fixed_topology", "meshlib"] = "fixed_topology",
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
) -> wp.array[wp.vec3] | tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Straighten the *rim curve* of a face region, by sliding the vertices that lie on it.

    The third member of the region family, and the one whose subject is the boundary itself.
    [`smooth_region`][ordito.smoothing.smooth_region] smooths the surface *across* the rim and
    [`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim] holds the rim still while
    smoothing inside it; both leave the rim's own path through the mesh exactly where the face
    selection put it. That path is usually ragged -- a selection by angle, by height or by a paint
    stroke follows triangle edges and zigzags -- and this is what makes it a smooth curve, without
    moving the surface off itself in any visible way.

    The rim is smoothed as a **level set** rather than as a polyline. A field is pinned to ``-1`` on
    the region's vertices and ``+1`` outside, its harmonic interpolation is solved over the band of
    vertices that touch both sides, and each of those vertices is moved onto the zero level set of
    the result. Harmonic interpolation is smooth, so its zero set is a smooth curve; the vertices
    slide along the surface to sit on it. Repeating recomputes the field from the moved positions,
    and the move is damped so the sequence settles rather than oscillates.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    region
        ``(n_faces,)`` mask selecting the region whose rim is smoothed. The rim is derived from it;
        only vertices that touch both a selected and an unselected face may move.
    iterations
        Number of solve-and-project passes. ``0`` returns a copy.
    method
        ``"fixed_topology"`` (default) slides the band's vertices and leaves the face buffer as it
        is, so anything indexed by it stays valid; that promise is why it is the default.
        ``"meshlib"`` reproduces that library's rim
        smoothing exactly: before the passes, each band edge joining two band vertices with the
        same side on both its faces is flipped where its quadrangle unfolds convex, which lets
        the rim cross triangles it would otherwise zigzag around; the passes then solve the
        least-squares cotangent fit of the field on the host. It returns the faces too.
    vertex_faces
        ``(3 * n_faces,)`` and ``(n_vertices + 1,)`` optional precomputed
        [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency] as
        ``(vertex_faces, offsets)``. Depends on the connectivity alone -- which this filter never
        changes -- so one CSR serves every call over the same mesh, and
        [`Trimesh.vertex_face_adjacency`][ordito.mesh.Trimesh.vertex_face_adjacency] has it cached.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` positions on ``vertices.device`` with the rim band slid along the
        surface. Under the default method connectivity and the face mask are untouched, so
        ``region`` stays valid against the result.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` faces after the band's flips; only under ``method="meshlib"``. A flip
        keeps the two faces' places, so ``region`` still selects the same face slots.

    Raises
    ------
    ValueError
        If ``iterations`` is negative, if ``method`` is unknown, or if ``region`` is not a
        length-``n_faces`` ``wp.bool`` array; under ``method="meshlib"``, also if a face cannot be
        linked into an oriented manifold half-edge structure.
    RuntimeError
        If ``vertices``, ``faces``, ``region`` and ``vertex_faces`` are not all on one device.

    See Also
    --------
    [`smooth_region`][ordito.smoothing.smooth_region]
        Smooths the surface across the rim, leaving the rim's path alone.
    [`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim]
        Smooths inside the rim, holding it fixed.
    [`region_boundary_edges`][ordito.selection.region_boundary_edges]
        The rim as an edge list, which is what this leaves in a better place.

    Notes
    -----
    !!! note "It slides vertices; it does not re-cut the rim"
        The rim can only become as smooth as the *existing* triangulation lets it: a vertex slides
        to the level set but the rim still passes through the same vertices, so a curve that wants
        to cross a triangle diagonally cannot. Retriangulating the band first
        ([`flip_by_objective`][ordito.remesh.flip_by_objective], or
        [`split_faces_along_field`][ordito.intersection.split_faces_along_field] to cut along the
        level set outright) is the way to get past that, and is deliberately not folded in here --
        it changes the face buffer, which this promises not to.

    Examples
    --------
    The rim of a face selection on a flat grid follows a staircase of triangle edges; smoothing
    slides its vertices within the plane:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(9, 9))
    centroids = vertices.numpy()[faces.numpy().reshape(-1, 3)].mean(axis=1)
    region = wp.array(centroids[:, 0] + 0.5 * centroids[:, 1] < 0.0, dtype=wp.bool)
    smoothed = od.smoothing.smooth_region_boundary(vertices, faces, region)
    print(bool((smoothed.numpy() != vertices.numpy()).any()))  # True
    print(np.abs(smoothed.numpy()[:, 2]).max() < 1e-6)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, region=region, vertex_faces=vertex_faces)
    if iterations < 0:
        raise ValueError(f"iterations must be non-negative, got {iterations}")
    if method not in ("fixed_topology", "meshlib"):
        raise ValueError(f"method must be 'fixed_topology' or 'meshlib', got {method!r}")
    device = faces.device
    n_faces = faces.size // 3
    if len(region.shape) != 1 or region.size != n_faces or region.dtype is not wp.bool:
        raise ValueError(
            f"region must be a length-{n_faces} wp.bool array, got shape {tuple(region.shape)} "
            f"of {region.dtype}"
        )
    if method == "meshlib":
        return _serial_mesh.rim_smooth(vertices, faces, region, iterations)
    n_vertices = vertices.size
    if n_vertices == 0 or n_faces == 0 or iterations == 0:
        return _launch.clone(vertices)

    # The vertex masks in one zeroed allocation: the region's vertices, its rim band before the
    # band's isolated components are dropped, and the pinned vertices.
    inside, band, fixed_mask = _launch.carve(wp.bool, (n_vertices,) * 3, device, zeroed=True)
    _launch.launch(
        kernel_selection.mark_incident_vertices,
        dim=faces.size // 3,
        inputs=[faces, region, inside],
        device=faces.device,
    )
    # The band touching both a selected and an unselected face: the vertices free to move. A
    # connected component lying entirely in the band is dropped from it: with no vertex pinned, the
    # harmonic system over that component has nothing to interpolate and is singular.
    _launch.launch(
        kernel_smoothing.mark_band_vertices,
        dim=region.size,
        inputs=[faces, region, inside, band],
        device=faces.device,
    )
    free = od.selection.exclude_fully_selected_components(faces, band, inside.size)
    field = _launch.empty((1, n_vertices), dtype=wp.float64, device=device)
    _launch.map(kernel_smoothing.band_pins, free, inside, out=[fixed_mask, field[0]])

    vf_indices, offsets = (
        vertex_faces
        if vertex_faces is not None
        else od.adjacency.vertex_face_adjacency(faces, n_vertices=n_vertices)
    )
    free_map, n_free = twl.free_partition(fixed_mask)
    if n_free == 0:
        return _launch.clone(vertices)
    field_2d = odt.as_array2d(field, wp.float64)
    # The band's Dirichlet system is built band-sized, from the vertex-face rings: its sparsity
    # once (the connectivity, and so the free set, is the same every pass), and its values and
    # right-hand side every pass from the current cotangents (``band_dirichlet_values``). Keeping
    # one operator object also keeps one conjugate-gradient state across the passes, whose recorded
    # loop every pass after the first replays; its Jacobi diagonal is the first pass's, which moves
    # the rate by a little and the answer not at all. Each pass warm-starts from the previous pass's
    # field.
    ring = [fixed_mask, free_map, offsets, vf_indices, faces]
    pattern_offsets, columns = _band_pattern(
        faces, (vf_indices, offsets), fixed_mask, free_map, n_free
    )
    nnz = columns.size
    system = _csr_matrix(
        n_free, pattern_offsets, columns, _launch.empty(nnz, dtype=wp.float64, device=device)
    )
    rhs = odt.as_array2d(_launch.empty((1, n_free), dtype=wp.float64, device=device), wp.float64)
    solution = odt.as_array2d(
        _launch.zeros((1, n_free), dtype=wp.float64, device=device), wp.float64
    )

    def boundary_pass(src: wp.array[wp.vec3], dst: wp.array[wp.vec3]) -> None:
        _launch.launch(
            kernel_smoothing.band_dirichlet_values,
            dim=n_vertices,
            inputs=[*ring, src, field_2d, pattern_offsets, columns],
            outputs=[system.values, rhs],
            device=device,
        )
        twl.solve_spd_columns(system, rhs, solution, tol=twl.CG_TOLERANCE)
        # The projection reads the field as the pinned values plus the solve's answer, in place.
        _launch.launch(
            kernel_smoothing.project_to_zero_isoline,
            dim=n_vertices,
            inputs=[
                src,
                faces,
                offsets,
                vf_indices,
                field[0],
                free,
                free_map,
                solution[0],
                _ISOLINE_DAMPING,
            ],
            outputs=[dst],
            device=device,
        )

    return _float32_passes(vertices, iterations, boundary_pass)


def _band_pattern(
    faces: wp.array[wp.int32],
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]],
    fixed_mask: wp.array[wp.bool],
    free_map: wp.array[wp.int32],
    n_free: int,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    CSR offsets and sorted columns of the rim band's Dirichlet system.

    The free-free block of the mesh's cotangent Laplacian over the unpinned vertices, derived from
    their vertex-face rings alone.
    """
    device = faces.device
    n_vertices = fixed_mask.size
    vf_indices, offsets = vertex_faces
    ring = [fixed_mask, free_map, offsets, vf_indices, faces]
    pattern_offsets, pattern_counts = offsets_buffer(n_free, device)
    _launch.launch(
        kernel_smoothing.band_pattern,
        dim=n_vertices,
        inputs=[*ring, wp.int32(0), None],
        outputs=[pattern_counts, None],
        device=device,
    )
    # The one readback of the assembly: the entry count, which sizes the columns.
    nnz = scan_count(pattern_counts)
    columns = _launch.empty(nnz, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_smoothing.band_pattern,
        dim=n_vertices,
        inputs=[*ring, wp.int32(1), pattern_offsets],
        outputs=[None, columns],
        device=device,
    )
    return pattern_offsets, columns


def filter_scalar_laplacian(
    values: wp.array[wp.float32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    lamb: float = 0.5,
    iterations: int = 10,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    *,
    mask: wp.array[wp.bool] | None = None,
    weights: wp.array[wp.float32] | None = None,
) -> wp.array[wp.float32]:
    """
    Diffuse a per-vertex scalar field through the 1-ring averaging operator.

    The scalar counterpart of [`filter_laplacian`][ordito.smoothing.filter_laplacian], running the
    identical explicit step ``q' = q + lamb (L q - q)`` on a field rather than on positions. Reach
    for it whenever a computed per-vertex quantity is noisier than the thing it will drive —
    curvature before it selects features, a heat or occlusion field before it becomes a weight, a
    per-vertex sizing function before it drives remeshing.

    On a **closed** mesh, ``lamb=1.0, iterations=1`` is exactly MeshLab's
    ``apply_scalar_smoothing_per_vertex``: one unweighted 1-ring average with the vertex's own value
    excluded. The defaults instead match the rest of this module (a partial step, repeated), which
    is the gentler behaviour a caller usually wants.

    !!! note "It differs from MeshLab on a boundary"
        VCG's ``VertexQualityLaplacian`` smooths a boundary vertex along the **boundary curve
        only** — it averages just that vertex's two boundary neighbours and ignores the rest of its
        ring, so the boundary values evolve as an independent 1D field. That is a different
        operator, not this one with other constants, and it is why the pymeshlab oracle in
        ``tests/test_smoothing.py`` runs on closed fixtures. Here a boundary vertex averages its
        whole ring like any other; to hold the boundary fixed instead, restore its values after the
        call.

    Parameters
    ----------
    values
        ``(n_vertices,)`` field to smooth. Not modified.
    vertices
        ``(n_vertices,)`` mesh vertex positions — needed only to build the operator, and ignored
        when ``laplacian_operator`` is supplied.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    lamb
        Step size. ``0`` leaves the field unchanged, ``1`` replaces each value by its 1-ring
        average outright. Values above ``1`` overshoot and are unstable.
    iterations
        Number of passes. ``0`` returns a copy of the input.
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed row-stochastic operator (see
        [`laplacian`][ordito.laplacian.laplacian]). Pass it to hoist the build out of a loop, or
        to smooth with inverse-edge-length weights instead.

        When ``None`` it is built as ``laplacian(vertices, faces, symmetric=True)`` — the
        **symmetric** 1-ring, unlike [`filter_laplacian`][ordito.smoothing.filter_laplacian],
        which defaults to trimesh's directed ``mesh.edges`` adjacency. The two agree on a closed
        mesh and differ on a boundary vertex, where the directed adjacency is missing some of its
        neighbours; for a scalar field the symmetric ring is both the defensible choice and the one
        MeshLab makes.
    mask
        ``(n_vertices,)`` the values to smooth: only those it marks change, and a changing value
        next to an unmarked one diffuses against it. ``None`` (default) smooths every value.
    weights
        ``(n_vertices,)`` each value's share of its step, clamped to ``[0, 1]``: 0 keeps it, 1 moves
        it as unweighted smoothing would. The graded form of ``mask``; pass at most one of the two.

    Returns
    -------
    wp.array[wp.float32]
        ``(n_vertices,)`` smoothed field on ``values.device``.

    Raises
    ------
    ValueError
        If ``values``, ``mask`` or ``weights`` is not length ``n_vertices``, or ``mask`` and
        ``weights`` are both given.
    TypeError
        If ``mask`` is not a ``wp.bool`` array or ``weights`` not a ``wp.float32`` one.
    RuntimeError
        If ``values``, ``vertices``, ``faces``, ``mask`` and ``weights`` are not all on one
        device.

    See Also
    --------
    [`shortest_path_envelope`][ordito.graph.shortest_path_envelope]
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`ordito.laplacian.laplacian`][ordito.laplacian.laplacian]

    Examples
    --------
    One full step (``lamb=1``) of a field that is 1 at one icosahedron vertex and 0 elsewhere
    spreads it evenly over that vertex's five neighbours:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosahedron()
    values = wp.array([1.0] + [0.0] * 11, dtype=wp.float32)
    smoothed = od.smoothing.filter_scalar_laplacian(values, vertices, faces, lamb=1.0, iterations=1)
    print(int((smoothed.numpy() > 0.0).sum()))  # 5
    print(smoothed.numpy()[0], smoothed.numpy().max().round(4))  # 0.0 0.2
    print(f"{smoothed.numpy().sum():.4f}")  # 1.0000
    ```
    """
    require_same_device(values=values, vertices=vertices, faces=faces, mask=mask, weights=weights)
    device = values.device
    n = vertices.size
    if values.size != n:
        raise ValueError(
            f"values must have one entry per vertex, got {values.size} for {n} vertices"
        )
    region = _check_region(mask, weights, n)

    if n == 0 or iterations <= 0:
        return _launch.clone(values)

    operator = _symmetric_rows(vertices, faces, laplacian_operator, region=region)
    coeff = wp.float32(lamb)
    # The first pass reads ``values`` itself, so the input is never copied: the passes ping-pong two
    # buffers of this call, the second only when there is a second pass.
    buffers = [_launch.empty(n, dtype=wp.float32, device=device) for _ in range(min(2, iterations))]
    if wp.get_device(device).is_cpu:
        # The CPU device runs a launch's threads one after another: every pass in one launch
        # (``diffuse_scalar_passes_serial``), the same rotation and rows to the bit.
        _launch.launch(
            kernel_smoothing.diffuse_scalar_passes_serial,
            dim=1,
            inputs=[operator.offsets, operator.columns, operator.values, values, coeff, iterations],
            outputs=[buffers[0], buffers[-1]],
            device=device,
        )
        return buffers[(iterations - 1) % 2]
    field = values
    for index in range(iterations):
        out = buffers[index % 2]
        _launch.launch(
            kernel_smoothing.diffuse_scalar_pass,
            dim=n,
            inputs=[operator.offsets, operator.columns, operator.values, field, coeff],
            outputs=[out],
            device=device,
        )
        field = out
    return field


def filter_normals(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    iterations: int | None = None,
    threshold: float = 60.0,
    face_adjacency: odt.Array2dInt32 | None = None,
    face_normals: wp.array[wp.vec3] | None = None,
    face_areas: wp.array[wp.float32] | None = None,
    method: Literal["edge_neighbors", "meshlib"] = "edge_neighbors",
    gamma: float = 5.0,
    beta: float = 0.01,
) -> wp.array[wp.vec3]:
    """
    Smooth the *face normals* without moving a vertex, preserving creases.

    Each pass replaces a face's normal with the area-weighted average of its own and those of its
    edge-neighbours **whose normal is within ``threshold`` of it**. That gate is what makes this
    feature-preserving rather than isotropic: across a crease the two normals disagree by more than
    the threshold and never average, so a sharp edge survives any number of passes while noise on a
    flat region diffuses away in a few. MeshLab's ``apply_normal_smoothing_per_face``.

    The result is a normal field that is no longer the geometric normal of any triangle — it is the
    *target* for [`filter_two_step`][ordito.smoothing.filter_two_step]'s second half, and useful on
    its own for shading.

    ``method="meshlib"`` is a second denoiser with no angle gate: the Mumford-Shah normal
    filter of Zhang et al. (2015), which finds the creases itself as an edge indicator.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Not modified.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    iterations
        Number of diffusion passes over the normal field, ``20`` when ``None``: MeshLab's
        ``stepnormalnum``, whose default this is. Under ``method="meshlib"`` the number of
        solves, ``10`` when ``None``.
    threshold
        Angle in **degrees** beyond which two neighbouring faces refuse to average. ``0`` averages
        nothing and ``180`` averages everything (isotropic). MeshLab's ``normalthr``, default
        ``60``. Must be in ``[0, 180]``. Unread under ``method="meshlib"``.
    face_adjacency
        ``(m, 2)`` adjacency from [`face_adjacency`][ordito.adjacency.face_adjacency], or
        ``None`` to derive the same neighbours from ``faces``. A supplied table may list any
        pairs; each is averaged across, subject to the threshold. Unread under
        ``method="meshlib"``, whose neighbours are the faces across each edge of ``faces``.
    face_normals
        ``(n_faces,)`` optional unit face normals and matching areas from
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]; recomputed together
        when either is ``None``. [`Trimesh.face_normals`][ordito.mesh.Trimesh.face_normals] and
        [`Trimesh.face_areas`][ordito.mesh.Trimesh.face_areas] cache the pair.
    face_areas
        ``(n_faces,)`` face areas; see ``face_normals``. Unread under ``method="meshlib"``.
    method
        The denoiser.

        - ``"edge_neighbors"`` (default) — the crease-gated, area-weighted passes above.
        - ``"meshlib"`` — Zhang et al., "Mesh Denoising via a Novel Mumford-Shah Framework"
          (2015), eqs. 19-20, with the closed-form edge indicator. Each solve restarts from the
          original normals ``n0`` and solves the linear system ``n_f + sum_e w_e (n_f - n_r) =
          n0_f`` over the faces ``r`` across face ``f``'s edges, with
          ``w_e = gamma |e| v_e^2 * 2 / (P_f + P_r)``, ``|e|`` the edge's length and ``P`` a
          face's perimeter (rim edges included): the pair's mean perimeter, which makes the
          system symmetric. The answer is normalized and sets
          each edge's indicator for the next solve, ``v_e = rho / (rho + 2 gamma |n_f - n_r|^2)``
          with ``rho = beta / 0.002``: near ``1`` on a smooth edge and near ``0`` across a crease,
          which stops the crease from diffusing. The first solve takes ``v = 1``.

        ``"edge_neighbors"`` is the default because on smooth regions it comes closest to the
        noise-free normals, and its passes cost far less than one linear solve per iteration. Under
        heavy noise ``"meshlib"`` with a larger ``gamma`` keeps the faces along a sharp crease
        closer to their true normals.
    gamma
        The smoothing weight of ``method="meshlib"``: ``0`` keeps the input normals, and the
        larger it is the further each solve diffuses. Default ``5``. Must be non-negative.
    beta
        The crease sensitivity of ``method="meshlib"``: about ``0.001`` keeps sharp edges,
        ``0.01`` (the default) moderate ones and ``0.1`` smooths them. Read from the second solve
        on. Must be positive.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_faces,)`` unit normals on ``vertices.device``. A fresh buffer even when
        ``face_normals`` is passed: the passes rewrite the field in place.

    Raises
    ------
    ValueError
        If ``threshold`` is outside ``[0, 180]``, ``method`` is neither ``"edge_neighbors"`` nor
        ``"meshlib"``, or under ``"meshlib"`` ``gamma`` is negative or ``beta`` is not
        positive.
    RuntimeError
        If ``vertices``, ``faces``, ``face_adjacency``, ``face_normals`` and ``face_areas`` are not
        all on one device.

    See Also
    --------
    [`filter_two_step`][ordito.smoothing.filter_two_step]
    [`ordito.triangles.face_normals_and_areas`][ordito.triangles.face_normals_and_areas]

    Examples
    --------
    The creases of a box are sharper than the default 60 degree threshold, so its face normals
    survive unchanged; at 180 degrees every normal averages with its neighbours. The Mumford-Shah
    filter's first solve weighs every edge alike and blurs the creases too, and its edge indicator
    then finds them and keeps them:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _ = od.triangles.face_normals_and_areas(vertices, faces)
    filtered = od.smoothing.filter_normals(vertices, faces)
    print(np.allclose(filtered.numpy(), normals.numpy()))  # True
    blurred = od.smoothing.filter_normals(vertices, faces, threshold=180.0)
    print(np.allclose(blurred.numpy(), normals.numpy()))  # False


    def worst_cosine(field):
        return np.einsum("ij,ij->i", field.numpy(), normals.numpy()).min()


    one_solve = od.smoothing.filter_normals(vertices, faces, method="meshlib", iterations=1)
    print(bool(worst_cosine(one_solve) > 0.999))  # False
    mumford_shah = od.smoothing.filter_normals(vertices, faces, method="meshlib")
    print(bool(worst_cosine(mumford_shah) > 0.999))  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        face_adjacency=face_adjacency,
        face_normals=face_normals,
        face_areas=face_areas,
    )
    if method not in ("edge_neighbors", "meshlib"):
        raise ValueError(f"method must be 'edge_neighbors' or 'meshlib', got {method!r}")
    if not 0.0 <= threshold <= 180.0:
        raise ValueError(f"threshold must be in [0, 180] degrees, got {threshold}")
    mumford_shah = method == "meshlib"
    if mumford_shah:
        _require_mumford_shah_weights(gamma, beta)
    if iterations is None:
        iterations = 10 if mumford_shah else 20

    n_faces = faces.size // 3
    # A computed field is this call's own; a caller-supplied one is never written --
    # ``Trimesh.face_normals`` is one array shared with every other reader -- so the passes start
    # from it and write elsewhere.
    computed = face_normals is None or face_areas is None
    if computed:
        normals, areas = face_normals_and_areas(vertices, faces)
    else:
        assert face_normals is not None
        assert face_areas is not None
        normals, areas = face_normals, face_areas
    if n_faces == 0 or iterations <= 0:
        return normals if computed else _launch.clone(normals)

    if mumford_shah:
        mates = od.halfedge.halfedge_mates(faces, vertices.size)
        system = _mumford_shah_normals(faces, mates, gamma, beta)
        return _filter_mumford_shah_normals(system, vertices, normals, iterations)[0]
    if face_adjacency is None:
        # The pairs ``face_adjacency`` would list are the halfedges' mates, read three to a face.
        mates = od.halfedge.halfedge_mates(faces, vertices.size)
        passes = (
            kernel_smoothing.smooth_face_normals_over_mates,
            kernel_smoothing.smooth_face_normals_over_mates_serial,
            [mates],
        )
    else:
        pair_offsets, face_pairs = _incidence_rows(face_adjacency.flatten(), 2, n_faces)
        passes = (
            kernel_smoothing.smooth_face_normals,
            kernel_smoothing.smooth_face_normals_serial,
            [face_adjacency, pair_offsets, face_pairs],
        )
    return _smoothed_face_normals(normals, areas, *passes, threshold, iterations, owned=computed)


def filter_two_step(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    iterations: int | None = None,
    threshold: float = 60.0,
    normal_iterations: int | None = None,
    fit_iterations: int = 20,
    mates: wp.array[wp.int32] | None = None,
    method: Literal["edge_neighbors", "meshlab", "meshlib"] = "edge_neighbors",
    gamma: float = 5.0,
    beta: float = 0.01,
) -> wp.array[wp.vec3]:
    """
    Feature-preserving smoothing: filter the face normals, then fit the vertices to them.

    The one filter in this module that does **not** blur a crease. Every other scheme here diffuses
    positions directly, which cannot distinguish noise from a sharp edge — both are high-frequency.
    Two-step smoothing (Ohtake et al., and MeshLab's ``apply_coord_two_steps_smoothing``) separates
    the two questions:

    1. **Where should the surface face?** Diffuse the *normal* field with
       [`filter_normals`][ordito.smoothing.filter_normals], whose threshold refuses to average
       across a crease. Noise is removed; the crease is not.
    2. **Where should the vertices go?** Move each vertex so the planes through its incident faces'
       centroids with those filtered normals agree as well as possible — a gradient step repeated
       ``fit_iterations`` times, with no free step size (the average over incident faces is the
       step).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Not modified.
    faces
        ``(3 * n_faces,)`` triangle index buffer. The topology never changes.
    iterations
        Number of outer passes; each one re-derives the normals from the current positions and
        refits. MeshLab's ``stepsmoothnum``, default (``None``) ``3``; ``1`` under
        ``method="meshlib"``, where each pass also takes its input as the new guide.
    threshold
        Crease threshold in **degrees** for the normal filter. See
        [`filter_normals`][ordito.smoothing.filter_normals]. MeshLab's ``normalthr``, default
        ``60``. Unread under ``method="meshlib"``.
    normal_iterations
        Normal-diffusion passes per outer pass. MeshLab's ``stepnormalnum``, default (``None``)
        ``20``; under ``method="meshlib"`` the normal solves per outer pass, default ``10``.
    fit_iterations
        Vertex-fitting steps per outer pass. MeshLab's ``stepfitnum``, default ``20``; under
        ``method="meshlib"`` the least-squares solves.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the normal filter reads for its neighbours rather than pairing the halfedges again.
        Trusted, not checked. Unread under ``method="meshlab"``.
    method
        The normal filter of step 1; the vertex fitting is the same under the first two.

        - ``"edge_neighbors"`` (default) — [`filter_normals`][ordito.smoothing.filter_normals]'s
          pass: each face averages, by area, with the neighbours across its three edges whose
          normals lie within ``threshold`` of its own.
        - ``"meshlab"`` — MeshLab's ``apply_coord_two_steps_smoothing`` exactly: each face averages
          with the faces sharing a vertex with it, weighted ``(c - cos(threshold))^2`` by the
          cosine ``c`` between the two normals (clamped to ``[1e-4, 1]``) and kept where ``c``
          reaches ``cos(threshold)``, a threshold above 90 degrees acting as 90. **Its answer
          depends on the face order**: MeshLab's vertex walk visits only the faces of lower index
          than the one being filtered, and this reproduces that walk. On a noisy cube it rounds the
          corners inward, where the default keeps them. Both steps run in ``float64``, MeshLab's
          precision.
        - ``"meshlib"`` — Zhang et al., "Mesh Denoising via a Novel Mumford-Shah Framework"
          (2015), both steps: the normals are
          [`filter_normals`][ordito.smoothing.filter_normals]'s ``method="meshlib"`` at
          ``gamma``, ``beta`` and ``normal_iterations``, and the vertices then solve the linear
          least-squares problem ``min w^2 |x - g|^2 + sum_f |G x_f - d_f|^2`` ``fit_iterations``
          times, ``g`` the pass's input positions and ``w = 1 / sqrt(3)``. ``G x_f`` is face
          ``f``'s two edges from its first corner, ``x_0 - x_1`` and ``x_0 - x_2``, and ``d_f``
          the same edges of the current triangle projected onto the plane through its centroid
          with the filtered normal (collapsed onto a line when the projection turns it over).
    gamma
        The smoothing weight of ``method="meshlib"``; see
        [`filter_normals`][ordito.smoothing.filter_normals]. Default ``5``.
    beta
        The crease sensitivity of ``method="meshlib"``; see
        [`filter_normals`][ordito.smoothing.filter_normals]. Default ``0.01``.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` smoothed vertex positions on ``vertices.device``.

    Raises
    ------
    ValueError
        If ``threshold`` is outside ``[0, 180]``, ``method`` is not ``"edge_neighbors"``,
        ``"meshlab"`` or ``"meshlib"``, or under ``"meshlib"`` ``gamma`` is negative or
        ``beta`` is not positive.
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    See Also
    --------
    [`filter_normals`][ordito.smoothing.filter_normals]
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`filter_sharpen`][ordito.smoothing.filter_sharpen]

    Notes
    -----
    There is no volume constraint and none is needed: the fitting step moves each vertex *along* the
    filtered normals rather than toward its neighbours' mean, so the systematic inward drift that
    [`filter_laplacian`][ordito.smoothing.filter_laplacian] has to correct for does not arise. A
    flat region is already a fixed point of both halves.

    Examples
    --------
    Noise on a finely subdivided cube is removed while its edges stay sharp, so the volume stays
    close to 1:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    for _ in range(3):
        vertices, faces = od.remesh.subdivide(vertices, faces)
    noise = np.random.default_rng(0).normal(0.0, 0.005, (vertices.shape[0], 3))
    noisy = wp.array(vertices.numpy() + noise, dtype=wp.vec3)
    smoothed = od.smoothing.filter_two_step(noisy, faces)
    print(f"{od.measures.volume(smoothed, faces):.2f}")  # 1.00
    off_surface = np.abs(np.abs(smoothed.numpy()) - 0.5).min(axis=1)
    print(off_surface.mean() < np.abs(np.abs(noisy.numpy()) - 0.5).min(axis=1).mean())  # True
    denoised = od.smoothing.filter_two_step(noisy, faces, method="meshlib")
    print(f"{od.measures.volume(denoised, faces):.2f}")  # 1.00
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    if method not in ("edge_neighbors", "meshlab", "meshlib"):
        raise ValueError(f"method must be 'edge_neighbors', 'meshlab' or 'meshlib', got {method!r}")
    mumford_shah = method == "meshlib"
    if mumford_shah:
        _require_mumford_shah_weights(gamma, beta)
    if iterations is None:
        iterations = 1 if mumford_shah else 3
    if normal_iterations is None:
        normal_iterations = 10 if mumford_shah else 20
    device = vertices.device
    n = vertices.size
    n_faces = faces.size // 3
    if n == 0 or n_faces == 0 or iterations <= 0:
        return _launch.clone(vertices)
    if not 0.0 <= threshold <= 180.0:
        raise ValueError(f"threshold must be in [0, 180] degrees, got {threshold}")
    if mumford_shah:
        return _mumford_shah_two_step(
            vertices, faces, mates, iterations, normal_iterations, fit_iterations, gamma, beta
        )

    # The topology is fixed, so both incidence tables are built once for every pass of both halves:
    # the halfedge mates the normal passes read their neighbours off, and the vertex -> face rows
    # the fit steps gather over, whose lengths are the incident-face counts that set the step.
    # MeshLab's normal pass walks the vertex -> face rows too, so it needs no mates.
    vf_offsets, vertex_faces = _incidence_rows(faces, 3, n)
    if method == "meshlab":
        return _meshlab_two_step(
            vertices,
            faces,
            vertex_faces,
            vf_offsets,
            threshold,
            iterations,
            normal_iterations,
            fit_iterations,
        )
    if mates is None:
        mates = od.halfedge.halfedge_mates(faces, n, vertex_faces=(vertex_faces, vf_offsets))
    normal_pass = (
        kernel_smoothing.smooth_face_normals_over_mates,
        kernel_smoothing.smooth_face_normals_over_mates_serial,
        [mates],
    )
    # The fit steps ping-pong between two buffers of this call; the input is only ever read.
    positions = vertices
    spare: wp.array[wp.vec3] | None = None
    # The face field, its areas and the normal passes' second buffer, lent to every outer pass:
    # the field they held is spent by the time the next pass recomputes it.
    #
    # Forming the field inside the first normal pass instead (each face's own and its three
    # neighbours' normals from the positions, one launch fewer per outer pass) was measured and
    # declined: that pass is 2.1x the face pass plus the plain first pass on a scrambled 1.3 M-face
    # sphere and 1.27x at 82 k faces (four gathered faces' cross products per face against reading
    # a table).
    face_field, spare_normals = _launch.carve(
        wp.vec3, (n_faces, n_faces if normal_iterations > 0 else 0), device
    )
    normal_areas = _launch.empty(n_faces, dtype=wp.float32, device=device)
    for _ in range(iterations):
        _launch.launch(
            kernel_triangles.face_normals_and_areas,
            dim=n_faces,
            inputs=[positions, faces],
            outputs=[face_field, normal_areas],
            device=device,
        )
        normals = face_field
        if normal_iterations > 0:
            normals = _smoothed_face_normals(
                normals,
                normal_areas,
                *normal_pass,
                threshold,
                normal_iterations,
                owned=True,
                target=spare_normals,
            )
        if wp.get_device(device).is_cpu and fit_iterations > 0:
            # The CPU device runs a launch's threads one after another: every fit step in one
            # launch (``fit_vertices_to_normals_serial``), the same rotation to the bit. Step
            # ``k`` writes ``spare`` for even ``k`` and ``positions`` for odd, a second buffer of
            # this call's while ``positions`` is still the input.
            if spare is None:
                spare = _launch.empty(n, dtype=wp.vec3, device=device)
            second = positions
            if positions is vertices and fit_iterations > 1:
                second = _launch.empty(n, dtype=wp.vec3, device=device)
            _launch.launch(
                kernel_smoothing.FIT_VERTICES_TO_NORMALS_SERIAL[wp.vec3],
                dim=1,
                inputs=[positions, faces, normals, vertex_faces, vf_offsets, fit_iterations],
                outputs=[spare, second],
                device=device,
            )
            if fit_iterations % 2 == 1:
                positions, spare = spare, (None if second is vertices else second)
            else:
                positions = second
            continue
        for _fit in range(fit_iterations):
            if spare is None:
                spare = _launch.empty(n, dtype=wp.vec3, device=device)
            _launch.launch(
                kernel_smoothing.FIT_VERTICES_TO_NORMALS[wp.vec3],
                dim=n,
                inputs=[positions, faces, normals, vertex_faces, vf_offsets],
                outputs=[spare],
                device=device,
            )
            positions, spare = spare, (None if positions is vertices else positions)
    return _launch.clone(vertices) if positions is vertices else positions


def _meshlab_two_step(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_faces: wp.array[wp.int32],
    vf_offsets: wp.array[wp.int32],
    threshold: float,
    iterations: int,
    normal_iterations: int,
    fit_iterations: int,
) -> wp.array[wp.vec3]:
    """
    Run ``filter_two_step(method="meshlab")``: MeshLab's normal passes and the fit, in ``float64``.

    MeshLab smooths in ``double``, and sixty ``float32`` normal passes drift from it by up to
    ``1e-5`` on a scrambled sphere; carried in ``float64`` from the rounded input to the rounded
    output, only the output's rounding separates the two. The face field is crossed at corner 0, as
    vcg forms it.
    """
    device = vertices.device
    n = vertices.size
    n_faces = faces.size // 3
    positions, spare, field, spare_field = _launch.carve(wp.vec3d, (n, n, n_faces, n_faces), device)
    od.array.copyto(positions, vertices)
    no_areas = _launch.empty(0, dtype=wp.float32, device=device)
    threshold_cos = wp.float64(math.cos(math.radians(threshold)))
    rows = [faces, vertex_faces, vf_offsets]
    for _ in range(iterations):
        _launch.launch(
            kernel_smoothing.CORNER_CROSS_NORMALS[wp.vec3d],
            dim=n_faces,
            inputs=[positions, faces],
            outputs=[field],
            device=device,
        )
        if wp.get_device(device).is_cpu:
            # The CPU device runs a launch's threads one after another: every pass, then every
            # fit step, in one launch each, the same rotations to the bit.
            if normal_iterations > 0:
                _launch.launch(
                    kernel_smoothing.SMOOTH_FACE_NORMALS_MESHLAB_SERIAL[wp.vec3d],
                    dim=1,
                    inputs=[field, *rows, threshold_cos, normal_iterations],
                    outputs=[spare_field, field],
                    device=device,
                )
                if normal_iterations % 2 == 1:
                    field, spare_field = spare_field, field
            if fit_iterations > 0:
                _launch.launch(
                    kernel_smoothing.FIT_VERTICES_TO_NORMALS_SERIAL[wp.vec3d],
                    dim=1,
                    inputs=[positions, faces, field, vertex_faces, vf_offsets, fit_iterations],
                    outputs=[spare, positions],
                    device=device,
                )
                if fit_iterations % 2 == 1:
                    positions, spare = spare, positions
            continue
        for _pass in range(normal_iterations):
            _launch.launch(
                kernel_smoothing.SMOOTH_FACE_NORMALS_MESHLAB[wp.vec3d],
                dim=n_faces,
                inputs=[field, no_areas, *rows, threshold_cos],
                outputs=[spare_field],
                device=device,
            )
            field, spare_field = spare_field, field
        for _fit in range(fit_iterations):
            _launch.launch(
                kernel_smoothing.FIT_VERTICES_TO_NORMALS[wp.vec3d],
                dim=n,
                inputs=[positions, faces, field, vertex_faces, vf_offsets],
                outputs=[spare],
                device=device,
            )
            positions, spare = spare, positions
    return od.array.astype(positions, wp.vec3)


def _mumford_shah_two_step(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32] | None,
    iterations: int,
    normal_iterations: int,
    fit_iterations: int,
    gamma: float,
    beta: float,
) -> wp.array[wp.vec3]:
    """
    ``filter_two_step(method="meshlib")`` on a non-empty mesh, ``iterations >= 1``.

    Both systems depend on the topology alone for their pattern, and the vertex system for its
    values too, so each is built once for every pass of the call.
    """
    device = vertices.device
    n_faces = faces.size // 3
    if mates is None:
        mates = od.halfedge.halfedge_mates(faces, vertices.size)
    normal_system = _mumford_shah_normals(faces, mates, gamma, beta)
    point_system = _normals_to_points(faces, vertices) if fit_iterations > 0 else None
    face_field = _launch.empty(n_faces, dtype=wp.vec3, device=device)
    face_areas = _launch.empty(n_faces, dtype=wp.float32, device=device)
    positions = vertices
    for _ in range(iterations):
        _launch.launch(
            kernel_triangles.face_normals_and_areas,
            dim=n_faces,
            inputs=[positions, faces],
            outputs=[face_field, face_areas],
            device=device,
        )
        normals = face_field
        if normal_iterations > 0:
            normals, normal_system = _filter_mumford_shah_normals(
                normal_system, positions, face_field, normal_iterations
            )
        if point_system is not None:
            positions = _fit_points_to_normals(point_system, positions, normals, fit_iterations)
    return _launch.clone(vertices) if positions is vertices else positions


def _require_mumford_shah_weights(gamma: float, beta: float) -> None:
    """Raise ``ValueError`` unless ``gamma >= 0`` and ``beta > 0``, the Mumford-Shah weights."""
    if not gamma >= 0.0:
        raise ValueError(f"gamma must be non-negative, got {gamma}")
    if not beta > 0.0:
        raise ValueError(f"beta must be positive, got {beta}")


class _MumfordShahNormals(NamedTuple):
    """
    The Mumford-Shah face normal filter over one face set: its pattern, buffers and solver state.

    The face system's pattern is the face graph, built once
    (``_mumford_shah_normals``); each
    ``_filter_mumford_shah_normals`` writes the
    geometry the values read, then runs ``iterations`` value-and-solve rounds, every one
    warm-started from the last. A round's values read the previous round's solution for the edge
    indicator, so the indicator needs no buffer of its own. The solver's Jacobi diagonal is the
    first round's; later rounds lower the couplings, which changes its rate and not its answer.
    """

    faces: wp.array[wp.int32]
    mates: wp.array[wp.int32]
    gamma: wp.float32
    beta: wp.float32
    offsets: wp.array[wp.int32]
    starts: wp.array[wp.int32]
    order: wp.array[wp.int32]
    values: wp.array[wp.float64]
    lengths: wp.array[wp.float32]
    perimeters: wp.array[wp.float32]
    matrix: odt.BsrMatrix[wp.float64]
    rhs: odt.Array2dFloat64
    solution: odt.Array2dFloat64
    # Built by the first round, after the first values exist: the state derives its Jacobi
    # diagonal from them.
    solver: Callable[[], object] | None


def _mumford_shah_normals(
    faces: wp.array[wp.int32], mates: wp.array[wp.int32], gamma: float, beta: float
) -> _MumfordShahNormals:
    """Build the face system's pattern and buffers over ``faces``, with no solver yet."""
    device = faces.device
    n_faces = faces.size // 3
    count = 4 * n_faces
    keys, order = od.array.csr_key_buffers(count, device)
    _launch.launch(
        kernel_smoothing.mumford_shah_face_keys,
        dim=n_faces,
        inputs=[mates, wp.int32(n_faces)],
        outputs=[keys, order],
        device=device,
    )
    offsets, columns, starts = od.array.csr_from_keys(keys, order, count, n_faces, n_faces)
    # The system's values, the geometry the values read and the batched right-hand side and
    # solution: every table the system holds, in one allocation.
    values, lengths, perimeters, rhs, solution = _launch.carve_typed(
        (
            (wp.float64, count),
            (wp.float32, 3 * n_faces),
            (wp.float32, n_faces),
            (wp.float64, 3 * n_faces),
            (wp.float64, 3 * n_faces),
        ),
        device,
    )
    return _MumfordShahNormals(
        faces,
        mates,
        wp.float32(gamma),
        wp.float32(beta),
        offsets,
        starts,
        order,
        values,
        lengths,
        perimeters,
        od.array.bsr_from_csr(n_faces, n_faces, offsets, columns, values),
        odt.as_array2d(rhs.reshape((3, n_faces)), wp.float64),
        odt.as_array2d(solution.reshape((3, n_faces)), wp.float64),
        None,
    )


def _filter_mumford_shah_normals(
    system: _MumfordShahNormals,
    vertices: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    iterations: int,
) -> tuple[wp.array[wp.vec3], _MumfordShahNormals]:
    """
    Filter ``normals``, the face normals of ``vertices``, in ``iterations >= 1`` solves.

    Returns the filtered normals and ``system`` holding its solver, for the next call to reuse.
    """
    device = vertices.device
    n_faces = normals.size
    _launch.launch(
        kernel_smoothing.mumford_shah_face_geometry,
        dim=n_faces,
        inputs=[vertices, system.faces, normals],
        outputs=[system.lengths, system.perimeters, system.rhs, system.solution],
        device=device,
    )
    for index in range(iterations):
        _launch.launch(
            kernel_smoothing.mumford_shah_face_values,
            dim=n_faces,
            inputs=[
                system.offsets,
                system.starts,
                system.order,
                system.mates,
                system.lengths,
                system.perimeters,
                system.solution,
                wp.int32(1 if index == 0 else 0),
                system.gamma,
                system.beta,
            ],
            outputs=[system.values],
            device=device,
        )
        if system.solver is None:
            # Built after the first values exist: the state derives its Jacobi diagonal from
            # them. Iterated, never factored: the values change every round.
            system = system._replace(
                solver=twl.spd_column_solver(
                    system.matrix,
                    system.rhs,
                    system.solution,
                    tol=_MUMFORD_SHAH_NORMAL_TOLERANCE,
                    factorize=False,
                )
            )
        assert system.solver is not None
        system.solver()
    filtered = _launch.empty(n_faces, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_smoothing.normalize_solved_normals,
        dim=n_faces,
        inputs=[system.solution],
        outputs=[filtered],
        device=device,
    )
    return filtered, system


# The vertex update's guide weight ``1 / sqrt(3)``, rounded to ``float32`` (``0x1.279a74p-1``) as
# ``method="meshlib"``'s reference forms it: against shape rows that are a face's two edges from
# corner 0, it keeps the balance a unit weight had against each corner's offset from the other two.
_MUMFORD_SHAH_GUIDE_WEIGHT = 0.5773502588272095


class _NormalsToPoints(NamedTuple):
    """
    The Mumford-Shah vertex update over one face set: ``(w^2 I + M^T M) x = w^2 g + M^T d``.

    ``M`` stacks two shape rows per face (``kernels/smoothing.corner_pair_gram``), so the operator
    depends on the topology alone. A solve's right-hand side is the guide plus each face's
    projected shape, gathered over the vertex -> corner rows. Assembled once
    (``_normals_to_points``). Iterated, never factored: the
    operator's spectrum lies in ``[w^2, w^2 + |M|^2]``, and each solve warm-starts from the last
    (``_MUMFORD_SHAH_POINT_TOLERANCE``).
    """

    faces: wp.array[wp.int32]
    guide_weight_sq: wp.float64
    corner_offsets: wp.array[wp.int32]
    corners: wp.array[wp.int32]
    corner_terms: wp.array[wp.vec3d]
    rhs: odt.Array2dFloat64
    solution: odt.Array2dFloat64
    solver: Callable[[], object]


def _normals_to_points(faces: wp.array[wp.int32], vertices: wp.array[wp.vec3]) -> _NormalsToPoints:
    """Assemble the vertex update's operator, buffers and solver over ``faces``."""
    device = vertices.device
    n = vertices.size
    n_faces = faces.size // 3
    # The guide's weight ``w``: every point is drawn to its pass's input.
    guide_weight_sq = wp.float64(_MUMFORD_SHAH_GUIDE_WEIGHT * _MUMFORD_SHAH_GUIDE_WEIGHT)
    count = 9 * n_faces + n
    keys, order = od.array.csr_key_buffers(count, device)
    values = _launch.empty(count, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_smoothing.normals_to_points_keys,
        dim=max(n_faces, n),
        inputs=[faces, wp.int32(n_faces), wp.int32(n), guide_weight_sq],
        outputs=[keys, order, values],
        device=device,
    )
    matrix = od.array.csr_from_coo_keys(n, n, keys, order, values)
    corner_offsets, corners = _incidence_rows(faces, 1, n)
    # The per-corner terms and the batched right-hand side and solution, in one allocation.
    corner_terms, rhs_flat, solution_flat = _launch.carve_typed(
        ((wp.vec3d, 3 * n_faces), (wp.float64, 3 * n), (wp.float64, 3 * n)), device
    )
    rhs = odt.as_array2d(rhs_flat.reshape((3, n)), wp.float64)
    solution = odt.as_array2d(solution_flat.reshape((3, n)), wp.float64)
    solver = twl.spd_column_solver(
        matrix, rhs, solution, tol=_MUMFORD_SHAH_POINT_TOLERANCE, factorize=False
    )
    return _NormalsToPoints(
        faces, guide_weight_sq, corner_offsets, corners, corner_terms, rhs, solution, solver
    )


def _fit_points_to_normals(
    system: _NormalsToPoints, guide: wp.array[wp.vec3], normals: wp.array[wp.vec3], iterations: int
) -> wp.array[wp.vec3]:
    """Fit the vertices to the face ``normals`` from ``guide`` in ``iterations >= 1`` solves."""
    device = guide.device
    n = guide.size
    n_faces = normals.size
    _launch.launch(
        kernel_smoothing.vec3_to_columns,
        dim=n,
        inputs=[guide],
        outputs=[system.solution],
        device=device,
    )
    for _ in range(iterations):
        _launch.launch(
            kernel_smoothing.project_to_target_normals,
            dim=n_faces,
            inputs=[system.solution, system.faces, normals],
            outputs=[system.corner_terms],
            device=device,
        )
        _launch.launch(
            kernel_smoothing.normals_to_points_rhs,
            dim=n,
            inputs=[
                guide,
                system.corner_offsets,
                system.corners,
                system.corner_terms,
                system.guide_weight_sq,
            ],
            outputs=[system.rhs],
            device=device,
        )
        system.solver()
    positions = _launch.empty(n, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_smoothing.columns_to_vec3,
        dim=n,
        inputs=[system.solution],
        outputs=[positions],
        device=device,
    )
    return positions


def _smoothed_face_normals(
    normals: wp.array[wp.vec3],
    areas: wp.array[wp.float32],
    kernel: odt.Kernel,
    serial: odt.Kernel,
    adjacency_inputs: list[odt.ArrayNd],
    threshold: float,
    iterations: int,
    *,
    owned: bool,
    target: wp.array[wp.vec3] | None = None,
) -> wp.array[wp.vec3]:
    """
    Run ``iterations >= 1`` crease-gated normal passes from ``normals``, a launch each (CPU: one).

    ``kernel`` is ``kernels.smoothing``'s pass over the adjacency table ``adjacency_inputs``
    names, ``serial`` its every-pass form for the CPU device.
    The passes ping-pong between two buffers: ``target`` (allocated when ``None``) and ``normals``
    itself only when ``owned``, so a caller's field is read and never written. The result is one
    of the two; the other is free once this returns.
    """
    device = normals.device
    n_faces = normals.size
    threshold_cos = wp.float32(math.cos(math.radians(threshold)))
    source = normals
    if target is None:
        target = _launch.empty(n_faces, dtype=wp.vec3, device=device)
    if wp.get_device(device).is_cpu:
        # The CPU device runs a launch's threads one after another: every pass in one launch
        # (``serial``), the same rotation to the bit. Pass ``k`` writes ``target`` for even ``k``
        # and the second buffer for odd, ``normals`` itself when it is this call's.
        spare = normals
        if iterations > 1 and not owned:
            spare = _launch.empty(n_faces, dtype=wp.vec3, device=device)
        _launch.launch(
            serial,
            dim=1,
            inputs=[normals, areas, *adjacency_inputs, threshold_cos, iterations],
            outputs=[target, spare],
            device=device,
        )
        return target if iterations % 2 == 1 else spare
    for index in range(iterations):
        _launch.launch(
            kernel,
            dim=n_faces,
            inputs=[source, areas, *adjacency_inputs, threshold_cos],
            outputs=[target],
            device=device,
        )
        if index == iterations - 1:
            break
        if source is normals and not owned:
            source, target = target, _launch.empty(n_faces, dtype=wp.vec3, device=device)
        else:
            source, target = target, source
    return target


def _incidence_rows(
    indices: odt.ArrayNd, arity: int, n_rows: int
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Incidence CSR of a flat ``arity``-wide index buffer, as ``(offsets, items)``.

    Row ``r`` lists the item ``e // arity`` of every entry ``e`` naming ``r``, once per entry: a
    vertex's faces from the face buffer (``arity = 3``), a face's adjacency rows from the flattened
    pairs (``arity = 2``). Items ascend within each row on the CPU device, and on a CUDA device
    under the deterministic setting; otherwise they come in the order the fill's atomics commit.
    """
    device = indices.device
    n_entries = indices.size
    # One zeroed allocation: the offsets, whose entries from 2 on take the row counts, and the
    # items. The counts are scanned in place, and the fill's claims advance each row's start to its
    # end (``kernels/array.claim_row_slot``), so the buffer ends as the offsets.
    buffer, items = _launch.carve(wp.int32, (n_rows + 2, n_entries), device, zeroed=True)
    offsets = _launch.view(buffer, 0, n_rows + 1)
    if n_entries == 0:
        return offsets, items
    counts = _launch.view(buffer, 2, n_rows + 2)
    _launch.launch(
        kernel_scatter.count_occurrences, dim=n_entries, inputs=[indices, counts], device=device
    )
    # The total is the entry count, known on the host, so the scan needs no readback.
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    _launch.launch(
        kernel_smoothing.scatter_incidence_rows,
        dim=n_entries,
        inputs=[indices, arity],
        outputs=[buffer, items],
        device=device,
    )
    if is_deterministic():
        _launch.launch(
            kernel_array.sort_segments, dim=n_rows, inputs=[offsets, items], device=device
        )
    return offsets, items


def filter_sharpen(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    weight: float = 0.3,
    weight_original: float = 1.0,
    iterations: int = 5,
    laplacian_operator: odt.BsrMatrix[wp.float32] | None = None,
    method: Literal["unsharp_mask", "graph_laplacian"] = "unsharp_mask",
) -> wp.array[wp.vec3]:
    """
    Sharpen a surface by adding back the detail a smoothing pass removes.

    The inverse of a smoothing filter, built from one: the difference between the mesh and its
    Laplacian-smoothed self *is* its high-frequency content, so adding a multiple of that difference
    exaggerates every feature. This is **unsharp masking**, the photographic technique, applied to
    vertex positions instead of pixels — MeshLab spells it ``apply_coord_unsharp_mask`` — and it is
    the standard way to recover crispness lost to an earlier smoothing or a decimation. With the
    default operator it is MeshLab's filter: each smoothing pass weights a neighbour by the faces on
    its edge and keeps a rim vertex on the rim
    ([`face_weighted_laplacian`][ordito.laplacian.face_weighted_laplacian]).

    ``method="graph_laplacian"`` is the other common sharpener, Open3D's ``filter_sharpen``: each
    pass pushes every vertex away from its undirected 1-ring by ``weight`` times the *unnormalized*
    graph Laplacian, ``v + weight * sum_j (v - v_j)``, so a high-degree vertex moves further. It
    subtracts no smoothed copy, and ``iterations`` repeats the step rather than deepening a
    smoothing.

    The name says what it returns, which is *positions* rather than a mask: the ``*_mask`` family
    in this package is boolean throughout.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Not modified.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    weight
        How much of the detail to add back. ``0`` leaves the mesh unchanged and large values amplify
        noise as readily as features. MeshLab's ``weight``, default ``0.3``; Open3D's ``strength``
        under ``method="graph_laplacian"``.
    weight_original
        Multiplier on the original position, MeshLab's ``weightorig``. ``1`` (the default) keeps the
        surface where it is and only sharpens; anything else scales the whole mesh about the origin.
        The unsharp mask's alone: ``method="graph_laplacian"`` has no original-position term.
    iterations
        Laplacian passes used to define "smoothed", so this sets the *scale* of detail that gets
        amplified: more passes remove lower frequencies and therefore sharpen more coarsely.
        MeshLab's ``iterations``, default ``5``. Under ``method="graph_laplacian"``, the number of
        sharpening steps, Open3D's ``number_of_iterations``.
    laplacian_operator
        ``(n_vertices, n_vertices)`` optional precomputed operator: the row-stochastic smoothing
        operator (MeshLab's, [`face_weighted_laplacian`][ordito.laplacian.face_weighted_laplacian],
        built here when ``None``), or under ``method="graph_laplacian"`` the graph Laplacian to
        step through ([`graph_laplacian`][ordito.laplacian.graph_laplacian], built here when
        ``None``).
    method
        ``"unsharp_mask"`` (default) or ``"graph_laplacian"``, the two sharpeners above.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_vertices,)`` sharpened vertex positions on ``vertices.device``.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.
    ValueError
        If ``method`` is not ``"unsharp_mask"`` or ``"graph_laplacian"``, or is
        ``"graph_laplacian"`` with a ``weight_original`` other than ``1``.

    See Also
    --------
    [`filter_laplacian`][ordito.smoothing.filter_laplacian]
    [`filter_two_step`][ordito.smoothing.filter_two_step]
    [`ordito.laplacian.face_weighted_laplacian`][]
        The unsharp mask's default smoothing operator.

    Examples
    --------
    Sharpening exaggerates what smoothing removes; on a sphere that is its curvature, so the
    sphere grows:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    sharpened = od.smoothing.filter_sharpen(vertices, faces)
    print(od.measures.volume(sharpened, faces) > od.measures.volume(vertices, faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if method not in ("unsharp_mask", "graph_laplacian"):
        raise ValueError(f"method must be 'unsharp_mask' or 'graph_laplacian', got {method!r}")
    if method == "graph_laplacian" and weight_original != 1.0:
        raise ValueError(
            f"weight_original applies to the unsharp mask only, got {weight_original} with "
            "method='graph_laplacian'"
        )
    device = vertices.device
    n = vertices.size
    out = _launch.empty(n, dtype=wp.vec3, device=device)
    if n == 0:
        return out
    if method == "graph_laplacian":
        graph: _Averaging | None = laplacian_operator
        if graph is None:
            graph = _ring_rows(faces, n)
        if graph is None:
            graph = laplacian.graph_laplacian(vertices, faces)
        step = wp.float64(weight)

        def graph_pass(_index: int, src: _Positions, dst: _Positions) -> None:
            _launch.launch(
                kernel_smoothing.GRAPH_SHARPEN_PASS[src.dtype, dst.dtype],
                dim=n,
                inputs=[graph.offsets, graph.columns, graph.values, src, step],
                outputs=[dst],
                device=device,
            )

        return _vec3_passes(
            vertices,
            max(iterations, 0),
            graph_pass,
            out=out,
            serial=_SerialPasses(kernel_smoothing.PASS_GRAPH_SHARPEN, graph, weight, weight),
        )
    # No volume constraint on the inner smoothing: its rescaling would leak into the difference and
    # show up as a uniform scaling of the sharpened mesh rather than as detail. The smoothed
    # positions are ``filter_laplacian(lamb=1, volume_constraint=False)``'s, written into ``out``
    # and sharpened there in place.
    if iterations <= 0:
        _launch.map(
            kernel_smoothing.unsharp_step,
            vertices,
            vertices,
            wp.float32(weight),
            wp.float32(weight_original),
            out=out,
        )
        return out
    rows = _ring_rows(faces, n, face_weighted=True) if laplacian_operator is None else None
    operator: _Averaging
    if rows is not None:
        operator = rows
    elif laplacian_operator is not None:
        operator = laplacian_operator
    else:
        operator = laplacian.face_weighted_laplacian(vertices, faces)
    coeff = wp.float64(1.0)

    def sharpen_pass(index: int, src: _Positions, dst: _Positions) -> None:
        # The last pass applies the unsharp mask as it writes, so the smoothed field is not stored.
        if index < iterations - 1 and rows is not None:
            _launch.launch(
                kernel_smoothing.FACE_WEIGHTED_PASS[src.dtype],
                dim=n,
                inputs=[rows.offsets, rows.columns, src],
                outputs=[dst],
                device=device,
            )
            return
        if index < iterations - 1:
            _diffuse_pass(operator, coeff, src, dst)
            return
        _launch.launch(
            kernel_smoothing.SHARPEN_PASS[src.dtype],
            dim=n,
            inputs=[
                operator.offsets,
                operator.columns,
                operator.values,
                src,
                coeff,
                vertices,
                wp.float32(weight),
                wp.float32(weight_original),
            ],
            outputs=[dst],
            device=device,
        )

    _vec3_passes(vertices, iterations, sharpen_pass, out=out)
    return out


# ---------------------------------------------------------------------------
# Private cross-cutting helpers
# ---------------------------------------------------------------------------


def _resolved_operator(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    laplacian_operator: odt.BsrMatrix[wp.float32] | None,
    *,
    symmetric: bool = False,
    region: wp.array[wp.bool] | wp.array[wp.float32] | None = None,
    closed_ring: bool = False,
) -> odt.BsrMatrix[wp.float32]:
    """
    Return the caller's row-stochastic operator, or the uniform-weight default built here.

    Every position filter here takes an optional prebuilt operator so a caller running several
    passes pays for the assembly once; this is the one place that decides what ``None`` means.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        Length-``3 * n_faces`` ``wp.int32`` triangle index buffer.
    laplacian_operator
        Prebuilt operator, or ``None`` to build the uniform-weight one.
    symmetric
        Build the undirected (symmetric) 1-ring operator instead of the directed default, the
        neighbours Open3D's ``adjacency_list`` and MeshLab's face loops give a boundary vertex
        ([`filter_neighborhood_average`][ordito.smoothing.filter_neighborhood_average],
        [`filter_humphrey`][ordito.smoothing.filter_humphrey]'s ``method="meshlab"``).
    region
        A filter's ``mask`` or ``weights`` (``_check_region``), localizing the operator through
        ``_region_operator``; ``None`` returns the operator itself.
    closed_ring
        Blend the region into the closed-ring average instead of the operator (the
        ``filter_neighborhood_average`` form, see ``kernels/smoothing.region_operator_rows``).

    Returns
    -------
    warp.sparse.BsrMatrix
        The operator to diffuse through.
    """
    operator = (
        laplacian_operator
        if laplacian_operator is not None
        else laplacian.laplacian(vertices, faces, symmetric=symmetric)
    )
    if region is None:
        return operator
    return _region_operator(operator, region, closed_ring=closed_ring)


class _OperatorRows(NamedTuple):
    """A square averaging operator's rows; with no ``values`` a row's entries weigh the same."""

    offsets: wp.array[wp.int32]
    columns: wp.array[wp.int32]
    values: wp.array[wp.float32] | None


_Averaging: TypeAlias = "odt.BsrMatrix[wp.float32] | _OperatorRows"
"""What a pass that applies an averaging operator reads it from."""


def _averaging_rows(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    laplacian_operator: odt.BsrMatrix[wp.float32] | None,
    *,
    region: wp.array[wp.bool] | wp.array[wp.float32] | None = None,
) -> _Averaging:
    """
    ``_resolved_operator`` for passes that only apply it, which need no matrix assembled.

    A row of the uniform operator is the mean of the next vertex over the vertex's corners, a
    neighbour that two faces reach counted twice. So the corners listed by vertex are its rows, in
    any order and with no weight stored: two launches and a scan, where the matrix is ordered,
    counted and written. Same arguments and values, to the rounding of a row's ``float64`` sum.
    """
    device = faces.device
    if (
        laplacian_operator is not None
        or faces.size == 0
        # A row sums in the order its corners arrived in, which a CUDA device does not repeat.
        or (is_deterministic() and not wp.get_device(device).is_cpu)
    ):
        return _resolved_operator(vertices, faces, laplacian_operator, region=region)
    rows, _ = _corner_rows(faces, vertices.size)
    return rows if region is None else _region_operator(rows, region, closed_ring=False)


def _corner_rows(
    faces: wp.array[wp.int32], n: int, *, both_sides: bool = False
) -> tuple[_OperatorRows, wp.array[wp.int32] | None]:
    """
    ``_averaging_rows``' rows: the next vertex after each corner, by the corner's own.

    With ``both_sides`` the vertex before each corner comes too, entry for entry; else ``None``.
    """
    device = faces.device
    # ``kernels/array.claim_row_slot``'s buffer, whose claims leave the rows' bounds in its front.
    claims = _launch.zeros(n + 2, dtype=wp.int32, device=device)
    counts = _launch.view(claims, 2, n + 2)
    _launch.launch(
        kernel_scatter.count_occurrences, dim=faces.size, inputs=[faces, counts], device=device
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    columns = _launch.empty(faces.size, dtype=wp.int32, device=device)
    previous = _launch.empty(faces.size, dtype=wp.int32, device=device) if both_sides else None
    _launch.launch(
        kernel_smoothing.scatter_next_vertices,
        dim=faces.size,
        inputs=[faces, claims, columns, previous],
        device=device,
    )
    return _OperatorRows(_launch.view(claims, 0, n + 1), columns, None), previous


def _ring_rows(
    faces: wp.array[wp.int32], n: int, *, face_weighted: bool = False
) -> _OperatorRows | None:
    """
    List each vertex's neighbours once, or ``None`` where the assembled operator is due.

    An interior vertex's ring is the vertices after its corners, so the corners listed by vertex
    (``_corner_rows``) are the symmetric 1-ring's rows but at the vertices whose edges do not pair
    up, which take both sides and are then thinned to distinct neighbours. The rows of ``laplacian``
    (``symmetric=True``) and ``graph_laplacian``'s neighbours, unordered and with no weight stored;
    with ``face_weighted`` those ``kernels/smoothing.face_weighted_ring_row`` reads
    ``face_weighted_laplacian`` off. ``None`` on CUDA under the deterministic setting
    (``_averaging_rows``), and for a mesh with a face that repeats a vertex or a vertex of more than
    ``RING_ROW_CORNERS`` corners.
    """
    device = faces.device
    if faces.size == 0 or (is_deterministic() and not wp.get_device(device).is_cpu):
        return None
    # ``kernels/array.claim_row_slot``'s buffer and, past its counts, the flag that refuses a mesh.
    claims = _launch.zeros(n + 3, dtype=wp.int32, device=device)
    counts = _launch.view(claims, 2, n + 2)
    refused = _launch.view(claims, n + 2, n + 3)
    twist = _launch.zeros(n, dtype=wp.int64, device=device)
    _launch.launch(
        kernel_smoothing.count_ring_corners,
        dim=faces.size,
        inputs=[faces],
        outputs=[counts, twist, refused],
        device=device,
    )
    _launch.launch(
        kernel_smoothing.size_ring_rows,
        dim=n,
        inputs=[twist, counts],
        outputs=[refused],
        device=device,
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    # Host readback: the entries size the rows, and a refused mesh takes the operator instead.
    entries, is_refused = read_values(claims, n + 1, 2)
    if is_refused:
        return None
    columns = _launch.empty(int(entries), dtype=wp.int32, device=device)
    _launch.launch(
        kernel_smoothing.scatter_ring_corners,
        dim=faces.size,
        inputs=[faces, twist],
        outputs=[claims, columns],
        device=device,
    )
    offsets = _launch.view(claims, 0, n + 1)
    _launch.launch(
        kernel_smoothing.settle_ring_rows,
        dim=n,
        inputs=[offsets, twist, wp.int32(1 if face_weighted else 0), columns],
        device=device,
    )
    return _OperatorRows(offsets, columns, None)


def _symmetric_rows(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    laplacian_operator: odt.BsrMatrix[wp.float32] | None,
    *,
    region: wp.array[wp.bool] | wp.array[wp.float32] | None = None,
    closed_ring: bool = False,
) -> _Averaging:
    """``_resolved_operator(symmetric=True)`` for passes that only apply it (``_ring_rows``)."""
    if laplacian_operator is None and region is None:
        rows = _ring_rows(faces, vertices.size)
        if rows is not None:
            return rows
    return _resolved_operator(
        vertices, faces, laplacian_operator, symmetric=True, region=region, closed_ring=closed_ring
    )


def _region_operator(
    operator: _Averaging, region: wp.array[wp.bool] | wp.array[wp.float32], *, closed_ring: bool
) -> odt.BsrMatrix[wp.float32]:
    """
    Localize ``operator`` to a ``region``'s weights ``w``: ``diag(w) L + diag(1 - w)``.

    ``region`` is a filter's ``mask`` (``w`` 0 or 1) or ``weights`` (``w`` clamped to [0, 1]).

    An explicit pass through the result moves each vertex ``w`` of its step and a weight-0 row is
    the identity's, so every filter path that applies the operator (explicit, implicit, the CPU's
    serial passes) holds a weight-0 vertex in place. The diagonal is inserted where a row lacks
    it; the buffers are sized at the operator's capacity plus a row each, so no count is read
    back (the matrix's ``nnz`` is the asynchronous ``offsets[-1]``, ``bsr_from_csr``).
    """
    n = operator.offsets.size - 1
    device = operator.offsets.device
    offsets, counts = offsets_buffer(n, device)
    _launch.launch(
        kernel_smoothing.region_operator_counts,
        dim=n,
        inputs=[operator.offsets, operator.columns],
        outputs=[counts],
        device=device,
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    capacity = operator.columns.size + n
    columns = _launch.empty(capacity, dtype=wp.int32, device=device)
    values = _launch.empty(capacity, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_smoothing.region_operator_rows,
        dim=n,
        inputs=[
            operator.offsets,
            operator.columns,
            operator.values,
            *(
                (region, _launch.empty(0, dtype=wp.float32, device=device))
                if region.dtype is wp.bool
                else (_launch.empty(0, dtype=wp.bool, device=device), region)
            ),
            wp.int32(1 if closed_ring else 0),
            offsets,
        ],
        outputs=[columns, values],
        device=device,
    )
    return od.array.bsr_from_csr(n, n, offsets, columns, values)


def _check_region(
    mask: odt.ArrayNd | None, weights: odt.ArrayNd | None, n: int
) -> wp.array[wp.bool] | wp.array[wp.float32] | None:
    """
    Return the region a filter's ``mask`` or ``weights`` names, raising on a malformed one.

    At most one of the two may be given; ``mask`` must be ``wp.bool`` and ``weights``
    ``wp.float32``, each one entry per vertex. ``None`` when neither is given.
    """
    if mask is not None and weights is not None:
        raise ValueError("pass mask or weights, not both")
    for name, values, dtype in (("mask", mask, wp.bool), ("weights", weights, wp.float32)):
        if values is None:
            continue
        if values.dtype is not dtype:
            raise TypeError(f"{name} must be a {dtype.__name__} array, got {values.dtype}")
        if values.ndim != 1 or values.size != n:
            raise ValueError(
                f"{name} must have one entry per vertex, got shape {tuple(values.shape)} for {n} "
                "vertices"
            )
    region = mask if mask is not None else weights
    return cast("wp.array[wp.bool] | wp.array[wp.float32] | None", region)


# A filter's positions on either side of the ``float32`` / ``float64`` seam.
_Positions = wp.array[wp.vec3] | wp.array[wp.vec3d]


class _SerialPasses(NamedTuple):
    """Passes of one ``vec3_passes_serial`` kind through ``operator``, stepping by parity."""

    kind: int
    operator: _Averaging
    coeff_even: float = 0.0
    coeff_odd: float = 0.0


def _vec3_passes(
    vertices: wp.array[wp.vec3],
    passes: int,
    run: Callable[[int, _Positions, _Positions], None],
    *,
    out: wp.array[wp.vec3] | None = None,
    serial: _SerialPasses | None = None,
) -> wp.array[wp.vec3]:
    """
    Run ``passes`` smoothing passes from ``float32`` positions to ``float32`` positions.

    ``run(index, src, dst)`` launches pass ``index`` from ``src`` into ``dst``. The first pass
    reads ``vertices`` itself and the last writes ``out`` (allocated here when omitted); the passes
    between ping-pong two ``float64`` buffers. A pass kernel widens a ``float32`` read and narrows a
    ``float32`` write exactly as a converting copy would, so this is the arithmetic of widening the
    input, running every pass in ``float64`` and narrowing the result, without either copy. Zero
    passes copy ``vertices``.

    ``serial`` names the passes ``run`` launches when they are all one kernel's rows, for the CPU
    device to run at least two of them in one launch (``vec3_passes_serial``).
    """
    device = vertices.device
    n = vertices.size
    if out is None:
        out = _launch.empty(n, dtype=wp.vec3, device=device)
    if passes == 0:
        _launch.copy(out, vertices)
        return out
    scratch = _launch.carve(wp.vec3d, (n,) * min(2, passes - 1), device)
    if serial is not None and passes >= 2 and wp.get_device(device).is_cpu:
        # The CPU device runs a launch's threads one after another: every pass in one launch, the
        # same rotation and rows to the bit.
        operator = serial.operator
        _launch.launch(
            kernel_smoothing.vec3_passes_serial,
            dim=1,
            inputs=[
                operator.offsets,
                operator.columns,
                operator.values,
                vertices,
                serial.kind,
                wp.float64(serial.coeff_even),
                wp.float64(serial.coeff_odd),
                passes,
            ],
            outputs=[scratch[0], scratch[-1], out],
            device=device,
        )
        return out
    src: _Positions = vertices
    for index in range(passes):
        dst: _Positions = out if index == passes - 1 else scratch[index % 2]
        run(index, src, dst)
        src = dst
    return out


def _float32_passes(
    vertices: wp.array[wp.vec3],
    passes: int,
    run: Callable[[wp.array[wp.vec3], wp.array[wp.vec3]], None],
    serial: Callable[[wp.array[wp.vec3], wp.array[wp.vec3]], None] | None = None,
) -> wp.array[wp.vec3]:
    """
    Run ``passes`` (at least one) passes of ``run(src, dst)`` from ``vertices``; return the last.

    The first pass reads ``vertices`` itself, so the input is never copied: the passes ping-pong
    two buffers allocated here, the second only when there is a second pass. On the CPU device
    ``serial(first, second)``, when given, runs every pass in one launch instead, pass ``k``
    writing ``first`` for even ``k`` and ``second`` for odd (the same buffer at one pass).
    """
    scratch = [
        _launch.empty(vertices.size, dtype=wp.vec3, device=vertices.device)
        for _ in range(min(2, passes))
    ]
    if serial is not None and wp.get_device(vertices.device).is_cpu:
        serial(scratch[0], scratch[-1])
        return scratch[(passes - 1) % 2]
    src = vertices
    for index in range(passes):
        dst = scratch[index % 2]
        run(src, dst)
        src = dst
    return src


def _diffuse_pass(
    operator: _Averaging, coeff: wp.float64, src: _Positions, dst: _Positions
) -> None:
    """
    One explicit diffusion pass ``dst = src + coeff * (L src - src)`` through ``operator``.

    The averaging operator is applied and the step taken in the same thread, so no intermediate
    ``L.v`` buffer is written or read back.
    """
    _launch.launch(
        kernel_smoothing.DIFFUSE_VEC3_PASS[src.dtype, dst.dtype],
        dim=src.size,
        inputs=[operator.offsets, operator.columns, operator.values, src, coeff],
        outputs=[dst],
        device=src.device,
    )


def _as_vec3d(vertices: wp.array[wp.vec3]) -> wp.array[wp.vec3d]:
    """Widen a ``wp.vec3`` array to ``wp.vec3d``: the seam where the float64 solves start."""
    return od.array.astype(vertices, wp.vec3d)


def _as_vec3(positions: wp.array[wp.vec3d]) -> wp.array[wp.vec3]:
    """Narrow a ``wp.vec3d`` array back to ``wp.vec3``: the seam where the float64 solves end."""
    return od.array.astype(positions, wp.vec3)
