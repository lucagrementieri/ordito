"""
Changing a mesh's triangulation: subdividing it, coarsening it, and improving its triangle shapes.

Four families, in decreasing order of how much they rearrange:

- **Remeshing.** [`isotropic_remesh`][ordito.remesh.isotropic_remesh] runs the Botsch-Kobbelt
  split / collapse / flip / smooth / reproject loop until every edge is near a target length. It is
  the only entry point here that does all four of the others' jobs at once.
- **Decimation.** [`quadric_decimate`][ordito.remesh.quadric_decimate] collapses edges in
  quadric-error order to a target face count; [`cluster_decimate`][ordito.remesh.cluster_decimate]
  instead welds each voxel of a uniform grid to a single vertex, which is far cheaper and far
  blunter.
- **Edge flipping**, which moves no vertex and changes no vertex count:
  [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] toward the Delaunay criterion,
  [`flip_by_objective`][ordito.remesh.flip_by_objective] toward a triangle-shape or flatness
  objective, and [`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay] toward the *intrinsic*
  Delaunay triangulation, which flips the connectivity a Laplacian sees without touching the
  embedding.
- **Subdivision**, which only ever adds: [`subdivide`][ordito.remesh.subdivide] (one-to-four
  splits), [`subdivide_loop`][ordito.remesh.subdivide_loop] (Loop's approximating scheme),
  [`subdivide_to_size`][ordito.remesh.subdivide_to_size] and
  [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size] (until every edge, or every
  edge of a face region, is under a target length).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, NamedTuple, cast, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    EDGE_BUCKETS_FROM_HALFEDGES,
    MeshPiece,
    bucket_sorted_edge_keys,
    bucket_unique_edges,
    mark_edge_buckets,
    mesh_piece,
    offsets_buffer,
    read_array,
    read_scalar,
    read_values,
    require_nonempty_mesh,
    require_same_device,
    scan_count,
    scatter_normal_sums,
    scoped_capture,
)
from ordito._solid import (
    HalfedgeMesh,
    Solid,
    finish_solid,
    halfedge_mesh_from_solid,
    mesh_from_host,
    mesh_from_solid,
    mesh_to_host,
    positions_box,
    remove_degenerates,
    simplify_topology,
    solid_from_mesh,
    solid_from_positions,
)
from ordito.config import is_deterministic
from ordito.constants import INT32_MAX, INT64_MAX, TOLERANCE_MOLLIFY, UINT64_MAX
from ordito.halfedge import halfedge_twins
from ordito.kernels import adjacency as kernel_adjacency
from ordito.kernels import array as kernel_array
from ordito.kernels import edges as kernel_edges
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import remesh as kernel_remesh
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels import selection as kernel_selection
from ordito.kernels.algorithms import solid as kernel_solid
from ordito.laplacian import mollify_intrinsic

# ``cluster_decimate(method="meshlib")``'s most cells along one axis: a finer ``voxel_size``
# widens the cells along that axis to ``extent / 1024``, as the grid sampling it reproduces caps
# them.
_BOX_FITTED_MAX_CELLS = 1024

# Callback that launches a predicate kernel filling ``out_flip``/``out_quad`` for one flip
# iteration. Supplied by each consumer of ``_flip_interior_edges`` (3D Delone / 2D incircle).
_LaunchCandidates = Callable[
    [
        "wp.array[wp.int32]",  # round state (kernel_remesh.FLIP_ROUND_STATE_SIZE,)
        odt.Array2dInt32,  # adjacency (m, 2)
        odt.Array2dInt32,  # adjacency_edges (m, 2)
        odt.Array2dInt32,  # unshared (m, 2)
        "wp.array[wp.uint64]",  # sorted edge keys of the last build
        "wp.array[wp.uint64]",  # states of the edges flipped since (_FlipTopology.changed_edges)
        "wp.int32",  # that table's mask, -1 while the sorted keys are current
        "wp.uint64",  # key base (n_vertices)
        "wp.array[wp.bool]",  # out_flip (m,)
        odt.Array2dInt32,  # out_quad (m, 4)
        "wp.array[wp.int32]",  # settled rows (_FlipTopology.settled)
        "wp.array[wp.int32] | None",  # scratch for a list of rows (_FlipTopology.listed)
    ],
    None,
]


class _EdgeIncidence(NamedTuple):
    """
    The unique undirected edges of one triangulation, and which faces meet along each of them.

    Everything the collapse passes and the smoothing stage need about edge topology, grouped once:
    ``unique_edges`` comes straight from [`edges_unique`][ordito.edges.edges_unique], and one
    scatter over that call's corner -> unique-edge map fills both ``face_count`` (1 on a boundary
    edge, 2 on an interior one) and ``faces``. The map is carried too, so the pair is a whole
    grouping the next stage over the same faces can take instead of regrouping them.
    """

    unique_edges: odt.Array2dInt32
    """``(m, 2)`` unique undirected vertex pairs, each row min-first."""
    inverse: wp.array[wp.int32]
    """``(3 * n_faces,)`` unique edge of each face corner, ``edges_unique``'s second return."""
    face_count: wp.array[wp.int32]
    """Length ``m`` face-corners per unique edge."""
    faces: odt.Array2dInt32
    """``(m, 2)`` incident face indices, the second column unwritten where ``face_count`` is 1."""
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None
    """
    ``(columns, offsets)`` of the same faces' vertex-face rows, in arrival order, when the topology
    build was asked for (``_edge_incidence(vertices=)``).
    """
    ring: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None
    """``(columns, offsets)`` of each vertex's neighbour row, in arrival order, when asked for."""
    feature_count: wp.array[wp.int32] | None = None
    """
    ``(n_vertices,)`` incident feature-edge counts, with the topology build: a boundary edge or an
    interior edge sharper than the feature angle counts as one, and a vertex with zero is FREE,
    exactly two CREASE (a smooth feature or boundary line) and anything else a frozen CORNER. The
    counts are kept rather than the codes: every reader applies
    ``kernel_remesh.finalize_vertex_codes`` as it loads one, so no pass rewrites the table.
    """


# Backstop on the independent-set rounds per geometry rebuild in ``quadric_decimate``.
#
# One round commits only a fraction of the scored candidates -- each winner locks the closed 1-rings
# of both endpoints, so a hashed-key round takes on the order of ``m / 50`` of them -- and the
# rebuild that follows is much more expensive than another round. So the pass loop runs rounds
# against the same scoring **until one finds nothing new**, which is the real stopping rule; this
# constant only bounds it.
_QUADRIC_ROUNDS = 8

# Live faces below which ``quadric_decimate`` records its pass and replays it. A recording fixes
# every face-, corner- and edge-indexed width, the two sorts' included, and saves only the host's
# share of a pass, so a larger mesh has each pass issued at its live widths, its edges grouped by
# buckets and their tables sized to the counted edges. New/old at ratios 0.5 / 0.1: 0.88 / 0.95 at
# 870 k faces, 0.73 / 0.75 at 28 M; issued at every size, 82 k faces took 1.07 / 1.25.
_DECIMATION_RECORD_BELOW_FACES = 100_000

# An issued pass ranks its candidates by cost from the start where its surplus of faces is no more
# than this share of them, about what one pass removes.
_DECIMATION_SURPLUS_SHARE = 8

# Rounds of ``_flip_interior_edges`` issued before the round is recorded and replayed. A replay
# saves only the host's share of a round, and recording one costs more than issuing it, so a loop
# that reaches its fixpoint within a handful of rounds -- ``isotropic_remesh``'s valence flips, a
# ``flip_to_delaunay`` of a scanned mesh -- is cheapest never recording, and only a long loop on a
# small mesh (``reconstruction.delaunay_triangulation``) repays it.
_FLIP_CAPTURE_FROM_ROUND = 5

# Recorded flip rounds replayed between two readbacks of the commit count, on a loop of fewer than
# ``_FLIP_BATCH_ROWS`` interior edges; a larger one replays one round a read. A round past the
# fixpoint does no work (``kernel_remesh.FLIP_IDLE``), but its launches still start a thread a row:
# about 6 us a round up to 60 k rows, 10 at 600 k and 27 on dragon's 1.3 M, against about 7-12 us
# a readback saves, so only a loop below the gate gains by batching. The
# batch is also capped so that the flips it could commit stay within the changed edges' table's
# budget (``_FlipTopology.flips_left``), which the host checks at each readback.
_FLIP_REPLAYS_PER_READ = 4
_FLIP_BATCH_ROWS = 1 << 18
# From this many interior edges on CUDA, a Delone candidate pass lists the rows ``float32`` cannot
# decide and gives them a launch of their own (``kernel_remesh.list_delone_flip_rows``). Below
# it the second launch costs the 10 us it saves.
_FLIP_LISTED_FROM_ROWS = 1 << 18
# A region flip pass over a mesh of at least this many faces runs on the faces with a corner in
# the region only when they are at most ``1 / _SCOPED_FLIP_MAX_SHARE`` of the mesh
# (``_flip_region``): its rounds then scan the patch's rows, not every row of the mesh, at the
# price of a mark, a compaction, a gather and a scatter of the patch, and of the whole-mesh
# topology the next pass would reuse. Scoped over unscoped, CUDA ``refill_region`` and
# ``subdivide_region_to_size`` over a fifth of the mesh: 1.03-1.09x up to ``sphere_med`` (82 k
# faces), 0.96-0.97x on ``sphere_large`` and ``dragon``, 0.68x on lucy; over all of it 1.02-1.18x.
_SCOPED_FLIP_FROM_FACES = 1 << 18
_SCOPED_FLIP_MAX_SHARE = 2
# From that size too, a region refinement pass with no edge sort held lists the region's edges it
# needs instead of sorting the mesh's (``_listed_long_region_edges``), into a list of one key every
# ``_LISTED_EDGE_FACES`` faces, past which it sorts the mesh after all.
_LISTED_EDGE_FACES = 8

# The claim table's value at an unclaimed vertex (``kernel_remesh.UNCLAIMED_KEY``), for the host's
# reset between ``_collapse_pass`` rounds.
_UNCLAIMED_KEY = 2**63 - 1


@overload
def isotropic_remesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_length: float | wp.array[wp.float32] | None = None,
    iterations: int = 10,
    feature_angle: float = 30.0,
    split: bool = True,
    collapse: bool = True,
    swap: bool = True,
    smooth: bool = True,
    reproject: bool = True,
    max_deviation: float | None = None,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def isotropic_remesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_length: float | wp.array[wp.float32] | None = None,
    iterations: int = 10,
    feature_angle: float = 30.0,
    split: bool = True,
    collapse: bool = True,
    swap: bool = True,
    smooth: bool = True,
    reproject: bool = True,
    max_deviation: float | None = None,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def isotropic_remesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_length: float | wp.array[wp.float32] | None = None,
    iterations: int = 10,
    feature_angle: float = 30.0,
    split: bool = True,
    collapse: bool = True,
    swap: bool = True,
    smooth: bool = True,
    reproject: bool = True,
    max_deviation: float | None = None,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """

    Isotropic explicit remeshing (Botsch-Kobbelt split / collapse / flip / smooth / reproject).

    GPU port of the classic incremental isotropic remesher (PyMeshLab's
    ``meshing_isotropic_explicit_remeshing``, vcglib ``IsotropicRemeshing``): each iteration drives
    all edge lengths toward ``target_length`` by (1) **splitting** every edge longer than
    ``4/3 * target_length`` at its midpoint (crack-free, reusing
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size]); (2) **collapsing** every edge shorter
    than ``4/5 * target_length`` (a parallel set of non-conflicting collapses and a manifold
    link-condition guard); (3) **flipping** interior edges toward the ideal vertex valence (6
    interior, 4 boundary); (4) **tangentially smoothing** free vertices (area-equalizing Laplacian
    projected onto the tangent plane); and (5) **reprojecting** free vertices back onto the original
    surface. Feature and boundary structure is preserved: each vertex is classified FREE / CREASE
    (on a boundary loop or a dihedral crease sharper than ``feature_angle``) / CORNER (feature
    junction or endpoint), corners are frozen, crease vertices only move along their feature, and
    feature edges are never flipped. Passing ``max_deviation`` relaxes that last guarantee on
    purpose — see its own entry below.

    Inputs are cloned and never mutated.


    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer. Whenever a reference
        ``wp.Mesh`` is needed — under ``reproject``, under ``max_deviation``, or with an array
        ``target_length``, any one of which is enough — it aliases ``vertices`` and ``faces``
        rather than copying them; do not mutate them for the duration of the call.
    target_length
        Desired edge length. A **scalar** is the uniform target, defaulting to ``1 %`` of the
        bounding-box diagonal. A ``(n_vertices,)`` ``wp.float32`` array is an **adaptive sizing
        field** over the *input* vertices: every stage then reads its own local target, so the
        result is fine where the field is small and coarse where it is large. This is the general
        form of PyMeshLab's ``adaptive`` flag — rather than deriving the field from curvature
        internally, the caller supplies it, which also covers a painted field, a distance-to-feature
        field, or a field carried from another mesh. Build a curvature-driven one from
        [`ordito.curvature`][ordito.curvature], or an interpolated one from
        [`interpolate_from_points`][ordito.interpolation.interpolate_from_points].
    iterations
        Number of full remeshing passes.
    feature_angle
        Dihedral angle in **degrees** above which an interior edge is treated as a sharp feature
        (protected from flipping and collapsing across).
    split, collapse, swap, smooth, reproject
        Enable/disable each stage of the per-iteration pipeline.
    max_deviation
        Bound on how far the result may move off the input surface, in model units. At the end of
        every iteration each vertex further than this from the input surface is pulled straight back
        toward its own closest point until it is exactly this far, bounding the result's one-sided
        Hausdorff distance to the input. ``None`` (the default) leaves fidelity to ``reproject``
        alone, as before. This is PyMeshLab's ``checksurfdist`` / ``maxsurfdist`` pair as a single
        optional bound. See the Notes for how tightly the bound actually holds.

        **The clamp overrides feature preservation, deliberately, and it is the one thing here
        that does.** It runs over *every* vertex with no regard for its FREE / CREASE / CORNER
        classification, because a crease or a corner is exactly the kind of vertex that drifts and
        that ``reproject`` refuses to touch. So a crease or corner vertex that has strayed past the
        bound is pulled back toward its closest point on the whole input surface, which need not
        lie on its own feature curve. It moves no further than the bound requires, and a vertex
        already inside the band is untouched — but if the feature curves must be honoured exactly,
        leave this ``None``.
    bounds
        The box enclosing ``vertices`` when the caller holds it, typically
        [`Trimesh.bounds`][ordito.mesh.Trimesh.bounds]. Its diagonal scales the default target and
        the closest-point search, so passing it spares the reduction and readback that measure the
        box again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` remeshed vertex positions on ``vertices.device``.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat triangle index buffer.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: the provenance of the remesh's topology. An
        output vertex interpolates the input vertices its splits and collapses formed it from (a
        split midpoint its edge's two, a collapse at an edge's midpoint both endpoints', one that
        keeps a feature vertex in place that vertex), and an output face comes from the input face
        it was split or collapsed from; a flipped face keeps the source of the face whose slot it
        took. Smoothing, reprojection and ``max_deviation`` move vertices without changing where
        they came from, so carrying the input positions through it reproduces the output vertices
        only with ``smooth`` and ``reproject`` off and no ``max_deviation``; otherwise it gives each
        vertex the position the splits and collapses alone would have formed, which a field
        follows the same way.

    Raises
    ------
    ValueError
        If ``target_length`` is non-positive, a sizing field does not have one entry per vertex or
        holds a non-positive value, or ``max_deviation`` is non-positive.
    RuntimeError
        If ``vertices``, ``faces`` and ``target_length`` are not all on one device.

    See Also
    --------
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size]
    [`split_edges`][ordito.remesh.split_edges]
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]

    Notes
    -----
    Hysteresis (split above ``4/3 t``, collapse below ``4/5 t``) keeps split and collapse from
    fighting. The collapse primitive guarantees manifoldness through the link condition but has no
    normal-flip guard in this version, relying on the reprojection step to keep free vertices on the
    original surface.

    An adaptive field is **re-sampled from the input surface** before each stage that reads it, with
    [`transfer_onto_vertices`][ordito.interpolation.transfer_onto_vertices], rather than
    transported through the split / collapse operations. The field is a property of the input
    geometry, so re-sampling keeps it exact under an arbitrary sequence of operations where
    transport would accumulate error; the cost is one closest-point query per vertex per stage.
    Inside a single stage the field *is* transported, because there the correspondence is known
    exactly: a split midpoint takes the mean of the endpoints it splits, and a collapse compacts the
    bands alongside the vertices.

    A **constant** field is not quite the scalar path: the two agree on the face buffer exactly and
    on positions to within float rounding. The gap is float rounding in the threshold alone -- the
    array path forms ``4/3 * t`` per vertex in ``float32`` where the scalar path forms it in Python
    ``float64`` and narrows once. Pass a scalar when the target is uniform; it is also one
    closest-point query per stage cheaper.

    ``max_deviation`` is a **positional bound applied per iteration**, not a per-operation rejection
    test: an individual collapse or flip is never vetoed for moving the surface too far, it is the
    accumulated vertex position that is corrected afterwards. A mesh whose *edges* must never sweep
    past the bound mid-iteration needs the flip stage's own gate as well
    ([`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] takes one).

    How tightly the bound holds is set by ``wp.mesh_query_point_no_sign`` rather than by this
    function. Against that query -- the one the clamp is implemented with -- the result is within
    the bound almost exactly. Against an independent closest-point query, the bound controls
    deviation proportionally, but at a bound near Warp's own query accuracy it becomes approximate
    rather than hard, because the two queries can disagree by a small absolute amount and iterating
    the clamp does not converge further (Warp's answer is a fixed point). Ask for a bound
    comfortably above the scale of a single-precision closest-point query, or scale the model up.

    One limitation worth stating: PyMeshLab's ``selectedonly`` has no equivalent here, and a
    region-restricted refinement is
    [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size] rather than a mode of this
    function.

    Examples
    --------
    Remeshing a sphere toward edges of length 0.2 keeps it closed and lands its mean edge length
    near the target:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    new_vertices, new_faces = od.remesh.isotropic_remesh(vertices, faces, target_length=0.2)
    print(od.validation.is_watertight(new_vertices, new_faces))  # True
    print(abs(od.edges.mean_edge_length(new_vertices, new_faces) - 0.2) < 0.05)  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, target_length=target_length)
    n_faces = faces.size // 3
    device = vertices.device
    n_vertices = vertices.size
    if n_faces == 0 or iterations <= 0:
        if return_provenance:
            return (
                _launch.clone(vertices),
                _launch.clone(faces),
                od.interpolation.Provenance.identity(n_vertices, n_faces, device),
            )
        return _launch.clone(vertices), _launch.clone(faces)
    # The working buffers start as the caller's own: every stage but the flip pass returns fresh
    # buffers rather than writing its input, so a copy is taken only before that in-place pass and
    # on return, for whichever buffer no stage replaced.
    current_vertices = vertices
    current_faces = faces

    diag = (
        od.bounds.enclosing_diagonal(vertices)
        if bounds is None
        else od.bounds.box_diagonal(*bounds)
    )
    sizing_input: wp.array[wp.float32] | None = None
    if target_length is None or isinstance(target_length, int | float):
        target = float(target_length) if target_length is not None else 0.01 * diag
        if target <= 0.0:
            raise ValueError(f"isotropic_remesh requires target_length > 0, got {target}.")
    else:
        field = target_length
        if field.size != n_vertices:
            raise ValueError(
                f"isotropic_remesh requires one target_length per vertex ({n_vertices}), "
                f"got {field.size}."
            )
        # One readback, on a buffer the caller just built: a non-positive entry makes the split
        # stage diverge (every edge over-long), so it is worth catching here rather than at
        # ``max_iter``.
        #
        # Two reductions over one buffer, and merging them into a single min-and-sum kernel is
        # declined: this runs once per call on the optional sizing-field path, against a call that
        # issues hundreds of launches per iteration, so the pair is well under a percent of it and
        # a new reduction kernel would exist for one site.
        smallest = float(od.reduce.min(field))
        if smallest <= 0.0:
            raise ValueError(
                f"isotropic_remesh requires a positive target_length everywhere, got {smallest}."
            )
        target = float(od.reduce.mean(field))
        sizing_input = field
    if max_deviation is not None and max_deviation <= 0.0:
        raise ValueError(f"isotropic_remesh requires max_deviation > 0, got {max_deviation}.")
    feature = wp.float32(math.radians(feature_angle))

    # Original surface, built once, for reprojecting free vertices and for the deviation bound
    # (never a 0-triangle mesh).
    original_mesh = None
    if reproject or max_deviation is not None or sizing_input is not None:
        require_nonempty_mesh(faces, "isotropic_remesh")
        # The mesh aliases the caller's buffers and is discarded here, so it needs no copy: the
        # loop below rebinds ``current_vertices`` / ``current_faces`` and never writes ``vertices``.
        original_mesh = wp.Mesh(points=vertices, indices=faces)
    query_radius = max(diag, 1.0)
    clamp_kernel = None
    if max_deviation is not None:
        # Hoisted out of the loop: the generated kernel is cached, but the per-call Python is not.
        clamp_kernel = cast(
            "wp.Kernel",
            wp.map(
                kernel_remesh.clamp_to_surface_band,
                current_vertices,
                wp.uint64(0),
                wp.float32(0.0),
                wp.float32(0.0),
                out=_launch.empty_like(current_vertices),
                return_kernel=True,
            ),
        )

    # The edge grouping of ``current_faces`` as the last iteration left them, which the next split
    # stage takes rather than regrouping: smoothing, reprojection and the clamp move vertices only.
    carried: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None
    # The topology steps' provenance, each split stage's and each committed collapse pass's, in
    # order; flips and the vertex motion change no source.
    steps: list[od.interpolation.Provenance] | None = [] if return_provenance else None
    for _ in range(iterations):
        # The sizing field is re-sampled from the *input* surface immediately before each stage that
        # reads it, because the stage before it changed the vertex set. Two closest-point passes per
        # iteration is the price of keeping the field exact; see this function's Notes.
        if split:
            # Only the *high* band gates a split, and with no sizing field it is one constant at
            # every vertex -- which ``subdivide_to_size`` takes as a scalar. So the uniform path
            # builds neither the two per-vertex band buffers nor the ``low`` band that only the
            # collapse stage below reads.
            split_limit: float | wp.array[wp.float32] = 4.0 / 3.0 * target
            if sizing_input is not None:
                split_limit = _length_bands(
                    _sizing_at(
                        current_vertices, vertices, faces, sizing_input, query_radius, original_mesh
                    ),
                    target,
                    current_vertices.size,
                    device,
                )[1]
            split_passes: list[od.interpolation.Provenance] | None = None if steps is None else []
            stage_vertices, stage_faces = current_vertices.size, current_faces.size // 3
            current_vertices, current_faces, index, grouping = _subdivide_to_size(
                current_vertices,
                current_faces,
                split_limit,
                max_iter=20,
                index=steps is not None,
                copy=False,
                grouping=carried,
                passes=split_passes,
            )
            if steps is not None and split_passes:
                steps.append(
                    _chained_provenance(
                        split_passes, stage_vertices, stage_faces, device, face_index=index
                    )
                )
        else:
            grouping = carried
        # The edge grouping of ``current_faces`` whenever a stage leaves one behind, so the next
        # stage that classifies the same faces need not regroup them. A grouping the smoothing
        # stage will read carries the whole topology it reads -- the feature counts, the
        # vertex-face rows and, for the deterministic ring, the neighbour rows -- from one build.
        smooth_ring = smooth and is_deterministic()
        topology_vertices = current_vertices if smooth or reproject else None
        incidence: _EdgeIncidence | None = None
        if collapse:
            low, high = _length_bands(
                _sizing_at(
                    current_vertices, vertices, faces, sizing_input, query_radius, original_mesh
                ),
                target,
                current_vertices.size,
                device,
            )
            current_vertices, current_faces, incidence, _low = _collapse_pass(
                current_vertices, current_faces, low, high, feature, grouping=grouping, passes=steps
            )
        elif grouping is not None:
            incidence = _edge_incidence(
                current_faces,
                current_vertices.size,
                grouping,
                vertices=topology_vertices,
                feature=feature,
                ring=smooth_ring,
            )
        if current_faces.size == 0:
            break
        if swap:
            if current_faces is faces:
                current_faces = _launch.clone(faces)
            flips, topology = _valence_flip_pass(current_vertices, current_faces, feature)
            if flips and not (smooth or reproject):
                # A flip rewrote the faces in place, so the grouping is stale; the flip loop's own
                # key sort regroups them without re-packing every corner's key.
                incidence = _edge_incidence(
                    current_faces, current_vertices.size, topology.edges_unique()
                )
            elif flips:
                # The same regroup, with the topology counted in its emit; a large mesh's edges are
                # grouped anew, by their buckets.
                by_buckets = _groups_by_buckets(current_faces)
                incidence = _edge_incidence(
                    current_faces,
                    current_vertices.size,
                    vertices=current_vertices,
                    feature=feature,
                    ring=smooth_ring,
                    keys=None
                    if by_buckets
                    else (*topology.sorted_corner_keys(), current_vertices.size),
                    presorted=not by_buckets,
                )
        # The deviation bound runs inside the smoothing launch whenever there is one.
        clamped = False
        if smooth or reproject:
            # One topology build serves both the classification and the smoothing ring: the two read
            # the same faces, and the smooth step would otherwise hash and sort them a second time.
            # A collapse pass that stopped hands over its own last build, whose feature counts are
            # these vertices' (it committed nothing).
            if incidence is None or incidence.feature_count is None:
                incidence = _edge_incidence(
                    current_faces,
                    current_vertices.size,
                    vertices=current_vertices,
                    feature=feature,
                    ring=smooth_ring,
                )
            feature_count = incidence.feature_count
            assert feature_count is not None
            # Reprojection reads each vertex where the smoothing wrote it, so with both on it runs
            # inside the smoothing launch.
            reproject_mesh = original_mesh if reproject else None
            if smooth:
                current_vertices = _smooth_pass(
                    current_vertices,
                    current_faces,
                    feature_count,
                    incidence.unique_edges,
                    vertex_faces=incidence.vertex_faces,
                    ring=incidence.ring,
                    reproject_onto=reproject_mesh,
                    max_dist=query_radius,
                    clamp_onto=original_mesh if max_deviation is not None else None,
                    max_deviation=0.0 if max_deviation is None else max_deviation,
                )
                clamped = max_deviation is not None
            elif reproject_mesh is not None:
                current_vertices = _reproject_pass(
                    current_vertices, feature_count, reproject_mesh, query_radius
                )
        if (
            not clamped
            and clamp_kernel is not None
            and original_mesh is not None
            and max_deviation is not None
        ):
            bounded = _launch.empty_like(current_vertices)
            _launch.launch(
                clamp_kernel,
                dim=current_vertices.size,
                inputs=[
                    current_vertices,
                    wp.uint64(original_mesh.id),
                    wp.float32(max_deviation),
                    wp.float32(query_radius),
                ],
                outputs=[bounded],
                device=device,
            )
            current_vertices = bounded
        carried = None if incidence is None else (incidence.unique_edges, incidence.inverse)

    if current_vertices is vertices:
        current_vertices = _launch.clone(vertices)
    if current_faces is faces:
        current_faces = _launch.clone(faces)
    if steps is None:
        return current_vertices, current_faces
    return (
        current_vertices,
        current_faces,
        _chained_provenance(steps, n_vertices, n_faces, device),
    )


def _sizing_at(
    positions: wp.array[wp.vec3],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    sizing_input: wp.array[wp.float32] | None,
    query_radius: float,
    mesh: wp.Mesh | None,
) -> wp.array[wp.float32] | None:
    """
    Sample the input mesh's sizing field at ``positions``, via their closest points on that surface.

    ``None`` in, ``None`` out, so the uniform-target path costs nothing and the caller needs no
    branch of its own. ``mesh`` is the input surface's BVH, built once by the caller (it always is
    when a sizing field is given), so no sample rebuilds it.
    """
    if sizing_input is None:
        return None
    return od.interpolation.transfer_onto_vertices(
        vertices, faces, sizing_input, positions, max_dist=query_radius, mesh=mesh
    )[0]


def _length_bands(
    sizing: wp.array[wp.float32] | None, target: float, n_vertices: int, device: wp.DeviceLike
) -> tuple[float | wp.array[wp.float32], float | wp.array[wp.float32]]:
    """
    Collapse-below and split-above length bands, from a sizing field or a uniform target.

    The Botsch-Kobbelt hysteresis (``4/5 t`` and ``4/3 t``) is applied per vertex against a sizing
    field. A uniform target returns the two bands as scalars, which the collapse kernel reads in
    place of the per-vertex tables, so no constant field is allocated, filled or compacted.
    """
    if sizing is None:
        return 4.0 / 5.0 * target, 4.0 / 3.0 * target
    low = _launch.empty(n_vertices, dtype=wp.float32, device=device)
    high = _launch.empty(n_vertices, dtype=wp.float32, device=device)
    # One map, two outputs: both bands are one scale of the same entry, so a second pass would
    # only re-read the sizing field to multiply it by the other constant.
    _launch.map(kernel_remesh.hysteresis_bands, sizing, out=[low, high])
    return low, high


def _edge_incidence(
    faces: wp.array[wp.int32],
    n_vertices: int,
    grouping: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None,
    *,
    vertices: wp.array[wp.vec3] | None = None,
    feature: wp.float32 | None = None,
    ring: bool = False,
    keys: tuple[wp.array[wp.uint64], wp.array[wp.int32], int] | None = None,
    presorted: bool = False,
) -> _EdgeIncidence:
    """
    Group a triangulation's edge rows once, into unique edges and their incident faces.

    The face table costs one scatter over the corners on top of the ``edges_unique`` the collapse
    passes run anyway -- and it replaces the ``scatter.count_occurrences`` launch they used to make
    for the count alone, so it is very nearly free. ``grouping``, when given, is ``edges_unique``'s
    ``(unique_edges, inverse)`` for ``faces``, already in hand from the stage that produced them.

    ``vertices`` asks for the whole topology a collapse or smoothing pass reads, in the same count
    launch, one scan and one fill (``kernels/remesh.count_edge_topology``): the vertex-face rows,
    the neighbour rows with ``ring``, and with ``feature`` too the incident feature-edge counts
    (``_EdgeIncidence.feature_count``). One launch over the grouping answers what
    ``boundary.boundary_edges`` plus ``adjacency.face_adjacency`` would answer by hashing, sorting
    and grouping the same ``3 * n_faces`` edge rows again. Without a ``grouping`` it groups the
    faces itself, by ``edges_unique``'s one radix sort of the corner keys, and the count rides in
    that grouping's emit (``kernels/remesh.emit_edge_topology``): the same rows, corner map and
    tables. ``keys``, ``(keys, order, base)``, are that sort's double-width buffers already holding
    every corner's key packed against ``base`` (at least ``n_vertices``) and the identity payload,
    with ``presorted`` already sorted (``_FlipTopology.sorted_corner_keys``).
    """
    device = faces.device
    n_faces = faces.size // 3
    if vertices is None or n_faces == 0:
        unique_edges, inverse = (
            grouping if grouping is not None else _edges_unique(faces, n_vertices)
        )
        m = int(unique_edges.shape[0])
        edge_faces = odt.as_array2d(odt.empty_2d((m, 2), wp.int32, device=device), wp.int32)
        face_count = _launch.zeros(m, dtype=wp.int32, device=device)
        if m > 0:
            _launch.launch(
                kernel_scatter.scatter_edge_incidence,
                dim=inverse.size,
                inputs=[inverse, face_count, edge_faces],
                device=device,
            )
        return _EdgeIncidence(unique_edges, inverse, face_count, edge_faces)
    n = 3 * n_faces
    sort_buffers = None
    if grouping is None and keys is None and _groups_by_buckets(faces):
        grouping = _edges_unique(faces, n_vertices)
    if grouping is not None:
        m = int(grouping[0].shape[0])
    else:
        key_buffer, order, _ranks, m = _sorted_corner_edges(
            faces, n_vertices, keys, presorted=presorted
        )
        sort_buffers = (key_buffer, order)
    # One zeroed buffer: the two CSRs' counts, the edge face counts and the feature counts.
    n_features = 0 if feature is None else n_vertices
    counts, face_count, feature_view = _split_buffer(
        _launch.zeros(2 * n_vertices + m + n_features, dtype=wp.int32, device=device),
        2 * n_vertices,
        m,
        n_features,
    )
    feature_count = feature_view if feature is not None else None
    # And one unfilled one: the edge face table, the two CSRs' offsets and their columns, then the
    # unique edges and corner map of a grouping built here.
    n_columns = (2 * m if ring else 0) + n
    built = grouping is None
    widths = [2 * m, 2 * n_vertices + 1, n_columns, 2 * m if built else 0, n if built else 0]
    edge_rows, offsets, columns, unique_rows, inverse_view = _split_buffer(
        _launch.empty(sum(widths), dtype=wp.int32, device=device), *widths
    )
    edge_faces = odt.as_array2d(edge_rows.reshape((m, 2)), wp.int32)
    ring_flag = wp.int32(1 if ring else 0)
    if grouping is not None:
        unique_edges, inverse = grouping
        _launch.launch(
            kernel_remesh.count_edge_topology,
            dim=inverse.size,
            inputs=[inverse, faces, unique_edges, ring_flag],
            outputs=[face_count, edge_faces, counts, offsets],
            device=device,
        )
    else:
        assert sort_buffers is not None
        key_buffer, order = sort_buffers
        unique_edges = odt.as_array2d(unique_rows.reshape((m, 2)), wp.int32)
        # The run ranks ``_sorted_corner_edges`` scanned in the payload's upper half.
        inverse = inverse_view
        _launch.launch(
            kernel_remesh.emit_edge_topology,
            dim=n,
            inputs=[faces, key_buffer, order, _launch.view(order, n, 2 * n), ring_flag, None],
            outputs=[unique_edges, inverse, face_count, edge_faces, counts, offsets, None],
            device=device,
        )
    # Deliberately no readback: both totals (``2 m`` and ``3 n_faces``) are known on the host.
    _launch.array_scan(counts, out_array=odt.as_dense(offsets[1:]), inclusive=True)
    _launch.launch(
        kernel_remesh.fill_edge_topology,
        dim=max(m, n_faces),
        inputs=[
            vertices,
            faces,
            unique_edges,
            face_count,
            edge_faces,
            offsets,
            wp.float32(0.0) if feature is None else feature,
            ring_flag,
            None,
            counts,
        ],
        outputs=[columns, feature_count],
        device=device,
    )
    return _EdgeIncidence(
        unique_edges,
        inverse,
        face_count,
        edge_faces,
        (columns, odt.as_dense(offsets[n_vertices:])),
        (columns, odt.as_dense(offsets[: n_vertices + 1])) if ring else None,
        feature_count,
    )


def _collapse_pass(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    low: float | wp.array[wp.float32],
    high: float | wp.array[wp.float32],
    feature: wp.float32,
    max_passes: int = 5,
    grouping: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None,
    degeneracy: wp.vec3 | None = None,
    rounds: int = 1,
    passes: list[od.interpolation.Provenance] | None = None,
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], _EdgeIncidence | None, wp.array[wp.float32] | None
]:
    """
    Collapse short edges as a conflict-free independent set; returns compacted (vertices, faces).

    ``low`` and ``high`` are the length bands: scalars for a uniform target, or per-vertex tables
    against a sizing field, which are compacted alongside the vertices at the end of each pass
    rather than re-sampled, keeping the whole loop free of closest-point queries.

    ``degeneracy``, ``(tiny_edge_length, max_length, critical_aspect_ratio)``, replaces the bands
    as the selection (``kernel_remesh.collapse_candidates``): every edge of the region no longer
    than ``max_length`` (or ``tiny_edge_length``) is a candidate, collapsed into one endpoint.
    ``low`` is then the region instead of a band -- per vertex, positive inside, ``0.0`` for
    everywhere -- so the same compaction carries it, and ``high`` is not read.

    The third return is the edge grouping of the returned faces when the loop has one in hand --
    it stopped on a pass that committed nothing, so the faces it grouped are the ones it returns --
    and ``None`` otherwise, so the next stage can classify the same faces without regrouping them.
    ``grouping`` is ``edges_unique``'s ``(unique_edges, inverse)`` of ``faces`` on entry, when the
    caller has it: the first pass takes it instead of grouping the faces, and its edge count sizes
    the loop's per-edge buffers, which ``3 * n_faces`` bounds otherwise. The fourth is ``low``'s
    table compacted onto the returned vertices (``None`` for a scalar). A loop whose first pass
    commits nothing returns its inputs themselves; otherwise every return is a view of the loop's
    own buffers.

    ``rounds`` is the count of independent sets committed per topology rebuild: a rebuild is most
    of a pass, so a caller whose passes commit few collapses each trades it for cheap rounds.
    ``passes``, when a list, receives each committed pass's provenance, from its input to its
    output (``_collapse_provenance``); one round a pass is what it reads correctly.
    """
    n_faces = faces.size // 3
    if n_faces == 0 or max_passes <= 0:
        return vertices, faces, None, low if isinstance(low, wp.array) else None
    buffers = _collapse_buffers(
        vertices, faces, low, high, feature, grouping, degeneracy=degeneracy, rounds=rounds
    )
    return _run_collapse_passes(buffers, max_passes, passes)


class _CollapseBuffers(NamedTuple):
    """
    The whole working set of [`_collapse_pass`][ordito.remesh._collapse_pass], allocated once.

    A collapse never adds a face, a vertex or a unique edge, so the loop's entry sizes bound every
    pass, and every buffer a pass touches is allocated by
    [`_collapse_buffers`][ordito.remesh._collapse_buffers] at that width: a pass allocates
    nothing, and its one readback carries the stop decision and the next pass's sizes. The live
    sizes are kept in ``state`` on the device too (``kernels/remesh.py``'s ``COLLAPSE_PASS_*``
    slots), where each kernel stops: the pass's own edge count is never read back to size what
    follows, its launches taking the pass before's as a bound.

    The mesh moves between two sets of buffers, each pass compacting out of one into the other,
    starting from the caller's own arrays: a pass that committed nothing leaves its input as the
    loop's result, and the compaction it ran into the other set is simply not taken. The first
    pass groups the faces by the caller's grouping when there is one
    (``kernel_remesh.count_edge_topology``), and every other by the corner sort, whose keys the
    pass before wrote as it compacted the faces (``kernel_remesh.emit_edge_topology``). On a CUDA
    device the edges' buckets group them instead, with no keys
    (``kernel_remesh.emit_bucketed_edge_topology``).

    A pass is that topology build with ``_edge_incidence``'s scan and fill, the candidate, claim
    and commit launches, and a compaction: one marking launch, one scan over the face flags and
    the target marks together, and one launch that moves faces and targets, writes the next pass's
    sort keys and publishes both counts.

    Attributes
    ----------
    state : wp.array[wp.int32]
        ``[n_edges, n_vertices, n_faces, commits, unfit]``: the pass's unique-edge count, the live
        sizes (the next pass's, once the pass has run), the pass's commit count and whether its
        edge buckets would not do. The one array the host reads.
    """

    device: wp.Device
    feature: wp.float32
    rounds: int
    grouping: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None
    # The loop's entry sizes, which bound every pass.
    n_faces: int
    n_vertices: int
    n_edges: int
    key_base: wp.uint64
    key_bits: int
    low_uniform: wp.float32
    high_uniform: wp.float32
    select: wp.int32
    degeneracy: wp.vec3
    state: wp.array[wp.int32]
    totals: wp.array[wp.int32]
    commits: wp.array[wp.int32]
    zeroed: wp.array[wp.int32]
    counts: wp.array[wp.int32]
    face_count: wp.array[wp.int32]
    feature_count: wp.array[wp.int32]
    locked: wp.array[wp.int32] | None
    mark_tail: wp.array[wp.int32]
    face_scan: wp.array[wp.int32]
    target_scan: wp.array[wp.int32]
    inverse: wp.array[wp.int32]
    order: wp.array[wp.int32]
    unique_rows: wp.array[wp.int32]
    edge_rows: wp.array[wp.int32]
    offsets: wp.array[wp.int32]
    columns: wp.array[wp.int32]
    survivor: wp.array[wp.int32]
    removed: wp.array[wp.int32]
    remap: wp.array[wp.int32]
    unique_edges: odt.Array2dInt32
    edge_faces: odt.Array2dInt32
    ranks: wp.array[wp.int32]
    # ``_common.mark_edge_buckets``' tables; ``buckets`` is empty where the corner sort groups the
    # edges: on the CPU, and from the first pass whose buckets would not do.
    buckets: wp.array[wp.vec2i]
    ends: wp.array[wp.int32]
    bucket_edges: wp.array[wp.int32]
    findings: wp.array[wp.int32]
    offset_tail: wp.array[wp.int32]
    ring_offsets: wp.array[wp.int32]
    face_offsets: wp.array[wp.int32]
    positions: wp.array[wp.vec3]
    target_pos: wp.array[wp.vec3]
    keys: wp.array[wp.uint64]
    claim: wp.array[wp.int64]
    meshes: tuple[_CollapseMesh, _CollapseMesh, _CollapseMesh]


def _collapse_buffers(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    low: float | wp.array[wp.float32],
    high: float | wp.array[wp.float32],
    feature: wp.float32,
    grouping: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None,
    *,
    degeneracy: wp.vec3 | None,
    rounds: int,
) -> _CollapseBuffers:
    """Allocate ``_collapse_pass``'s working set at the loop's entry sizes and seed the counts."""
    device = cast("wp.Device", faces.device)
    f_cap = faces.size // 3
    v_cap = vertices.size
    e_cap = 3 * f_cap if grouping is None else int(grouping[0].shape[0])
    n = 3 * f_cap
    # Allocated holding its seed: a grouping in hand gives the first pass its edge count, which
    # the corner sort's emit publishes otherwise.
    state = _launch.array(
        [0 if grouping is None else e_cap, v_cap, f_cap, 0, 0], dtype=wp.int32, device=device
    )
    totals = _launch.view(
        state, int(kernel_remesh.COLLAPSE_PASS_VERTICES), int(kernel_remesh.COLLAPSE_PASS_FACES) + 1
    )
    commits = _launch.view(
        state,
        int(kernel_remesh.COLLAPSE_PASS_COMMITS),
        int(kernel_remesh.COLLAPSE_PASS_COMMITS) + 1,
    )

    # Every table a pass counts or marks into, zeroed together at the start of each pass: the
    # two CSRs' counts, the edge face counts, the feature counts, the compaction's marks behind
    # their leading zero, the round locks, and the edge buckets' ends, first edges and findings,
    # where the edges are grouped by them.
    bucketed = not device.is_cpu
    zeroed_widths = [2 * v_cap, e_cap, v_cap, 1 + f_cap + v_cap, v_cap if rounds > 1 else 0]
    zeroed_widths += [v_cap + 1, v_cap + 1, 2] if bucketed else [0, 0, 0]
    zeroed = _launch.zeros(sum(zeroed_widths), dtype=wp.int32, device=device)
    (counts, face_count, feature_count, marks, locked, ends, bucket_edges, findings) = (
        _split_buffer(zeroed, *zeroed_widths)
    )
    # Every unfilled ``int32`` table: the two face buffers, the corner map, the sort's
    # double-width payload (whose upper half holds the run ranks; none of it with the buckets), the
    # unique edges and their faces, the two CSRs' offsets and columns, each edge's survivor and
    # removed endpoint, and the vertex remap.
    int_widths = [n, n, n, 0 if bucketed else 2 * n, 2 * e_cap, 2 * e_cap, 2 * v_cap + 1]
    int_widths += [2 * e_cap + n, e_cap, e_cap, v_cap]
    (
        faces_b,
        faces_c,
        inverse,
        order,
        unique_rows,
        edge_rows,
        offsets,
        columns,
        survivor,
        removed,
        remap,
    ) = _split_buffer(_launch.empty(sum(int_widths), dtype=wp.int32, device=device), *int_widths)
    # The two position buffers, the working positions the commits move, and each edge's target
    # position.
    vertices_b, vertices_c, positions, target_pos = _split_buffer(
        _launch.empty(3 * v_cap + e_cap, dtype=wp.vec3, device=device), v_cap, v_cap, v_cap, e_cap
    )
    # The edge buckets, or the sort's keys.
    buckets = _launch.empty(n if bucketed else 0, dtype=wp.vec2i, device=device)
    keys = _launch.empty(0 if bucketed else 2 * n, dtype=wp.uint64, device=device)
    # Seeded by ``collapse_candidates`` every pass: unclaimed keys (64-bit, because the lock key
    # is -- see ``kernel_remesh.scramble_index`` for why it has to be injective).
    claim = _launch.empty(v_cap, dtype=wp.int64, device=device)
    # Two buffers for each band that is a per-vertex table.
    tables = [band if isinstance(band, wp.array) else None for band in (low, high)]
    band_store = _launch.empty(
        2 * v_cap * sum(table is not None for table in tables), dtype=wp.float32, device=device
    )
    bands: list[list[wp.array[wp.float32] | None]] = [[], []]
    start = 0
    for table in tables:
        for side in bands:
            side.append(None if table is None else _launch.view(band_store, start, start + v_cap))
            start += 0 if table is None else v_cap
    return _CollapseBuffers(
        device=device,
        feature=feature,
        rounds=rounds,
        grouping=grouping,
        n_faces=f_cap,
        n_vertices=v_cap,
        n_edges=e_cap,
        # The corner keys pack an edge as ``min + max * v_cap``, so the sort need only order the
        # bits below ``v_cap ** 2``.
        key_base=wp.uint64(v_cap),
        key_bits=_launch.key_bits(v_cap * v_cap),
        # A uniform band reaches the kernels as its scalar and a null table, which they read in
        # place of the per-vertex one.
        low_uniform=wp.float32(0.0 if isinstance(low, wp.array) else low),
        high_uniform=wp.float32(0.0 if isinstance(high, wp.array) else high),
        select=(
            kernel_remesh.COLLAPSE_SELECT_LENGTH
            if degeneracy is None
            else kernel_remesh.COLLAPSE_SELECT_DEGENERATE
        ),
        degeneracy=wp.vec3() if degeneracy is None else degeneracy,
        state=state,
        totals=totals,
        commits=commits,
        zeroed=zeroed,
        counts=counts,
        face_count=face_count,
        feature_count=feature_count,
        locked=locked if rounds > 1 else None,
        # Behind the marks' leading zero: the face flags, then the target marks, so one inclusive
        # scan of the tail makes each half an exclusive scan ending in its running total.
        mark_tail=_launch.view(marks, 1, marks.size),
        face_scan=_launch.view(marks, 0, f_cap + 1),
        target_scan=_launch.view(marks, f_cap, marks.size),
        inverse=inverse,
        order=order,
        unique_rows=unique_rows,
        edge_rows=edge_rows,
        offsets=offsets,
        columns=columns,
        survivor=survivor,
        removed=removed,
        remap=remap,
        unique_edges=odt.as_array2d(unique_rows.reshape((e_cap, 2)), wp.int32),
        edge_faces=odt.as_array2d(edge_rows.reshape((e_cap, 2)), wp.int32),
        ranks=order if bucketed else _launch.view(order, n, 2 * n),
        buckets=buckets,
        ends=ends,
        bucket_edges=bucket_edges,
        findings=findings,
        offset_tail=_launch.view(offsets, 1, 2 * v_cap + 1),
        ring_offsets=_launch.view(offsets, 0, v_cap + 1),
        face_offsets=_launch.view(offsets, v_cap, 2 * v_cap + 1),
        positions=positions,
        target_pos=target_pos,
        keys=keys,
        claim=claim,
        meshes=(
            _CollapseMesh(faces, vertices, tables[0], tables[1]),
            _CollapseMesh(faces_b, vertices_b, bands[0][0], bands[0][1]),
            _CollapseMesh(faces_c, vertices_c, bands[1][0], bands[1][1]),
        ),
    )


def _run_collapse_passes(
    buffers: _CollapseBuffers,
    max_passes: int,
    passes: list[od.interpolation.Provenance] | None = None,
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], _EdgeIncidence | None, wp.array[wp.float32] | None
]:
    """
    Run up to ``max_passes`` passes over ``buffers``, stopping after one that commits nothing.

    Returns ``_collapse_pass``'s four values; ``passes`` is ``_collapse_pass``'s.
    """
    meshes = buffers.meshes
    source, n_vertices, n_faces = 0, buffers.n_vertices, buffers.n_faces
    # A pass adds no edge, so each one's count bounds the next's.
    incidence, edge_bound = None, buffers.n_edges
    keys_written = False
    for pass_index in range(max_passes):
        target = 2 if source == 1 else 1
        sizes = (n_vertices, edge_bound, n_faces)
        mesh, out = meshes[source], meshes[target]
        issued = _issue_collapse_pass(buffers, pass_index, mesh, out, sizes, keys_written)
        # The stop decision and the next pass's sizes, in one copy.
        values = read_values(buffers.state, 0, 5) if issued else None
        if values is None or values[4]:
            # The edge buckets would not do: the same pass over, by the corner sort from here on.
            buffers = _sorting_collapse_buffers(buffers)
            # The pass that ran over no edges left its own sizes.
            live = [edge_bound, n_vertices, n_faces, 0, 0]
            wp.copy(buffers.state, _launch.array(live, dtype=wp.int32, device=buffers.device))
            _issue_collapse_pass(buffers, pass_index, mesh, out, sizes, keys_written)
            values = read_values(buffers.state, 0, 5)
        n_edges, kept, surviving, commits = (int(value) for value in values[:4])
        keys_written = buffers.buckets.size == 0
        edge_bound = n_edges
        if commits == 0:
            # The pass's input is the result, and the topology it built is the result's, cut to the
            # live sizes it was built for.
            v_cap = buffers.n_vertices
            unique_edges, inverse = _collapse_topology(buffers, pass_index)
            if unique_edges is buffers.unique_edges:
                unique_edges = odt.as_array2d(
                    _launch.view(buffers.unique_rows, 0, 2 * n_edges).reshape((n_edges, 2)),
                    wp.int32,
                )
                inverse = _launch.view(inverse, 0, 3 * n_faces)
            incidence = _EdgeIncidence(
                unique_edges,
                inverse,
                _launch.view(buffers.face_count, 0, n_edges),
                odt.as_array2d(
                    _launch.view(buffers.edge_rows, 0, 2 * n_edges).reshape((n_edges, 2)), wp.int32
                ),
                (buffers.columns, _launch.view(buffers.offsets, v_cap, v_cap + n_vertices + 1)),
                (buffers.columns, _launch.view(buffers.offsets, 0, n_vertices + 1)),
                _launch.view(buffers.feature_count, 0, n_vertices),
            )
            break
        if passes is not None:
            # Read before the next pass reseeds the collapse map and the working positions.
            passes.append(
                _collapse_provenance(buffers, meshes[source], n_vertices, n_faces, kept, surviving)
            )
        source, n_vertices, n_faces = target, kept, surviving
        if n_faces == 0:
            break
    mesh = meshes[source]
    if source == 0:
        return mesh.vertices, mesh.faces, incidence, mesh.low
    return (
        _live_prefix(mesh.vertices, n_vertices),
        _live_prefix(mesh.faces, 3 * n_faces),
        incidence,
        None if mesh.low is None else _live_prefix(mesh.low, n_vertices),
    )


def _issue_collapse_pass(
    buffers: _CollapseBuffers,
    pass_index: int,
    mesh: _CollapseMesh,
    out: _CollapseMesh,
    sizes: tuple[int, int, int],
    keys_written: bool,
) -> bool:
    """
    Issue every launch of one pass over ``buffers``, from ``mesh`` into ``out``.

    ``sizes`` are ``mesh``'s vertices, a bound on its edges and its faces, where the launches and
    the corner sort stop. ``keys_written`` says the pass before left the sort's keys.

    Returns ``False``, the pass not issued, where the edge buckets are known not to do. Where they
    turn out not to on the device, the pass runs over no edges and says so in ``buffers.state``.
    """
    device = buffers.device
    n_vertices, edge_bound, n_faces = sizes
    bucketed = buffers.buckets.size > 0
    n = 3 * n_faces
    ring = wp.int32(1)
    unique_edges, _inverse = _collapse_topology(buffers, pass_index)
    _launch.zero_(buffers.zeroed)
    if device.is_cpu:
        _issue_collapse_pass_serial(buffers, pass_index, mesh, out, unique_edges, n)
        return True
    if pass_index == 0 and buffers.grouping is not None:
        _launch.launch(
            kernel_remesh.count_edge_topology,
            dim=n,
            inputs=[buffers.grouping[1], mesh.faces, unique_edges, ring],
            outputs=[buffers.face_count, buffers.edge_faces, buffers.counts, buffers.offsets],
            device=device,
        )
    elif bucketed:
        faces = _live_prefix(mesh.faces, n)
        ends = _launch.view(buffers.ends, 0, n_vertices + 1)
        edges = _launch.view(buffers.bucket_edges, 0, n_vertices + 1)
        if not mark_edge_buckets(faces, n_vertices, ends, buffers.findings, buffers.buckets, edges):
            return False
        _launch.launch(
            kernel_remesh.emit_bucketed_edge_topology,
            dim=n,
            inputs=[faces, ends, buffers.buckets, edges, buffers.findings, ring],
            outputs=[
                buffers.unique_edges,
                buffers.inverse,
                buffers.face_count,
                buffers.edge_faces,
                buffers.counts,
                buffers.offsets,
                buffers.state,
            ],
            device=device,
        )
    else:
        if not keys_written:
            _launch.launch(
                kernel_adjacency.face_edge_keys_and_order,
                dim=n_faces,
                inputs=[mesh.faces, buffers.key_base, buffers.keys, buffers.order],
                device=device,
            )
        # The sort, run ranks and emit ``_edge_incidence`` issues for a grouping it builds.
        _launch.radix_sort_pairs(buffers.keys, buffers.order, count=n, end_bit=buffers.key_bits)
        _launch.launch(
            kernel_grouping.MARK_SORTED_RUN_STARTS[wp.uint64],
            dim=n,
            inputs=[buffers.keys, buffers.ranks],
            device=device,
        )
        ranks = _launch.view(buffers.ranks, 0, n)
        _launch.array_scan(ranks, ranks, inclusive=True)
        _launch.launch(
            kernel_remesh.emit_edge_topology,
            dim=n,
            inputs=[mesh.faces, buffers.keys, buffers.order, buffers.ranks, ring, buffers.state],
            outputs=[
                buffers.unique_edges,
                buffers.inverse,
                buffers.face_count,
                buffers.edge_faces,
                buffers.counts,
                buffers.offsets,
                buffers.state,
            ],
            device=device,
        )
    _launch.array_scan(buffers.counts, out_array=buffers.offset_tail, inclusive=True)
    _launch.launch(
        kernel_remesh.fill_edge_topology,
        dim=max(edge_bound, n_faces),
        inputs=[
            mesh.vertices,
            mesh.faces,
            unique_edges,
            buffers.face_count,
            buffers.edge_faces,
            buffers.offsets,
            buffers.feature,
            ring,
            buffers.state,
            buffers.counts,
        ],
        outputs=[buffers.columns, buffers.feature_count],
        device=device,
    )
    # The vertex-face rows exist only for ``collapse_candidates``' fold veto, which needs the
    # faces incident to a vertex where the rings have only its neighbours. Only the neighbour
    # *sets* are read -- the link condition counts shared neighbours, the band walks and the
    # ring locks exit or take a minimum over a whole row, the veto exits on a fold -- so neither
    # CSR needs an order.
    _launch.launch(
        kernel_remesh.collapse_candidates,
        dim=edge_bound,
        inputs=[
            unique_edges,
            mesh.vertices,
            mesh.faces,
            buffers.feature_count,
            buffers.face_count,
            buffers.edge_faces,
            buffers.ring_offsets,
            buffers.columns,
            buffers.face_offsets,
            buffers.columns,
            mesh.low,
            mesh.high,
            buffers.low_uniform,
            buffers.high_uniform,
            buffers.select,
            buffers.degeneracy,
            buffers.state,
            buffers.survivor,
            buffers.removed,
            buffers.target_pos,
            buffers.claim,
            buffers.remap,
            buffers.positions,
            buffers.state,
        ],
        device=device,
    )
    # **Folding the claim into the candidate kernel above is declined**, on the same
    # measurement as the flip engine's equivalent in ``_flip_interior_edges``: the claim reads
    # ``survivor[k]`` / ``removed[k]`` at its own thread and its claim table is seeded by the
    # candidate kernel itself, so it would fuse -- but a pass is a topology rebuild plus a
    # handful of launches, and this is one of them. The claim/commit pair after it is not
    # fusible at all.
    # ``rounds`` independent sets per rebuild, the later ones re-claiming the candidates the
    # earlier commits left untouched (``kernel_remesh.claim_collapse_key``'s ``locked``); one
    # round needs no lock table.
    for round_index in range(buffers.rounds):
        if round_index > 0:
            _launch.fill_(buffers.claim, _UNCLAIMED_KEY)
        _launch.launch(
            kernel_remesh.claim_collapse_key,
            dim=edge_bound,
            inputs=[
                buffers.survivor,
                buffers.removed,
                buffers.ring_offsets,
                buffers.columns,
                buffers.locked,
                buffers.claim,
            ],
            device=device,
        )
        _launch.launch(
            kernel_remesh.commit_collapses,
            dim=edge_bound,
            inputs=[
                buffers.survivor,
                buffers.removed,
                buffers.target_pos,
                buffers.claim,
                buffers.ring_offsets,
                buffers.columns,
            ],
            outputs=[buffers.remap, buffers.positions, buffers.commits, buffers.locked],
            device=device,
        )
    # Drop the faces the collapses degenerated and the vertices no face names any more: a face
    # survives when its three remapped corners are distinct, and the targets kept are those a
    # surviving face names, in target order -- a face-mask ``submesh`` followed by
    # ``repair.remove_unreferenced_vertices``. The positions and both length bands are
    # compacted together, so neither band is re-sampled. Issued before the commit count is
    # read, so one copy carries the loop's decision and the sizes.
    _launch.launch(
        kernel_remesh.mark_surviving_faces,
        dim=n_faces,
        inputs=[mesh.faces, buffers.remap, buffers.state],
        outputs=[buffers.mark_tail],
        device=device,
    )
    _launch.array_scan(buffers.mark_tail, buffers.mark_tail, inclusive=True)
    _launch.launch(
        kernel_remesh.compact_surviving_faces,
        dim=max(n_faces, n_vertices),
        inputs=[
            mesh.faces,
            buffers.remap,
            buffers.face_scan,
            buffers.target_scan,
            buffers.positions,
            mesh.low,
            mesh.high,
            buffers.key_base,
        ],
        outputs=[
            out.faces,
            buffers.totals,
            out.vertices,
            out.low,
            out.high,
            None if bucketed else buffers.keys,
            None if bucketed else buffers.order,
        ],
        device=device,
    )
    return True


def _sorting_collapse_buffers(buffers: _CollapseBuffers) -> _CollapseBuffers:
    """Return ``buffers`` for passes that group their edges by the corner sort."""
    n = 3 * buffers.n_faces
    keys, order = _launch.sort_buffers(n, wp.uint64, buffers.device)
    return buffers._replace(
        keys=keys,
        order=order,
        ranks=_launch.view(order, n, 2 * n),
        buckets=_launch.empty(0, dtype=wp.vec2i, device=buffers.device),
    )


def _issue_collapse_pass_serial(
    buffers: _CollapseBuffers,
    pass_index: int,
    mesh: _CollapseMesh,
    out: _CollapseMesh,
    unique_edges: odt.Array2dInt32,
    n: int,
) -> None:
    """
    Issue one pass over ``n`` live corners as ``_issue_collapse_pass`` does, fused into one launch.

    The CPU device's engine: it runs a launch's threads in turn, so the pass's launches and scans
    buy it no parallelism; one thread runs them all in the same order
    (``kernel_remesh.collapse_pass``), bit for bit. Called after the pass's zeroing.
    """
    device = buffers.device
    grouped = pass_index == 0 and buffers.grouping is not None
    if not grouped:
        if pass_index == 0:
            _launch.launch(
                kernel_adjacency.face_edge_keys_and_order,
                dim=buffers.n_faces,
                inputs=[mesh.faces, buffers.key_base, buffers.keys, buffers.order],
                device=device,
            )
        _launch.radix_sort_pairs(buffers.keys, buffers.order, count=n, end_bit=buffers.key_bits)
    _launch.launch(
        kernel_remesh.collapse_pass,
        dim=1,
        inputs=[
            mesh.vertices,
            mesh.faces,
            mesh.low,
            mesh.high,
            buffers.grouping[1] if grouped and buffers.grouping is not None else None,
            buffers.keys,
            buffers.feature,
            buffers.low_uniform,
            buffers.high_uniform,
            buffers.select,
            buffers.degeneracy,
            wp.int32(buffers.rounds),
            buffers.key_base,
            buffers.order,
            buffers.ranks,
            unique_edges,
            buffers.inverse,
            buffers.face_count,
            buffers.edge_faces,
            buffers.counts,
            buffers.offsets,
            buffers.offset_tail,
            buffers.ring_offsets,
            buffers.face_offsets,
            buffers.columns,
            buffers.feature_count,
            buffers.survivor,
            buffers.removed,
            buffers.target_pos,
            buffers.claim,
            buffers.remap,
            buffers.positions,
            buffers.locked,
            buffers.commits,
            buffers.mark_tail,
            buffers.face_scan,
            buffers.target_scan,
            buffers.state,
            buffers.totals,
        ],
        outputs=[out.faces, out.vertices, out.low, out.high, buffers.keys],
        device=device,
    )


def _collapse_topology(
    buffers: _CollapseBuffers, pass_index: int
) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]:
    """Return the unique edges and corner map pass ``pass_index`` groups its faces into."""
    if pass_index == 0 and buffers.grouping is not None:
        return buffers.grouping
    return buffers.unique_edges, buffers.inverse


def _collapse_provenance(
    buffers: _CollapseBuffers,
    mesh: _CollapseMesh,
    n_vertices: int,
    n_faces: int,
    kept: int,
    surviving: int,
) -> od.interpolation.Provenance:
    """
    Return the provenance of the pass just run from ``mesh``, before the next one runs.

    ``n_vertices`` / ``n_faces`` are the pass's live input and ``kept`` / ``surviving`` its
    output; the rows are read off the collapse map, the working positions and the compaction's
    scans (``kernel_remesh.collapse_provenance_rows``).
    """
    device = buffers.device
    sources = odt.as_array2d(wp.full((kept, 2), -1, dtype=wp.int32, device=device), wp.int32)
    weights = odt.as_array2d(wp.zeros((kept, 2), dtype=wp.float32, device=device), wp.float32)
    face_index = _launch.empty(surviving, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.collapse_provenance_rows,
        dim=max(n_vertices, n_faces),
        inputs=[
            mesh.vertices,
            buffers.remap,
            buffers.positions,
            buffers.face_scan,
            buffers.target_scan,
            wp.int32(n_vertices),
            wp.int32(n_faces),
        ],
        outputs=[sources, weights, face_index],
        device=device,
    )
    return od.interpolation.Provenance.from_rows(sources, weights, face_index, n_vertices, n_faces)


class _CollapseMesh(NamedTuple):
    """One of the buffer sets ``_run_collapse_passes`` moves the mesh between."""

    faces: wp.array[wp.int32]
    vertices: wp.array[wp.vec3]
    low: wp.array[wp.float32] | None
    high: wp.array[wp.float32] | None


def _live_prefix(buffer: wp.array[odt.DType], count: int) -> wp.array[odt.DType]:
    """Return the first ``count`` entries of ``buffer`` as a dense view (a fresh empty at 0)."""
    if count == 0:
        return cast(
            "wp.array[odt.DType]", _launch.empty(0, dtype=buffer.dtype, device=buffer.device)
        )
    return odt.as_dense(buffer[:count])


def _valence_flip_pass(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], feature: wp.float32, max_iter: int = 10
) -> tuple[int, _FlipTopology]:
    """
    Flip interior edges toward ideal valence (6 interior, 4 boundary); mutates ``faces``.

    Returns the number of flips, so a caller holding a grouping of ``faces`` knows whether it still
    describes them, and the flip topology, whose ``edges_unique`` regroups the flipped faces from
    the loop's own key sort.
    """
    device = faces.device
    n_vertices = vertices.size
    # The boundary vertices, read off the loop's opening build: the runs of one in its sorted edge
    # keys. A flip only ever replaces an interior edge, so the mask holds for every round after.
    boundary_vertex = _launch.zeros(n_vertices, dtype=wp.bool, device=device)

    # Valence is the loop's own: seeded by its one build, from the keys that build radix-sorts,
    # and kept current by every committed flip (a flip moves one edge from ``a``, ``c`` to ``b``,
    # ``d``), rather than recounted from a re-sort each round. The topology carves it.
    topology = _FlipTopology(faces, n_vertices, valence_slots=True)
    valence = topology.valence_store
    assert valence is not None

    def launch(
        round_state: wp.array[wp.int32],
        adjacency: odt.Array2dInt32,
        adjacency_edges: odt.Array2dInt32,
        unshared: odt.Array2dInt32,
        sorted_keys: wp.array[wp.uint64],
        changed_edges: wp.array[wp.uint64],
        changed_mask: wp.int32,
        key_base: wp.uint64,
        out_flip: wp.array[wp.bool],
        out_quad: odt.Array2dInt32,
        _settled: wp.array[wp.int32],
        _listed: wp.array[wp.int32] | None,
    ) -> None:
        _launch.launch(
            kernel_remesh.valence_flip_candidates,
            dim=int(adjacency.shape[0]),
            inputs=[
                round_state,
                vertices,
                faces,
                adjacency,
                adjacency_edges,
                unshared,
                sorted_keys,
                changed_edges,
                changed_mask,
                key_base,
                valence,
                boundary_vertex,
                feature,
                out_flip,
                out_quad,
            ],
            device=device,
        )

    topology.boundary_vertex = boundary_vertex
    flips = _flip_interior_edges(
        faces, n_vertices, launch, max_iter, topology=topology, valence=valence
    )
    return flips, topology


def _smooth_pass(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    feature_count: wp.array[wp.int32],
    unique_edges: odt.Array2dInt32 | None = None,
    *,
    vertex_faces: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
    ring: tuple[wp.array[wp.int32], wp.array[wp.int32]] | None = None,
    reproject_onto: wp.Mesh | None = None,
    max_dist: float = 0.0,
    clamp_onto: wp.Mesh | None = None,
    max_deviation: float = 0.0,
) -> wp.array[wp.vec3]:
    """
    One area-equalizing tangential relaxation step over free vertices.

    Each neighbour is weighted by its own barycentric area, which is the form Botsch-Kobbelt
    specify and the one ``isotropic_remesh``'s Notes describe; the plain one-ring centroid this
    replaced was a fixed point on exactly the graded input the stage exists for. Every proposed
    move is vetoed if it would invert an incident face, by the same rule the collapse stage runs --
    see ``kernels/remesh.accumulate_one_ring`` for the quality measurement and
    ``kernels/remesh.smooth_free_vertices`` for why the veto is load-bearing rather than defensive.

    ``reproject_onto``, when given, also snaps each free vertex's new position onto that surface
    within ``max_dist``, in the same launch: the answer ``_reproject_pass`` gives on this one's.
    ``clamp_onto``, when given, then pulls every vertex to within ``max_deviation`` of that surface,
    also in the same launch: ``isotropic_remesh``'s deviation bound.
    ``vertex_faces`` is the faces' vertex-face CSR when the caller holds it, in any row order, and
    ``ring`` their neighbour rows ``(columns, offsets)`` in any order, which the deterministic ring
    sorts in place.
    """
    device = vertices.device
    n_vertices = vertices.size
    if unique_edges is None:
        unique_edges, _ = _edges_unique(faces, n_vertices)
    # ``normals.vertex_normals`` and ``laplacian.mass_matrix_entries`` from one pass over the
    # faces: the exact area sums, and the normals' rows by the deterministic setting, with it off
    # in the same zeroed ``float64`` buffer ahead of the areas. Each reader finishes them where it
    # reads them, so neither table is narrowed by a launch of its own.
    deterministic = is_deterministic()
    rows = 0 if deterministic else 3 * n_vertices
    face_sums = _launch.zeros(rows + n_vertices, dtype=wp.float64, device=device)
    area_sums = odt.as_dense(face_sums[rows:])
    normal_sums, normal_pass = scatter_normal_sums(
        n_vertices,
        faces,
        kernel_remesh.scatter_normal_and_area_sums,
        [vertices, faces],
        outputs=[area_sums],
        accumulator=None
        if deterministic
        else odt.as_dense(face_sums[:rows]).reshape((n_vertices, 3)),
    )
    # The same vertex-face CSR the collapse stage builds for its own fold veto, and for the same
    # reason: ``unique_edges`` above carries a vertex's *neighbours*, never its faces.
    incident_faces, face_offsets = (
        vertex_faces
        if vertex_faces is not None
        else od.adjacency.vertex_face_adjacency(faces, n_vertices=n_vertices)
    )

    if is_deterministic():
        # Each vertex sums its ring over its neighbour row sorted ascending, in one fixed order, so
        # the pass returns the same bits on every run; the atomic scatter below does not on CUDA.
        if ring is not None:
            ring_neighbors, ring_offsets = ring
            _launch.launch(
                kernel_array.sort_segments,
                dim=n_vertices,
                inputs=[ring_offsets, ring_neighbors],
                device=device,
            )
        else:
            ring_neighbors, ring_offsets = od.graph.edges_to_neighbor_lists(
                n_vertices, unique_edges, validate=False, sort_rows=True
            )
        ring_sums = _launch.empty(n_vertices, dtype=wp.vec4, device=device)
        _launch.launch(
            kernel_remesh.gather_one_ring,
            dim=n_vertices,
            inputs=[ring_offsets, ring_neighbors, vertices, area_sums, ring_sums],
            device=device,
        )
    else:
        ring_sums = _launch.zeros(n_vertices, dtype=wp.vec4, device=device)
        _launch.launch(
            kernel_remesh.accumulate_one_ring,
            dim=int(unique_edges.shape[0]),
            inputs=[unique_edges, vertices, area_sums, ring_sums],
            device=device,
        )
    out_positions = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    _launch.launch(
        kernel_remesh.smooth_free_vertices,
        dim=n_vertices,
        inputs=[
            vertices,
            faces,
            feature_count,
            normal_sums,
            normal_pass,
            ring_sums,
            face_offsets,
            incident_faces,
            wp.float32(1.0),
            wp.int32(0 if reproject_onto is None else 1),
            wp.uint64(0 if reproject_onto is None else reproject_onto.id),
            wp.float32(max_dist),
            wp.uint64(0 if clamp_onto is None else clamp_onto.id),
            wp.float32(0.0 if clamp_onto is None else max_deviation),
            out_positions,
        ],
        device=device,
    )
    return out_positions


def _reproject_pass(
    vertices: wp.array[wp.vec3],
    feature_count: wp.array[wp.int32],
    original_mesh: wp.Mesh,
    max_dist: float,
) -> wp.array[wp.vec3]:
    """Snap free vertices onto the closest point of the original surface."""
    device = vertices.device
    n_vertices = vertices.size
    out_positions = _launch.empty(n_vertices, dtype=wp.vec3, device=device)
    # ``wp.uint64(...)`` is required: a bare ``wp.Mesh.id`` is a Python int and ``wp.map`` would
    # infer ``int32`` for it (see tests/test_map_uniform_probe.py).
    _launch.map(
        kernel_remesh.reproject_vertices,
        vertices,
        feature_count,
        wp.uint64(original_mesh.id),
        wp.float32(max_dist),
        out=out_positions,
    )
    return out_positions


def _flip_interior_edges(
    faces: wp.array[wp.int32],
    n_vertices: int,
    launch_candidates: _LaunchCandidates,
    max_iter: int,
    topology: _FlipTopology | None = None,
    valence: wp.array[wp.int32] | None = None,
) -> int:
    """
    Repeatedly flip an independent set of interior edges until none is a candidate.

    ``faces`` is mutated in place. Each iteration lets ``launch_candidates`` mark flippable edges
    (predicate-specific) and commits a conflict-free subset (no two committed flips touch a shared
    face or create the same new edge), then refreshes the adjacency rows from the halfedge maps
    the commit kept current instead of regrouping. Returns the total number of flips performed.
    The winding rewrite matches ``igl::flip_edge``.

    ``launch_candidates(round_state, adjacency, adjacency_edges, unshared, sorted_keys,
    changed_edges, changed_mask, key_base, out_flip, out_quad, settled, listed)`` receives the
    loop's round state, whose idle slot its kernel must test first
    (``kernel_remesh.flip_round_idle``), the current rows and, for the duplicate-edge guard
    (``kernel_remesh.edge_exists``), the last sort's keys and the edges changed since
    (``changed_mask`` is ``-1`` while none have).
    ``valence``, when given, is a per-vertex buffer the loop seeds with each vertex's unique-edge
    count and keeps current across flips, for a predicate that reads it.

    [`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay] does not use this engine: it carries
    an edge-length table beside the face buffer and needs to create a second edge between two
    already-adjacent vertices, which this loop's vertex-pair-keyed topology cannot represent. It
    drives its own halfedge-twin-based loop instead (see ``kernel_remesh.build_intrinsic_twins``).

    A caller may pass its own ``topology`` over this very ``faces`` buffer (and ``n_vertices``).
    Either way it is left describing the face buffer as this call leaves it, so the caller can read
    the unique edges afterwards (``_FlipTopology.edges_unique``, which re-sorts if a flip made the
    sort stale) or hand the same object to the next call on the same buffer, which then skips its
    opening build.
    """
    device = faces.device
    n_faces = faces.size // 3
    if n_faces == 0 or max_iter <= 0:
        return 0
    if topology is None:
        topology = _FlipTopology(faces, n_vertices)
    key_base = wp.uint64(n_vertices)
    # The one readback of the row count. A committed flip trades one two-face edge for a new one
    # (the duplicate-edge guard every candidate kernel closes with rejects a flip whose new edge
    # already exists, and the claim table stops two flips creating the same one) and leaves the
    # quad's four sides alone, so the interior-edge count is fixed from here on and every row keeps
    # describing one edge. A tracked valence is seeded by a build, so it forces one.
    topology.valence = valence
    topology.at_fixpoint = False
    m = topology.rows if topology.built and valence is None else topology.rebuild()
    if m == 0:
        topology.at_fixpoint = True
        return 0

    def flip_round(progress: wp.array[wp.int32], *, refresh: bool = True) -> None:
        """Mark, claim and commit one independent set of flips, then refresh the rows they moved."""
        launch_candidates(
            progress,
            topology.adjacency,
            topology.adjacency_edges,
            topology.unshared,
            topology.sorted_keys,
            topology.changed_edges,
            wp.int32(topology.active_changed_mask),
            key_base,
            topology.flip,
            topology.quad,
            topology.settled,
            topology.listed,
        )
        # Independent-set selection: a flip commits only if it wins both incident faces and the
        # hashed slot of its new edge (prevents two disjoint flips creating the same edge).
        #
        # **Folding this launch into the candidate kernels above is measured and declined.** It
        # passes the index-locality test -- ``claim_flips`` reads ``flip[k]``, ``quad[k, *]`` and
        # ``adjacency[k, *]`` at its own thread, and the two ``fill_`` calls touch buffers the
        # candidate kernel never reads, so they would simply move ahead of a fused launch. What
        # it is not is worth it: every one of the four candidate kernels decides ``out_flip`` at
        # two or three separate exits (``objective_flip_candidates`` at three), so each would
        # have to be restructured around a single exit for the claim to hang off, in predicate
        # code where a mistake silently changes which edges flip -- for one launch of a round's
        # dozen. The claim/commit pair below is not fusible at all (a commit must see every
        # claim).
        #
        # A refresh re-arms both claim tables for the round after it, so only a round that follows
        # a build or another issued round fills them itself.
        topology.arm_claims()
        if wp.get_device(device).is_cpu:
            # The CPU device runs a launch's threads in turn: one thread claims and commits, the
            # same steps in the same order as the two launches below.
            _launch.launch(
                kernel_remesh.claim_and_commit_flips,
                dim=1,
                inputs=[
                    topology.flip,
                    topology.quad,
                    topology.adjacency,
                    topology.adjacency_edges,
                    wp.int32(topology.edge_claim_mask),
                    topology.vertex_names,
                    key_base,
                    wp.int32(m),
                    topology.face_claim,
                    topology.edge_claim,
                    topology.row_halfedges,
                    topology.halfedge_row,
                    valence,
                    topology.settled,
                ],
                outputs=[faces, progress],
                device=device,
            )
            topology.claims_armed = False
            if refresh:
                topology.refresh(progress)
            return
        _launch.launch(
            kernel_remesh.claim_flips,
            dim=m,
            inputs=[
                topology.flip,
                topology.quad,
                topology.adjacency,
                topology.adjacency_edges,
                wp.int32(topology.edge_claim_mask),
                topology.vertex_names,
                key_base,
                topology.face_claim,
                topology.edge_claim,
            ],
            device=device,
        )
        _launch.launch(
            kernel_remesh.commit_flips,
            dim=m,
            inputs=[
                topology.flip,
                topology.quad,
                topology.adjacency,
                topology.adjacency_edges,
                topology.face_claim,
                topology.edge_claim,
                wp.int32(topology.edge_claim_mask),
                topology.vertex_names,
                key_base,
                topology.row_halfedges,
                topology.halfedge_row,
                valence,
                topology.settled,
                faces,
                progress,
            ],
            device=device,
        )
        topology.claims_armed = False
        # The commit kept the halfedge <-> row maps and the valences
        # current, so the rows are rebuilt in place from them: one launch over the rows instead of
        # a whole-mesh regroup (a key launch, a radix sort, a mark, a scan and an emit). An issued
        # round leaves it to the caller, which refreshes only if something flipped.
        if refresh:
            topology.refresh(progress)

    # The commits accumulate across rounds and are never reset: a round's flips are what the
    # running total moved by.
    count = _launch.zeros(kernel_remesh.FLIP_ROUND_STATE_SIZE, dtype=wp.int32, device=device)
    graph = None
    capturable = wp.get_device(device).is_cuda
    # Each flip claims both of its faces, so a round commits at most half of them.
    most_per_round = max(n_faces // 2, 1)
    total = 0
    round_index = 0
    while round_index < max_iter:
        if graph is not None:
            replays = min(
                _FLIP_REPLAYS_PER_READ if m < _FLIP_BATCH_ROWS else 1,
                max_iter - round_index,
                topology.flips_left() // most_per_round + 1,
            )
            for _ in range(replays):
                wp.capture_launch(graph)
            round_index += replays
        elif capturable and round_index >= _FLIP_CAPTURE_FROM_ROUND:
            # Every round is the same launch sequence over the same buffers -- only the face
            # buffer's contents change -- so a long call records one round and replays it, and a
            # round costs one graph launch rather than a dozen launches' worth of Python. Replayed
            # from the host, which reads the count every few rounds: it is what tells
            # ``topology.flipped`` when the changed edges' table calls for a rebuild.
            # The claim tables are armed before recording, so the recorded round -- whose refresh
            # re-arms them -- carries no fill.
            topology.arm_claims()
            with scoped_capture(device) as capture:
                flip_round(count)
            graph = capture.graph
            assert graph is not None
            wp.capture_launch(graph)
            round_index += 1
        else:
            # An issued round reads its count before refreshing, so a round that flipped nothing --
            # the common last round, and the only one a call at the fixpoint runs -- skips it.
            flip_round(count, refresh=False)
            round_index += 1
            n = int(read_scalar(count, 0)) - total
            total += n
            if n == 0:
                topology.at_fixpoint = True
                break
            topology.refresh(count)
            topology.flipped(n)
            continue
        # The total and the idle flag in one read: an idle batch ended at the fixpoint, possibly
        # after flipping in its first rounds.
        now, idle = read_values(count, 0, 2)
        n = int(now) - total
        total += n
        if n:
            topology.flipped(n)
        if idle:
            topology.at_fixpoint = True
            break
    return total


class _FlipTopology:
    """
    Persistent working set of the parallel edge-flip loop.

    A flip rewrites two triangles' corners and leaves the vertex, face and interior-edge counts
    alone, so every buffer here is allocated once and rewritten in place, and a long flip loop
    maintains the face adjacency rather than rebuilding it every round.

    A build is one key launch, one radix sort, a run-length mark, a scan and a single emit that
    writes the adjacency pairs, their shared-edge endpoints, the opposite apexes and the two
    halfedges of each row in both directions together. A flip round never regroups:
    ``commit_flips`` moves the halfedges of the rows a flip touched, and ``refresh`` rewrites those
    rows from them and records the edges that went and came in one launch. The sorted keys and
    those changes together say which edges exist, so nothing holds the whole edge set twice.

    Each edge keeps its row, so the rows stop being in ascending key order after the first
    flip -- which no consumer depends on, since the independent-set claims rank
    candidates by *key* (``kernel_remesh.flip_priority``) and the smallest key was exactly the
    smallest row index of a fresh build. The loop is therefore byte-identical to one that regroups
    every round. ``edges_unique`` needs the sort itself and re-sorts once if a flip made it stale.

    The changed edges are a ``grouping.set_edge_state`` table with a slot for each edge that ever
    changed since the sort, so ``flipped`` rebuilds everything once the flips since could have
    filled it past three quarters.

    [`intrinsic_delaunay`][ordito.remesh.intrinsic_delaunay] uses this class for exactly one
    build: its input is still a simplicial complex at that point, so the vertex-pair key this class
    groups on is trustworthy, and the one build seeds an incrementally-maintained halfedge twin
    table that the rest of its loop drives instead (see ``kernel_remesh.build_intrinsic_twins``).

    Every intermediate of a build is byte-identical to the composed path: the keys match
    [`hash_indices_rows`][ordito.grouping.hash_indices_rows] over
    [`faces_to_edges`][ordito.edges.faces_to_edges] rows (see
    [`face_edge_keys`][ordito.kernels.adjacency.face_edge_keys]), and the scan reproduces the
    ascending-key row order [`group`][ordito.grouping.group] gets from its ``flatnonzero``
    compaction.

    Attributes
    ----------
    sorted_keys : wp.array[wp.uint64]
        Length ``3 * n_faces`` ascending undirected-edge keys as of the last build -- stale once a
        flip commits (``edges_unique`` re-sorts first).
    changed_edges : wp.array[wp.uint64]
        Whether each edge the flips since the last sort removed or created exists now, for the
        candidate predicates' duplicate-edge guard, which finds every other edge in
        ``sorted_keys``.
    changed_mask : int
        Power-of-two mask for ``changed_edges`` slots.
    adjacency : odt.Array2dInt32
        ``(m, 2)`` ascending face pairs sharing an interior edge.
    adjacency_edges : odt.Array2dInt32
        ``(m, 2)`` sorted endpoints of each shared edge, row-aligned with ``adjacency``.
    unshared : odt.Array2dInt32
        ``(m, 2)`` apex of each incident face opposite the shared edge.
    row_halfedges : odt.Array2dInt32 | None
        ``(m, 2)`` the two halfedges (``3f + corner``) each row's edge is made of; ``None`` until a
        build.
    halfedge_row : wp.array[wp.int32] | None
        Length ``3 * n_faces`` row of each halfedge's edge, or ``-1`` for an edge that is not a
        two-face interior edge; ``None`` until a build.
    flip : wp.array[wp.bool]
        Length ``m`` candidate mask. Every predicate kernel opens by writing all of it, so it is
        deliberately not zeroed between passes.
    quad : odt.Array2dInt32
        ``(m, 4)`` flip quad ``(a, b, c, d)``, written only where ``flip`` is set.
    face_claim : wp.array[wp.uint64]
        Length ``n_faces`` per-face winning key of the independent-set round.
    edge_claim : wp.array[wp.uint64]
        Open-addressed claim table over the new edges, one slot per hashed key.
    edge_claim_mask : int
        Power-of-two mask for ``edge_claim`` slots.
    vertex_names : wp.array[wp.int32] | None
        For a piece of a mesh, the mesh's vertices its claim slots are hashed from.
    claims_armed : bool
        Whether ``face_claim`` and ``edge_claim`` currently hold the unclaimed key everywhere.
    settled : wp.array[wp.int32]
        Length ``m``: each row's settled verdict, which the predicate kernels read to re-test only
        the rows a flip touched since they last said no, and the refresh to rewrite only those
        (``kernel_remesh.flip_row_settled``, which says why none of it needs a fill).
    at_fixpoint : bool
        Whether the last ``_flip_interior_edges`` call over this topology ended on a round that
        flipped nothing, so that a call with the same predicate over the same faces and vertices
        would flip nothing either.
    listed : wp.array[wp.int32] | None
        Length ``m`` scratch for a predicate that lists rows for a second launch, dead between two
        candidate passes; ``None`` where a loop is too small for one, and on the CPU.
    valence : wp.array[wp.int32] | None
        Per-vertex unique-edge count a build seeds and ``commit_flips`` keeps current, when the
        loop's caller asked for one.
    valence_store : wp.array[wp.int32] | None
        ``(n_vertices,)`` unfilled buffer carved for the caller's ``valence`` (``valence_slots``).
    boundary_vertex : wp.array[wp.bool] | None
        Zeroed per-vertex mask in which a build marks every endpoint of a boundary edge, when the
        loop's caller asked for one. No flip changes a boundary edge.
    """

    def __init__(
        self,
        faces: wp.array[wp.int32],
        n_vertices: int,
        *,
        valence_slots: bool = False,
        vertex_names: wp.array[wp.int32] | None = None,
    ) -> None:
        """
        Allocate the fixed working set for the ``faces`` buffer the loop will mutate in place.

        ``valence_slots`` also carves a per-vertex ``int32`` buffer for the caller's valence
        (``valence_store``). ``vertex_names`` are a piece's (``_refinement_piece``).
        """
        self._faces = faces
        self.vertex_names = vertex_names
        self._device = faces.device
        self._n_faces = faces.size // 3
        self._n_corners = self._n_faces * 3
        self._n_vertices = n_vertices
        # Not ``_launch.key_radix``: a new diagonal's claim slot hashes its key
        # (``kernels/remesh.new_diagonal_claim_slot``), so another radix flips other edges first.
        self._radix = wp.uint64(n_vertices)
        # A key packs an edge as ``min + max * n_vertices``, so every key is below
        # ``n_vertices ** 2`` and the sort orders only that many low bits: the stable sort's
        # permutation is identical, and a 64-bit sort's fixed per-digit passes dominate a build.
        self._key_bits = _launch.key_bits(n_vertices * n_vertices)
        n = self._n_corners
        # ``radix_sort_pairs`` ping-pongs through the upper half of both buffers, so each is
        # double width and only ``[:n]`` is data. One allocation per dtype: the keys, the face
        # claims and the edge-claim table, then the order, the pair starts and their ranks. The
        # edge-claim table is sized from the row count a build reads back, but each row is two of
        # the ``n`` halfedges, so ``_claim_table(n // 2)`` bounds it and a build only takes a
        # prefix -- the whole table on a closed mesh.
        self._edge_claim_store: wp.array[wp.uint64]
        self._keys, self.face_claim, self._edge_claim_store = _split_buffer(
            _launch.empty(
                2 * n + self._n_faces + _claim_table(n // 2), dtype=wp.uint64, device=self._device
            ),
            2 * n,
            self._n_faces,
            _claim_table(n // 2),
        )
        # The order, the pair starts and their ranks, then the halfedge -> row map.
        n_valence = n_vertices if valence_slots else 0
        self._order, self._starts, self._ranks, self._halfedge_row_store, valence_store = (
            _split_buffer(
                _launch.empty(5 * n + n_valence, dtype=wp.int32, device=self._device),
                2 * n,
                n,
                n,
                n,
                n_valence,
            )
        )
        self.valence_store = valence_store if valence_slots else None
        self._ranks_tail = odt.as_dense(self._ranks[n - 1 :])
        self.sorted_keys = odt.as_dense(self._keys[:n])
        # Whether both claim tables hold the unclaimed key: a refresh arms them for the next round,
        # a commit spends them.
        self.claims_armed = False
        self.at_fixpoint = False
        # The halfedge maps are carved above and adopted by the first build; the changed edges'
        # table is allocated by the first refresh.
        self.halfedge_row: wp.array[wp.int32] | None = None
        self.row_halfedges: odt.Array2dInt32 | None = None
        # The states of the edges the flips since the last sort removed and created: two slots a
        # flip, a budget that keeps the table under three-quarters full, and room for several
        # flips a face. A mesh that large is a scan, flipping a fraction of its edges.
        table = 1
        while table < (4 * n if n // 2 < _FLIP_BATCH_ROWS else 2 * self._n_faces):
            table <<= 1
        # Until a flip is recorded, ``changed_edges`` stands in with a buffer of the right dtype
        # that no thread reads (the guard reads the sorted keys alone while the mask is ``-1``).
        self.changed_edges = self._keys
        self._changed_table: wp.array[wp.uint64] | None = None
        self.changed_mask = table - 1
        self._flip_budget = table * 3 // 8
        self._flips_since_sort = 0
        self._sorted_stale = False
        self.valence: wp.array[wp.int32] | None = None
        # A zeroed per-vertex mask a build marks the boundary vertices in, when the caller asked.
        self.boundary_vertex: wp.array[wp.bool] | None = None
        self._rows = -1
        self._allocate_rows(0)
        self.built = False

    @property
    def rows(self) -> int:
        """Interior-edge row count of the last build (``0`` before one)."""
        return self._rows

    def rebuild(self, *, read_count: bool = True) -> int:
        """
        Build every table from the face buffer, and return the interior-edge row count.

        Every public attribute is rewritten; the returned row count is also the launch dimension
        for the candidate, claim and commit kernels. ``read_count=False`` skips the one readback,
        for a rebuild of a face buffer whose row count is already known (a flip loop's), and
        returns the known count. Every build keeps the halfedge <-> row maps a flip round keeps
        current.

        **It is whole-mesh, not region-scoped**: ``_flip_region_faces`` builds over the whole mesh
        even though only edges with *both* faces in the region are flippable, because the
        duplicate-edge guard must see every edge -- a flip's new edge may already exist outside
        the region.
        """
        n = self._n_corners
        self._sort()
        self.built = True
        self.halfedge_row = self._halfedge_row_store
        if self.valence is not None:
            _launch.zero_(self.valence)
        _launch.launch(
            kernel_remesh.mark_edge_pair_starts,
            dim=n,
            inputs=[self._keys, self._order, wp.int32(n), self._radix],
            outputs=[self._starts, self.halfedge_row, self.valence, self.boundary_vertex],
            device=self._device,
        )
        # Inclusive, so the row count is one 4-byte tail read and the emit kernel's row is
        # ``ranks[i] - 1`` -- the contract ``array.flatnonzero`` uses for the same reason.
        _launch.array_scan(self._starts, out_array=self._ranks, inclusive=True)
        if read_count:
            m = int(read_scalar(self._ranks_tail, 0))
            if m != self._rows:
                self._allocate_rows(m)
        else:
            m = self._rows
            # The invariant the skipped read rests on, checked where Warp's debug mode is already
            # paying for bounds checks: a rebuild whose row count moved would index past the tables.
            if wp.config.mode == "debug" and not wp.get_device(self._device).is_capturing:
                assert int(read_scalar(self._ranks_tail, 0)) == m, "interior-edge count changed"
        self.row_halfedges = self._row_halfedges_store
        if m > 0:
            _launch.launch(
                kernel_remesh.emit_flip_topology,
                dim=n,
                inputs=[
                    self._faces,
                    self._order,
                    self._starts,
                    self._ranks,
                    self.adjacency,
                    self.adjacency_edges,
                    self.unshared,
                    self.row_halfedges,
                    self.halfedge_row,
                ],
                device=self._device,
            )
        return m

    def _sort(self) -> None:
        """Pack every corner's edge key and radix-sort them, with the corner order as payload."""
        n = self._n_corners
        # Keys and identity payload in one launch, into the leading halves only: the upper halves
        # are the sort's scratch and need no fill.
        if not bucket_sorted_edge_keys(self._faces, self._n_vertices, self._keys, self._order):
            _launch.launch(
                kernel_adjacency.face_edge_keys_and_order,
                dim=self._n_faces,
                inputs=[self._faces, self._radix, self._keys, self._order],
                device=self._device,
            )
            _launch.radix_sort_pairs(self._keys, self._order, count=n, end_bit=self._key_bits)
        self._sorted_stale = False
        self._flips_since_sort = 0

    def refresh(self, round_state: wp.array[wp.int32]) -> None:
        """
        Rewrite the rows the round's commits moved, from the halfedges they kept, in one launch.

        The same launch re-arms both claim tables for the next round and records the edges the
        flips removed and created, in a table the first refresh after a sort hands an empty.
        ``round_state`` is the flip loop's (``kernel_remesh.FLIP_ROUND_STATE_SIZE``), whose idle
        slot gates the launch.
        """
        if not self._sorted_stale:
            self._clear_changed_edges()
        _launch.launch(
            kernel_remesh.refresh_flip_rows,
            dim=self._rows,
            inputs=[
                round_state,
                self._faces,
                self.row_halfedges,
                self.flip,
                self.quad,
                self._radix,
                wp.int32(self.edge_claim_mask),
                self.vertex_names,
                self.settled,
                self.changed_edges,
                wp.int32(self.changed_mask),
                self.adjacency,
                self.adjacency_edges,
                self.unshared,
                self.face_claim,
                self.edge_claim,
            ],
            device=self._device,
        )
        self.claims_armed = True

    def _clear_changed_edges(self) -> None:
        """Empty the changed edges' table, allocating it the first time, and turn the sort stale."""
        if self._changed_table is None:
            self._changed_table = _launch.zeros(
                self.changed_mask + 1, dtype=wp.uint64, device=self._device
            )
            self.changed_edges = self._changed_table
        else:
            _launch.zero_(self._changed_table)
        self._sorted_stale = True

    def arm_claims(self) -> None:
        """Fill both claim tables with the unclaimed key, unless a refresh already did."""
        if not self.claims_armed:
            _launch.fill_(self.face_claim, UINT64_MAX)
            _launch.fill_(self.edge_claim, UINT64_MAX)
            self.claims_armed = True

    @property
    def active_changed_mask(self) -> int:
        """``changed_mask`` once a flip made the sort stale, else ``-1``."""
        return self.changed_mask if self._sorted_stale else -1

    def flips_left(self) -> int:
        """Flips the changed edges' table can still take before ``flipped`` rebuilds."""
        return max(self._flip_budget - self._flips_since_sort, 0)

    def flipped(self, count: int) -> None:
        """
        Record ``count`` committed flips, rebuilding once the changed edges could crowd their table.

        The rebuild leaves the table empty and in use, as the recorded round reads it.
        """
        self._flips_since_sort += count
        if self._flips_since_sort > self._flip_budget:
            self.rebuild(read_count=False)
            self._clear_changed_edges()
            # A build renumbers the rows, so their settled verdicts go.
            _launch.zero_(_launch.view(self.settled, 0, self._rows))

    def sorted_corner_keys(self) -> tuple[wp.array[wp.uint64], wp.array[wp.int32]]:
        """
        Return the double-width key and payload buffers of the faces' current corner-key sort.

        The sort ``edges_unique`` groups, packed against ``n_vertices`` and re-sorted first if a
        flip made it stale. Requires a build; the payload's upper half is the caller's scratch.
        """
        if self._sorted_stale:
            self._sort()
        return self._keys, self._order

    def edges_unique(self) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]:
        """
        ``edges.edges_unique(faces, n_vertices=n_vertices)`` for the face buffer as it is now.

        A build already radix-sorted every corner's undirected edge key against the same radix
        ``edges_unique`` packs with, so the unique edges are the runs of that sort: a run-start
        mark, a scan and one emit give the identical ascending-key rows and corner map, without
        re-hashing the whole mesh. The sort goes stale when a flip commits, and is redone first
        then. Reuses the pair-start scratch, which only a build reads. Requires a build.
        """
        if self._sorted_stale:
            # Only the sort is stale: the rows and the halfedge maps were kept current.
            self._sort()
        n = self._n_corners
        _launch.launch(
            kernel_grouping.MARK_SORTED_RUN_STARTS[wp.uint64],
            dim=n,
            inputs=[self._keys, self._starts],
            device=self._device,
        )
        _launch.array_scan(self._starts, out_array=self._ranks, inclusive=True)
        # The edge count sizes the returned table.
        n_edges = int(read_scalar(self._ranks_tail, 0))
        edge_rows, inverse = _split_buffer(
            _launch.empty(2 * n_edges + n, dtype=wp.int32, device=self._device), 2 * n_edges, n
        )
        unique_edges = odt.as_array2d(edge_rows.reshape((n_edges, 2)), wp.int32)
        _launch.launch(
            kernel_edges.emit_sorted_unique_edges,
            dim=n,
            inputs=[self._faces, self._keys, self._order, self._ranks, unique_edges, inverse, None],
            device=self._device,
        )
        return unique_edges, inverse

    def _allocate_rows(self, m: int) -> None:
        """(Re)allocate the ``m``-row tables and the hashed edge-claim table sized from them."""
        self._rows = m
        # The four ``int32`` row tables in one allocation, the row -> halfedges map an
        # incremental build adopts, and the rows' settled states.
        adjacency, adjacency_edges, unshared, quad, row_halfedges, settled = _split_buffer(
            _launch.empty(13 * m, dtype=wp.int32, device=self._device),
            2 * m,
            2 * m,
            2 * m,
            4 * m,
            2 * m,
            m,
        )
        self.settled = settled
        self._row_halfedges_store = odt.as_array2d(row_halfedges.reshape((m, 2)), wp.int32)
        self.adjacency = odt.as_array2d(adjacency.reshape((m, 2)), wp.int32)
        self.adjacency_edges = odt.as_array2d(adjacency_edges.reshape((m, 2)), wp.int32)
        self.unshared = odt.as_array2d(unshared.reshape((m, 2)), wp.int32)
        self.flip = _launch.empty(m, dtype=wp.bool, device=self._device)
        self.quad = odt.as_array2d(quad.reshape((m, 4)), wp.int32)
        table = _claim_table(m)
        self.edge_claim = _launch.view(self._edge_claim_store, 0, table)
        self.edge_claim_mask = table - 1
        self.claims_armed = False
        # The build's ranks are dead once its rows are emitted, until the next build.
        self.listed = (
            odt.as_dense(self._ranks[:m])
            if wp.get_device(self._device).is_cuda and m >= _FLIP_LISTED_FROM_ROWS
            else None
        )


def _claim_table(rows: int) -> int:
    """Return the edge-claim table size for ``rows`` flip rows: a power of two over ``4 * rows``."""
    table = 1
    while table < 4 * rows + 1:
        table <<= 1
    return table


def _split_buffer(buffer: wp.array[odt.DType], *widths: int) -> list[wp.array[odt.DType]]:
    """Cut consecutive dense views of ``widths`` entries off ``buffer`` (a fresh empty at 0)."""
    views: list[wp.array[odt.DType]] = []
    start = 0
    for width in widths:
        views.append(
            _launch.view(buffer, start, start + width)
            if width > 0
            else cast(
                "wp.array[odt.DType]", _launch.empty(0, dtype=buffer.dtype, device=buffer.device)
            )
        )
        start += width
    return views


@overload
def cluster_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    voxel_size: float | None = None,
    contraction: Literal["average", "closest"] = "average",
    method: Literal["open3d", "meshlab", "meshlib"] = "open3d",
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def cluster_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    voxel_size: float | None = None,
    contraction: Literal["average", "closest"] = "average",
    method: Literal["open3d", "meshlab", "meshlib"] = "open3d",
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def cluster_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    voxel_size: float | None = None,
    contraction: Literal["average", "closest"] = "average",
    method: Literal["open3d", "meshlab", "meshlib"] = "open3d",
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Decimate by snapping vertices to a voxel grid and welding each cell to one vertex.

    The one decimation scheme that is *naturally* parallel: there is no priority queue and no
    sequential dependence anywhere, so the whole thing is a handful of kernel launches whatever the
    mesh size. Every vertex is binned into a cell of width ``voxel_size``, each occupied cell
    becomes a single output vertex, faces are remapped onto those, and the faces that collapsed
    (two or three corners in the same cell) or repeat another face with the same winding are
    dropped. A face and its reversed twin are both kept, as both libraries keep them.

    ``method`` names the grid and the mean, two of them after the library they reproduce:

    - ``"open3d"`` (default) is Open3D's ``simplify_vertex_clustering``: cells of exactly
      ``voxel_size``, anchored half a cell below the bounding box, and a cell's mean over its
      vertices.
    - ``"meshlab"`` is MeshLab's ``meshing_decimation_clustering``: the bounding box grown by one
      ``voxel_size`` on every side and split into ``floor(extent / voxel_size)`` cells per axis, so
      each cell is stretched a little to fit it, and a cell's mean over its face corners (a vertex
      counts once per face on it). Its vertices alone are MeshLab's
      ``generate_sampling_clustered_vertex`` with the same ``contraction``.
    - ``"meshlib"`` is that library's vertex grid sampling: the bounding box of the vertices on a
      face, split into ``ceil(extent / voxel_size)`` cells per axis (at most 1024, so a
      ``voxel_size`` under ``extent / 1024`` widens the cells along that axis) stretched to fit it
      exactly, with a vertex on the box's maximum in the last cell. The grid, the cell of each
      vertex and its distance to the cell centre are all formed in ``float32``, one rounding per
      operation, so with ``contraction="closest"`` the output vertices are exactly the vertices a
      serial single-precision grid sampling keeps, on both devices. Its mean is over face corners,
      as for ``"meshlab"``. An axis the box is flat along has one cell.

    !!! warning "This does not preserve topology"
        Two sheets of the surface that pass within ``voxel_size`` of each other get welded
        together, and a thin feature narrower than a cell disappears. That is the *point* of the
        algorithm — it is a resampling, not a simplification — but it means the result can be
        non-manifold even when the input is not. Use
        [`isotropic_remesh`][ordito.remesh.isotropic_remesh] when the topology matters and
        [`quadric_decimate`][ordito.remesh.quadric_decimate] when a face budget does.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    voxel_size
        Cell width. Defaults to ``1 %`` of the bounding-box diagonal, matching MeshLab's
        ``threshold`` default of ``1 %``. Larger cells decimate harder.
    contraction
        How each cell picks its output position:

        - ``"average"`` (default) — the cell's mean, which is Open3D's
          ``SimplificationContraction.Average`` and MeshLab's ``'Average'``. Smooths slightly and
          cannot land off the input's convex hull.
        - ``"closest"`` — the input vertex nearest the cell centre, which is MeshLab's
          ``'Closest to center'``. Keeps every output vertex *on* the input surface, so it is the
          right choice when the positions must stay exact (ties break to the lowest index). Under
          ``method="meshlab"`` and ``"meshlib"`` only vertices on a face are candidates.

        The contraction moves vertices only: the cells, and so the faces, are the same for both.
    method
        ``"open3d"``, ``"meshlab"`` or ``"meshlib"``: which grid and mean, as above.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` one position per occupied cell that still carries a face, compacted
        from index zero.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat triangle index buffer, free of collapsed and duplicate faces.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Under ``contraction="average"`` an output
        vertex averages its cell's input vertices with the weights its position was formed with
        (each vertex once under ``method="open3d"``, once per face on it under the other two), so
        carrying the positions reproduces the output vertices, and its representative is the
        cell's heaviest vertex, the lowest-numbered on a tie; under ``"closest"`` it is a copy of
        the vertex kept. An output face comes from the input face whose winding it keeps.

    Raises
    ------
    ValueError
        If ``voxel_size`` is not positive, or ``contraction`` or ``method`` is not one of its
        names.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`quadric_decimate`][ordito.remesh.quadric_decimate]
        The other way to simplify: a face budget and a quadric error metric, rather than a voxel
        size.
    [`isotropic_remesh`][ordito.remesh.isotropic_remesh]
    [`ordito.repair.remove_duplicated_vertices`][ordito.repair.remove_duplicated_vertices]
    [`ordito.grouping.unique_faces`][ordito.grouping.unique_faces]
    [`ordito.voxels.voxel_down_sample`][ordito.voxels.voxel_down_sample]

    Notes
    -----
    Cells whose every face collapsed are dropped from the output, where the libraries keep them
    as unreferenced vertices. So the faces agree exactly and the vertex counts can differ by the
    number of such cells — usually zero, and never in a way that changes the surface. On a closed
    surface sampled several vertices to a cell none is lost; a strip narrower than ``voxel_size``
    can lose every face, and so every cell.

    Under ``method="open3d"`` the binning is
    [`ordito.voxels.cell_indices`][ordito.voxels.cell_indices]' cell assignment. Each output face
    keeps the winding and starting corner of its representative, the lowest-numbered input face
    welding onto it. The output order follows the
    [`deterministic`][ordito.config.deterministic] setting: with it on, vertices are numbered in
    the order of each cell's lowest-numbered input vertex and faces in the order of their
    representatives, the same on every call and device; with it off, both come in the order the
    parallel pass reaches them, which can change from one call to the next. Both libraries return
    vertices and faces in hash order, so the meshes agree up to numbering.

    The cell means of ``contraction="average"`` follow the
    [`deterministic`][ordito.config.deterministic] setting: with it on they are added in one fixed
    order and repeat bit for bit on CUDA; with it off they are added in arrival order, which can
    move their last bits from one call to the next. ``"closest"`` repeats either way.

    Examples
    --------
    Welding a sphere's vertices into cells of width 0.25 leaves far fewer faces:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    new_vertices, new_faces = od.remesh.cluster_decimate(vertices, faces, voxel_size=0.25)
    print(faces.size // 3, new_faces.size // 3)  # 1280 464
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if contraction not in ("average", "closest"):
        raise ValueError(f"contraction must be 'average' or 'closest', got {contraction!r}")
    if method not in ("open3d", "meshlab", "meshlib"):
        raise ValueError(f"method must be 'open3d', 'meshlab' or 'meshlib', got {method!r}")

    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    if n_vertices == 0 or n_faces == 0:
        if return_provenance:
            return (
                _launch.clone(vertices),
                _launch.clone(faces),
                od.interpolation.Provenance.identity(n_vertices, n_faces, device),
            )
        return _launch.clone(vertices), _launch.clone(faces)

    origin, cell_widths, inverse_widths, cell_bound = _cluster_grid(
        vertices, faces, voxel_size, method
    )
    inverse_size = wp.vec3(*inverse_widths)
    cell_max = wp.vec3i(*(count - 1 for count in cell_bound))
    radix = max(cell_bound)
    bound = wp.uint64(radix)
    cell_mask = kernel_grouping.hash_table_mask(n_vertices)
    face_mask = kernel_grouping.hash_table_mask(n_faces)
    n_cells = cell_mask + 1
    # Three ``-1``-filled tables in one allocation: the cell table (a vertex index per cluster),
    # each cluster's state (unreferenced, kept, then its output vertex) and the face table (the
    # first occurrence of each distinct surviving face).
    tables = _launch.full(2 * n_cells + face_mask + 1, -1, dtype=wp.int32, device=device)
    cell_table = odt.as_dense(tables[:n_cells])
    cell_rank = odt.as_dense(tables[n_cells : 2 * n_cells])
    face_table = odt.as_dense(tables[2 * n_cells :])
    # Every vertex's cluster, then the distinct surviving faces' table slots.
    scratch = _launch.empty(n_vertices + n_faces, dtype=wp.int32, device=device)
    vertex_cell = odt.as_dense(scratch[:n_vertices])
    face_slots = odt.as_dense(scratch[n_vertices:])
    average = contraction == "average"
    # What a cell's representative is taken over: its vertices (Open3D), or the face corners in it
    # (MeshLab's mean weighs a vertex by its faces, and its closest vertex is one on a face; the
    # box-fitted grid's box and candidates are the vertices on a face too).
    corner_items = method != "open3d"
    n_items = faces.size if corner_items else n_vertices
    # Under the deterministic setting the mean is not scattered: each item is staged with its
    # output vertex for a stable sort, and every cell's run is added in one fixed order
    # (``_cluster_sorted_means``, whose count of long runs rides behind the two counts).
    # Under the deterministic setting the output is numbered from the input's own numbering
    # rather than arrival order: a kept cell by its smallest vertex, a face by its smallest
    # representative, through one scan each of per-vertex and per-face flags (zeroed ahead of the
    # counters, in one allocation; empty views with it off, when the arrival cursors number both).
    deterministic = is_deterministic()
    ordered = average and deterministic
    n_counters = 3 if ordered else 2
    n_vertex_flags = n_vertices if deterministic else 0
    n_flags = n_vertex_flags + (n_faces if deterministic else 0)
    zeroed = _launch.zeros(n_flags + n_counters, dtype=wp.int32, device=device)
    vertex_flags = _launch.view(zeroed, 0, n_vertex_flags)
    face_flags = _launch.view(zeroed, n_vertex_flags, n_flags)
    counters = _launch.view(zeroed, n_flags, n_flags + n_counters)
    _launch.launch(
        kernel_remesh.cluster_insert_vertices,
        dim=n_vertices,
        inputs=[
            vertices,
            origin,
            inverse_size,
            cell_max,
            bound,
            wp.int32(cell_mask),
            wp.int32(deterministic),
            cell_table,
        ],
        outputs=[vertex_cell],
        device=device,
    )
    # Welding can map two distinct input faces onto the same triple, which would leave a duplicated
    # face rather than a manifold one, so the face dedup is part of the algorithm rather than
    # polish. It happens here, before any count is read, in a table of surviving faces only: at a
    # coarse voxel size nearly every face collapses, and a collapsed face never enters it.
    _launch.launch(
        kernel_remesh.cluster_mark_faces,
        dim=n_faces,
        inputs=[
            faces,
            vertex_cell,
            cell_table,
            wp.int32(face_mask),
            wp.int32(deterministic),
            cell_rank,
            face_table,
            counters,
        ],
        outputs=[vertex_flags, face_slots],
        device=device,
    )
    # The two counts size both outputs, so they come back together, in one copy; nothing after
    # this reads the host.
    n_kept, n_unique = read_values(counters, 0, 2)
    if n_kept == 0:
        empty_vertices = _launch.empty(0, dtype=wp.vec3, device=device)
        empty_faces = _launch.empty(0, dtype=wp.int32, device=device)
        if return_provenance:
            return (
                empty_vertices,
                empty_faces,
                od.interpolation.Provenance.from_clusters(
                    _launch.full(n_vertices, -1, dtype=wp.int32, device=device),
                    0,
                    _launch.empty(0, dtype=wp.int32, device=device),
                    n_faces,
                ),
            )
        return empty_vertices, empty_faces
    if deterministic:
        _launch.array_scan(vertex_flags, vertex_flags, inclusive=True)
        _launch.launch(
            kernel_remesh.cluster_rank_cells,
            dim=n_vertices,
            inputs=[vertex_cell, cell_table, vertex_flags],
            outputs=[cell_rank],
            device=device,
        )
    # From here two launches: the representatives' gather (and the faces' flags) over the ranks,
    # and the output vertices and faces. The ordered mean stages its own sort in ``counts`` and
    # writes the output vertices before the second.
    scattered = average and not ordered
    sums = _launch.zeros(n_kept if scattered else 0, dtype=wp.vec3, device=device)
    counts = (
        _launch.empty(4 * n_items, dtype=wp.int32, device=device)
        if ordered
        else _launch.zeros(n_kept if average else 0, dtype=wp.int32, device=device)
    )
    closest = _launch.full(0 if average else n_kept, INT64_MAX, dtype=wp.int64, device=device)
    mode = (
        kernel_remesh.CLUSTER_AVERAGE_SORTED
        if ordered
        else kernel_remesh.CLUSTER_AVERAGE
        if average
        else kernel_remesh.CLUSTER_CLOSEST_UNFUSED
        if method == "meshlib"
        else kernel_remesh.CLUSTER_CLOSEST
    )
    _launch.launch(
        kernel_remesh.cluster_gather_and_face_flags,
        dim=max(n_items, n_unique),
        inputs=[
            faces,
            vertex_cell,
            cell_rank,
            vertices,
            origin,
            inverse_size,
            cell_max,
            wp.vec3(*cell_widths),
            mode,
            wp.int32(corner_items),
            face_table,
            face_slots,
            wp.int32(n_unique),
            wp.int32(n_kept),
        ],
        outputs=[sums, counts, closest, face_flags],
        device=device,
    )
    if deterministic:
        _launch.array_scan(face_flags, face_flags, inclusive=True)
    kept_vertices = _launch.empty(n_kept, dtype=wp.vec3, device=device)
    out_faces = _launch.empty(3 * n_unique, dtype=wp.int32, device=device)
    # Each output face's representative input face, in the emitted order.
    face_index = (
        _launch.empty(n_unique, dtype=wp.int32, device=device)
        if return_provenance
        else _launch.view(zeroed, 0, 0)
    )
    if ordered:
        _cluster_sorted_means(vertices, counts, counters, n_kept, kept_vertices)
    _launch.launch(
        kernel_remesh.cluster_emit,
        dim=max(n_kept, n_unique),
        inputs=[
            faces,
            vertex_cell,
            cell_rank,
            face_table,
            face_slots,
            face_flags,
            wp.int32(n_unique),
            vertices,
            mode,
            sums,
            counts,
            closest,
        ],
        outputs=[kept_vertices, out_faces, face_index],
        device=device,
    )
    if not return_provenance:
        return kept_vertices, out_faces
    if not average:
        sources = _launch.empty(n_kept, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_remesh.cluster_closest_sources,
            dim=n_kept,
            inputs=[closest],
            outputs=[sources],
            device=device,
        )
        provenance = od.interpolation.Provenance(sources, face_index, None, n_vertices, n_faces)
        return kept_vertices, out_faces, provenance
    targets = _launch.empty(n_vertices, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.cluster_vertex_targets,
        dim=n_vertices,
        inputs=[vertex_cell, cell_rank],
        outputs=[targets],
        device=device,
    )
    provenance = od.interpolation.Provenance.from_clusters(targets, n_kept, face_index, n_faces)
    if corner_items:
        # The corner mean ``"meshlab"`` and ``"meshlib"`` place a cell's vertex at: the rows
        # reweighted in place by each member's face-corner count, where ``from_clusters`` averages
        # the members equally; the representative is then the member on the most faces.
        operator = provenance.vertex_operator
        assert operator is not None  # ``from_clusters`` always builds one
        corner_count = _launch.zeros(n_vertices, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_scatter.count_occurrences,
            dim=faces.size,
            inputs=[faces, corner_count],
            device=device,
        )
        n_rows = int(operator.nrow)
        if n_rows > 0:
            _launch.launch(
                kernel_remesh.cluster_corner_weights,
                dim=n_rows,
                inputs=[operator.offsets, operator.columns, corner_count],
                outputs=[operator.values],
                device=device,
            )
        provenance = provenance._replace(
            vertex_index=od.interpolation.operator_representatives(operator)
        )
    return kept_vertices, out_faces, provenance


def _cluster_grid(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], voxel_size: float | None, method: str
) -> tuple[wp.vec3, tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]:
    """
    ``cluster_decimate``'s grid: origin, cell width and its inverse per axis, and cell counts.

    The origin is derived, so every cell coordinate is non-negative and below its axis's count;
    the largest count is the radix the cell keys are packed in. Open3D's grid is
    [`voxels.resolve_voxel_grid`][ordito.voxels.resolve_voxel_grid]'s, the one definition shared
    with ``ordito.voxels`` so the two modules cannot drift on the cell size or on Open3D's half-cell
    anchor. MeshLab's grows the bounding box by one cell on every side and divides each axis into
    ``floor(extent / voxel_size)`` equal cells (vcg's ``Clustering::Init``), so its cells are a
    little wider than ``voxel_size`` and differ per axis. Both bound every cell strictly, so their
    counts are the one bound on all three axes.
    """
    if method == "open3d":
        voxel_size, origin, cell_bound = od.voxels.resolve_voxel_grid(
            vertices, voxel_size, caller="cluster_decimate", return_cell_bound=True
        )
        inverse = 1.0 / voxel_size
        return (
            origin,
            (voxel_size, voxel_size, voxel_size),
            (inverse, inverse, inverse),
            (cell_bound, cell_bound, cell_bound),
        )
    if method == "meshlib":
        return _box_fitted_grid(vertices, faces, voxel_size)
    lower, upper = od.bounds.aabb(vertices)
    voxel_size, _origin = od.voxels.resolve_voxel_grid(
        vertices, voxel_size, bounds=(lower, upper), caller="cluster_decimate"
    )
    low, high = odt.vec3_floats(lower), odt.vec3_floats(upper)
    extents = [high[axis] - low[axis] + 2.0 * voxel_size for axis in range(3)]
    counts = [max(math.floor(extent / voxel_size), 1) for extent in extents]
    widths = (extents[0] / counts[0], extents[1] / counts[1], extents[2] / counts[2])
    origin = wp.vec3(*(low[axis] - voxel_size for axis in range(3)))
    # One cell of slack over the largest count, for the float32 rounding of the cell kernel.
    bound = max(counts) + 1
    inverse = (1.0 / widths[0], 1.0 / widths[1], 1.0 / widths[2])
    return origin, widths, inverse, (bound, bound, bound)


def _box_fitted_grid(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], voxel_size: float | None
) -> tuple[wp.vec3, tuple[float, float, float], tuple[float, float, float], tuple[int, int, int]]:
    """
    ``cluster_decimate``'s box-fitted grid: the faces' bounding box split into whole cells.

    Each axis takes ``ceil(extent / voxel_size)`` cells, at most ``_BOX_FITTED_MAX_CELLS`` and at
    least one, stretched to fit the box exactly. Every quantity is formed in ``float32`` as the
    kernels round it, so the cell a vertex falls in and the centre it is measured against are
    those of the same grid built in single precision. An axis the box is flat along has one cell
    of width zero, its inverse zero, so every vertex sits at that cell's centre along it.
    """
    # Only the vertices on a face span the box: an unreferenced vertex is binned (clamped into a
    # border cell) but never a candidate. The box is folded over the face corners in place, not
    # over a gathered copy of their positions (a ``vec3`` a corner).
    device = vertices.device
    corners = _launch.full(6, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_gathered_chunked,
        dim=kernel_reduce.chunks_1d(faces.size),
        inputs=[vertices, faces, corners],
        device=device,
    )
    # The box sizes the grid; slots 3..5 hold the negated upper corner.
    lower_and_negated_upper = read_values(corners, 0, 6)
    lower = wp.vec3(*lower_and_negated_upper[:3])
    upper = wp.vec3(*(-value for value in lower_and_negated_upper[3:]))
    # ``vertices`` stands in for the corners: with a box given, only the cloud's emptiness is read,
    # and neither is empty here.
    voxel_size, _origin = od.voxels.resolve_voxel_grid(
        vertices, voxel_size, bounds=(lower, upper), caller="cluster_decimate"
    )
    # Host arithmetic over three axes, in the kernels' own float32.
    low = np.array(odt.vec3_floats(lower), dtype=np.float32)
    extent = np.array(odt.vec3_floats(upper), dtype=np.float32) - low
    counts = np.clip(np.ceil(extent / np.float32(voxel_size)), 1, _BOX_FITTED_MAX_CELLS)
    widths = extent / counts.astype(np.float32)
    flat = widths == 0
    inverse = np.float32(1.0) / np.where(flat, np.float32(1.0), widths)
    inverse[flat] = 0
    return (
        wp.vec3(*low.tolist()),
        (float(widths[0]), float(widths[1]), float(widths[2])),
        (float(inverse[0]), float(inverse[1]), float(inverse[2])),
        (int(counts[0]), int(counts[1]), int(counts[2])),
    )


def _cluster_sorted_means(
    vertices: wp.array[wp.vec3],
    staged: wp.array[wp.int32],
    counters: wp.array[wp.int32],
    n_kept: int,
    out_vertices: wp.array[wp.vec3],
) -> None:
    """
    ``cluster_decimate``'s cell means added in one fixed order, into ``out_vertices``.

    ``staged`` is ``(4 * n_items,)``: each item's output vertex (``n_kept`` when no face keeps its
    cell) and then, from ``2 * n_items``, its vertex, the stable sort's double-width keys and
    payload. An item is a vertex or a face corner (``cluster_decimate``'s ``method``). The sort
    lists every cell's items in ascending order; a short run is added by one thread and a long one
    by a block (``kernel_scatter.sorted_run_sums``), whose list is kept in the sort's free
    second half of the keys and counted at ``counters[2]``.
    """
    device = vertices.device
    n_items = staged.size // 4
    # Keys run to ``n_kept``, the unreferenced vertices' sentinel.
    _launch.radix_sort_pairs(
        odt.as_dense(staged[: 2 * n_items]),
        odt.as_dense(staged[2 * n_items :]),
        count=n_items,
        end_bit=_launch.key_bits(n_kept + 1),
    )
    sorted_clusters = odt.as_dense(staged[:n_items])
    sorted_vertices = odt.as_dense(staged[2 * n_items : 3 * n_items])
    heavy_count = odt.as_dense(counters[2:])
    heavy = odt.as_dense(staged[n_items : 2 * n_items])
    _launch.launch(
        kernel_scatter.sorted_run_sums,
        dim=n_kept,
        inputs=[
            vertices,
            sorted_clusters,
            sorted_vertices,
            kernel_scatter.SORTED_RUN_SERIAL_MAX,
            True,
        ],
        outputs=[out_vertices, heavy_count, heavy],
        device=device,
    )
    # At most this many runs are longer than the serial bound, and a grid this wide strides them.
    n_blocks = min(
        n_kept,
        n_items // (kernel_scatter.SORTED_RUN_SERIAL_MAX + 1),
        kernel_scatter.HEAVY_RUN_BLOCKS,
    )
    if n_blocks > 0:
        _launch.launch_tiled(
            kernel_scatter.heavy_run_sums,
            dim=n_blocks,
            inputs=[vertices, sorted_clusters, sorted_vertices, heavy_count, heavy, n_blocks, True],
            outputs=[out_vertices],
            device=device,
            block_dim=kernel_scatter.HEAVY_RUN_BLOCK_DIM,
        )


@overload
def quadric_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_faces: int | None = ...,
    target_ratio: float | None = ...,
    feature_angle: float = ...,
    min_face_quality: float = ...,
    max_iter: int = ...,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def quadric_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_faces: int | None = ...,
    target_ratio: float | None = ...,
    feature_angle: float = ...,
    min_face_quality: float = ...,
    max_iter: int = ...,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def quadric_decimate(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    target_faces: int | None = None,
    target_ratio: float | None = None,
    feature_angle: float = 180.0,
    min_face_quality: float = 0.0,
    max_iter: int = 100,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """

    Simplify to a target face count by quadric-error edge collapses (Garland-Heckbert).

    The decimation to reach for when the requirement is a **face budget** rather than an edge
    length: [`isotropic_remesh`][ordito.remesh.isotropic_remesh] targets a length and
    [`cluster_decimate`][ordito.remesh.cluster_decimate] a voxel size, and neither lets a caller
    ask for "this mesh at 10 % of its triangles". This does, and it is the method every comparable
    library exposes for the purpose (MeshLab's ``meshing_decimation_quadric_edge_collapse``,
    ``igl.decimate``, Open3D's ``simplify_quadric_decimation``).

    Each vertex accumulates the area-weighted plane quadrics of its incident faces, and a boundary
    vertex also the plane through each of its boundary edges perpendicular to the edge's face; the
    cost of collapsing an edge is the residual of the summed quadric at its own minimizer, which is
    also where the surviving vertex is placed. Cheap collapses are the ones that barely move the
    surface, so the flat regions go first and the sharp features last -- the quadric alone keeps a
    crease, which is why no feature has to be frozen by default.


    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions on the target device. Never mutated.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    target_faces
        Desired face count. Mutually exclusive with ``target_ratio``; exactly one must be given.
        A value at or above the input count collapses nothing, but still returns an independent
        copy with the same compaction and provenance every other target gets — see Returns.
    target_ratio
        Desired face count as a fraction of the input's, so ``0.1`` is MeshLab's usual "10 %". Must
        be in ``(0, 1]``.
    feature_angle
        Dihedral angle in **degrees** above which an interior edge is frozen as a feature, as in
        [`isotropic_remesh`][ordito.remesh.isotropic_remesh]: corners stay put, a crease vertex
        only collapses along a boundary edge, and a crease is never dragged off it. The default,
        180, freezes no interior edge -- boundary edges are always kept on the boundary -- which is
        what igl, Open3D and MeshLab do. A smaller angle trades reach for preservation: the
        dihedral angles of a coarsened surface grow, so on a scan an angle of 30 stops the
        decimation near a tenth of the input whatever the target.
    min_face_quality
        Triangle-quality floor, as a mean ratio in ``[0, 1]`` (1 for an equilateral triangle, see
        [`face_quality`][ordito.triangles.face_quality]): a collapse may not take a face
        from a mean ratio at or above it to one below it. A face already below the floor is
        ignored, so an input's own slivers never stall the decimation. The default, 0, disables
        the guard. ``0.1`` raises the worst output triangles several-fold at large reductions
        (they are needles along the rims of holes, which keep the input's density while the
        surface around them coarsens) for a slightly larger mean deviation from the input.
    max_iter
        Cap on collapse passes. Each pass commits a conflict-free independent set, so a large
        reduction needs many; the loop also stops early once the target is met or a pass commits
        nothing.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` simplified vertex positions on ``vertices.device``, compacted from
        index zero.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat triangle index buffer. The count is ``target_faces`` whenever
        the target is reachable (one face below it at most, when a single interior collapse is
        all that is left); it stops above the target when every remaining edge fails the link
        condition, the normal-flip guard, the thin-part rule or the ``feature_angle`` rule -- see
        Notes. Read the returned count rather than assuming it.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. A collapse merges input vertices, so each
        output vertex averages the input vertices that collapsed into it and its representative is
        the lowest-numbered of them; an input vertex no output face references (one that was
        already unreferenced) is in none. A collapse only deletes faces and never creates one, so
        every output face has exactly one source face.

    Raises
    ------
    ValueError
        If neither or both of ``target_faces`` / ``target_ratio`` is given, ``target_faces`` is
        negative, ``target_ratio`` is outside ``(0, 1]``, or ``min_face_quality`` is outside
        ``[0, 1]``.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`cluster_decimate`][ordito.remesh.cluster_decimate]
    [`isotropic_remesh`][ordito.remesh.isotropic_remesh]
    [`ordito.repair.collapse_small_triangles`][ordito.repair.collapse_small_triangles]

    Notes
    -----
    **This is a batched-parallel greedy method, not the textbook serial one, and the difference is
    visible in the output.** Textbook QEM pops one edge at a time from a global priority queue,
    which is inherently sequential. Here each pass scores every edge, keeps the cheapest half as
    candidates, and commits an *independent set* of them: two collapses may commit together only
    if neither has an endpoint in the other's closed 1-rings, which is exactly when applying them
    together equals applying them one after the other. Within a neighbourhood the cheaper collapse
    wins -- the lock key orders candidates by a coarse cost bucket before a hash -- so the result
    follows the serial queue's preference locally while the passes stay parallel. The sequence of
    collapses still differs from a serial run's and the resulting triangulation is not the same
    mesh, so compare the two by deviation from the input rather than by equality.

    A pass commits **several independent sets against one scoring**, not one. Rebuilding the
    geometry between rounds is comparatively expensive, so the pass retires only the candidates
    the previous round's commits invalidated -- those that conflict with a committed collapse --
    and runs another round until one finds nothing new. That round loop runs **entirely on
    device**, as one ``wp.capture_while`` graph.

    The per-pass rebuild cost is dominated by the number of launches it issues rather than by the
    mesh size, which is why one edge grouping answers the feature classification, the incidence
    and both adjacencies, and why ``_DecimationBuffers`` replays the whole rebuild as one captured
    graph with fixed-width buffers and live sizes carried in a device array. Read that class before
    changing anything here. ``return_provenance`` costs nothing when off and next to nothing when
    on: the two provenance maps are folded per pass by two launches and one copy, and the branch is
    evaluated when the pass is *issued*, so the captured graph does not contain it.

    Five consequences to plan around:

    - **The budget is counted in faces.** A pass may remove the whole remaining surplus, cheapest
      collapses first, charging two faces for an interior collapse and one for a boundary one, so
      the target is met exactly rather than approached by passes that each remove a single face.
    - **A boundary vertex also carries the plane through each of its boundary edges.** Without it
      a rim vertex's quadric is nearly singular in the direction off the rim, collapses there cost
      nothing, and the minimizer can slide a rim vertex far off the surface.
    - Every collapse is also checked against a **normal-flip guard**: an incident face whose normal
      would turn too far vetoes it. That is what keeps the output free of the inverted,
      self-intersecting triangles an unguarded quadric method produces at high reduction ratios,
      and it is deliberately not exposed as a keyword -- see ``COLLAPSE_MIN_NORMAL_DOT`` in
      ``kernels/remesh.py``.
    - **A thin part is kept as two sheets.** A collapse whose endpoints' surroundings face opposite
      ways -- across the two sides of a thin plate, or the two walls of a narrow slit -- is
      refused, unless it removes a sliver. Without that rule a thin part is welded onto its
      mid-surface and then shrinks away, since a doubly covered sheet costs a quadric nothing to
      retract.
    - **The output is reproducible run to run on either device**: each vertex quadric is summed
      over its faces in a fixed order, so every cost, every tie between equal costs and every
      placement repeats. Three sums are the exception on CUDA with
      [`is_deterministic`][ordito.config.is_deterministic] off: a vertex with more than 64
      incident faces, one where three or more boundary edges meet, and the facing directions the
      thin-part rule compares take whatever order the pass's atomics produced. With it on those
      three repeat too, and so does the whole output. The CPU and CUDA devices need not agree with
      each other: the GPU contracts floating-point expressions differently.

    Examples
    --------
    Decimating a sphere of 1 280 faces to a budget of 200:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=3)
    new_vertices, new_faces = od.remesh.quadric_decimate(vertices, faces, target_faces=200)
    print(new_faces.size // 3 <= 200)  # True
    print(od.validation.is_watertight(new_vertices, new_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    n_faces = faces.size // 3
    if (target_faces is None) == (target_ratio is None):
        raise ValueError("pass exactly one of target_faces and target_ratio")
    if target_faces is not None:
        if target_faces < 0:
            raise ValueError(f"target_faces must be non-negative, got {target_faces}")
        target = int(target_faces)
    else:
        assert target_ratio is not None
        if not 0.0 < target_ratio <= 1.0:
            raise ValueError(f"target_ratio must be in (0, 1], got {target_ratio}")
        target = math.ceil(target_ratio * n_faces)
    if not 0.0 <= min_face_quality <= 1.0:
        msg = f"min_face_quality must be in [0, 1], got {min_face_quality}"
        raise ValueError(msg)

    if n_faces == 0 or target >= n_faces:
        # Nothing to collapse, but the *output* contract still holds: vertices compacted from index
        # zero, and ``vertex_index`` reporting -1 for an input vertex no output face references.
        # Returning the buffer verbatim with an identity map would make the shape of the answer
        # depend on whether the target happened to clear the input's face count -- a caller sweeping
        # a ratio would see an already-unreferenced vertex appear and disappear across that
        # boundary. It is the answer ``_DecimationBuffers``' per-pass compaction gives: survivors
        # in order and the referenced vertices kept in index order.
        kept_vertices, kept_faces, remap = od.repair.remove_unreferenced_vertices(vertices, faces)
        if not return_provenance:
            return kept_vertices, kept_faces
        return (
            kept_vertices,
            kept_faces,
            od.interpolation.Provenance.from_clusters(
                remap, kept_vertices.size, od.array.arange(n_faces, device=faces.device), n_faces
            ),
        )

    buffers = _DecimationBuffers(
        vertices,
        faces,
        target,
        wp.float32(math.radians(feature_angle)),
        min_face_quality=min_face_quality,
        track_index=return_provenance,
    )
    for _ in range(max_iter):
        if not buffers.run_pass():
            break
    out_vertices, out_faces, face_source = buffers.result()
    if not return_provenance:
        return out_vertices, out_faces
    return (
        out_vertices,
        out_faces,
        od.interpolation.Provenance.from_clusters(
            buffers.vertex_index, out_vertices.size, face_source, n_faces
        ),
    )


class _DecimationBuffers:
    """
    The whole working set of [`quadric_decimate`][ordito.remesh.quadric_decimate], allocated once.

    A decimation pass is dominated by the launches and wrapper calls that rebuild the geometry
    rather than by the device work itself, and that cost barely tracks the mesh size. So the pass is
    issued once against fixed-capacity buffers sized at the pass-0 width, and replayed as a captured
    CUDA graph for every pass after, which pays for no Python at all on replay. On a large mesh the
    device work is what costs, and its passes are issued one by one at the live widths.

    Nothing in a pass reads a count back: every size lives in ``state`` on the device, and each
    kernel stops at the live prefix it reads from there. Nor does a pass allocate, beyond the two
    radix sorts' own scratch -- every buffer is allocated here and the scans are
    [`_ExclusiveScan`][ordito.remesh._ExclusiveScan]s -- because a replayed graph pays for every
    node it holds, and the round loop's conditional body may not allocate at all.
    ``kernels/remesh.py`` lists the pass's launches in order at ``begin_decimation_pass``.

    Padding is carried by a **dummy vertex** at index ``n_vertices`` that every padded face corner
    points at, and the edge buffers keep a **dummy edge slot** at index ``n_edges``; see the kernel
    section in ``kernels/remesh.py`` for why that is enough.

    Attributes
    ----------
    state : wp.array[wp.int32]
        ``[n_faces, n_vertices, n_edges, commits, removed_faces]``, the live prefix lengths and the
        pass's collapse and removed-face counts. The one array the host reads, once per pass, to
        decide whether to run another.
    """

    def __init__(
        self,
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        target: int,
        feature: wp.float32,
        *,
        min_face_quality: float = 0.0,
        track_index: bool = False,
    ) -> None:
        """Allocate at the input's size, which bounds every later pass, and seed the live counts."""
        device = cast("wp.Device", faces.device)
        self._device = device
        self._target = target
        self._feature = feature
        self._min_quality = wp.float32(min_face_quality)
        self._track_index = track_index
        # Read once, so every pass of one call, captured or issued, sums its quadrics one way.
        self._exact = is_deterministic()
        self._graph = None
        # The issued first pass's round loop, recorded on its own; kept until the call ends.
        self._rounds_graph = None
        self._passes = 0
        self._retain: list[object] = []
        self.n_faces = faces.size // 3
        self.n_vertices = vertices.size
        self.n_corners = 3 * self.n_faces
        # The corner keys pack an edge as ``min + max * base``, so every real key is below
        # ``base ** 2`` and the sort need only order that many low bits. The padding sentinel is
        # all ones, so its truncation still sorts at or past every real key -- and a tie can only be
        # with a real key of lower corner index, which the stable sort keeps first either way.
        base = self.n_vertices + 1
        self._key_bits = _launch.key_bits(base * base)

        # The dummy vertex lives one past the capacity, so every per-vertex buffer is one longer.
        v_cap = self.n_vertices + 1
        n = self.n_corners
        # Every unfilled ``int32`` table of the working set in one allocation, cut in the order
        # they are assigned below, followed by the adjacency scan's buffers and the capacity-wide
        # stores the face- and edge-indexed tables are cut from at every width (``_tighten``), so a
        # narrower pass allocates nothing.
        widths = [
            n,
            n,
            v_cap if self._exact else 0,
            1 if self._exact else 0,
            n,
            v_cap,
            v_cap,
            v_cap,
            2 * v_cap + 1,
            2 * v_cap + 1,
            kernel_remesh.COLLAPSE_STATE_SIZE,
            _exclusive_scan_size(2 * v_cap + 1),
            # The ``int32`` entries ``_lay_out_face_tables`` cuts at the full face count.
            self.n_faces + self.n_vertices + _exclusive_scan_size(self.n_faces + self.n_vertices),
        ]
        (
            self._faces_store,
            self._corner_slots_store,
            self._hubs,
            self._hub_count,
            self._remapped_store,
            self._collapse_remap,
            self._feature_count,
            self._locked,
            self._adjacency_counts,
            self._adjacency_offsets,
            self._round_state,
            adjacency_scan_store,
            self._face_int_store,
        ) = _split_buffer(_launch.empty(sum(widths), dtype=wp.int32, device=device), *widths)
        self.vertices = _launch.zeros(v_cap, dtype=wp.vec3, device=device)
        _launch.copy(self.vertices, vertices, count=self.n_vertices)
        _launch.copy(self._faces_store, faces, count=self.n_corners)
        # Allocated holding its seed rather than zeroed and then assigned: the zeroing is
        # discarded and the assign is a second upload of the same bytes. ``[faces, vertices,
        # edges, commits, removed faces]``: the last two are the pass's collapse and removed-face
        # counts, which the pass kernels reach through the ``_count`` view, so the one readback a
        # pass ends with answers both "did it commit anything" and the next pass's size test.
        seed = [self.n_faces, self.n_vertices, 0, 0, 0]
        self.state = _launch.array(seed, dtype=wp.int32, device=device)
        # The host's copy of ``state`` as of the last pass, and before the first its seed, so the
        # first pass reads nothing back to learn what it uploaded.
        self._host_state: list[int] = seed
        self._count = self.state[3:5]

        self._face_quadrics_store = _launch.empty(
            self.n_faces, dtype=kernel_remesh.SymmetricQuadric, device=device
        )
        # Boundary constraint planes per vertex, accumulated by ``count_pass_edges`` and folded
        # and re-zeroed by ``gather_vertex_quadrics`` every pass, so zeroed once here.
        self._boundary_quadrics = _launch.zeros(
            v_cap, dtype=kernel_remesh.SymmetricQuadric, device=device
        )
        # One slot past the flags is the ticket every ``_ExclusiveScan`` of the call shares: each
        # scan's last block re-arms it, and the scans run one after another.
        boundary_flags, self._scan_ticket = _split_buffer(
            _launch.zeros(v_cap + 1, dtype=wp.int32, device=device), v_cap, 1
        )
        self._boundary_flags = boundary_flags
        # ``_hubs`` and ``_hub_count`` are the deterministic setting's list of hub vertices, whose
        # rows ``gather_hub_quadrics`` sums exactly, and its count (cleared every pass by
        # ``count_pass_edges_exact``).
        # Per-vertex state the pass accumulates into or starts from (with ``_collapse_remap``,
        # ``_feature_count`` and ``_locked``); ``begin_decimation_pass`` resets all of it.
        self._positions = _launch.empty(v_cap, dtype=wp.vec3, device=device)
        self._quadrics = _launch.empty(v_cap, dtype=kernel_remesh.SymmetricQuadric, device=device)
        self._min_key = _launch.empty(v_cap, dtype=wp.int64, device=device)
        # ``_adjacency_counts``: vertex-vertex then vertex-face incidence counts, one row per vertex
        # each and a closing zero, so one exclusive scan yields both CSRs' offset tables (see
        # ``kernels/remesh.py``).
        self._adjacency_scan = _exclusive_scan(
            2 * v_cap + 1, self._device, self._scan_ticket, adjacency_scan_store
        )

        # Provenance, only when a caller asked for it: one entry per *input* vertex composed pass by
        # pass, and a column beside the face buffer compacted with it (both inside
        # ``compact_decimation_pass``). Both are fixed width -- the vertex map by construction, the
        # face column because the face buffer is -- so tracking them does not stop the pass being
        # captured; the scratch exists because the compaction cannot read and write one buffer.
        self.vertex_index = (
            od.array.arange(self.n_vertices, device=device)
            if track_index
            else _launch.empty(0, dtype=wp.int32, device=device)
        )
        self._face_source_store = (
            od.array.arange(self.n_faces, device=device)
            if track_index
            else _launch.empty(0, dtype=wp.int32, device=device)
        )
        self._face_source_scratch_store = (
            _launch.empty(self.n_faces, dtype=wp.int32, device=device)
            if track_index
            else _launch.empty(0, dtype=wp.int32, device=device)
        )
        self.face_source = self._face_source_store
        self._face_source_scratch = self._face_source_scratch_store

        # The stores of the edge sort's tables and of the edge-indexed ones, allocated by the first
        # pass that needs them and at the width it has: ``_lay_out_sort_tables`` and
        # ``_lay_out_edge_tables``.
        self._sort_store = _launch.empty(0, dtype=wp.uint64, device=device)
        self._edge_store = _launch.empty(0, dtype=wp.uint64, device=device)
        self.n_edges = 0
        self._lay_out_face_tables(self.n_faces)

    def _lay_out_face_tables(self, faces: int) -> None:
        """
        Narrow every buffer indexed by face or corner to a capacity of ``faces``.

        The live faces are always a prefix of the face buffer and every row past them is the dummy
        triangle, so a narrower capacity is a prefix view of each corner buffer; only the two
        layouts that place something *after* the faces -- the compaction's flags and the scans
        sized by them -- are allocated anew.
        """
        device = self._device
        self.n_faces = faces
        self.n_corners = 3 * faces
        n = self.n_corners
        self.faces = odt.as_dense(self._faces_store[:n])
        self._corner_slots = odt.as_dense(self._corner_slots_store[:n])
        self._face_quadrics = odt.as_dense(self._face_quadrics_store[:faces])
        self._remapped = odt.as_dense(self._remapped_store[:n])
        # The compaction's keep flags, faces first and vertices after, and their one scan.
        flagged = faces + self.n_vertices
        self._compact_flags, compact_store = _split_buffer(
            self._face_int_store, flagged, _exclusive_scan_size(flagged)
        )
        self._compact_scan = _exclusive_scan(flagged, device, self._scan_ticket, compact_store)
        if self._track_index:
            self.face_source = odt.as_dense(self._face_source_store[:faces])
            self._face_source_scratch = odt.as_dense(self._face_source_scratch_store[:faces])

    def _lay_out_sort_tables(self) -> None:
        """Cut what a pass groups its edges by a radix sort with, for the current corner count."""
        device = self._device
        n = self.n_corners
        # Double-width key and payload buffers, as ``radix_sort_pairs`` wants, then the marks of the
        # edges' first corners and their scan.
        widths = (2 * n, n, _exclusive_scan_size(n))
        words = 2 * n + (sum(widths) + 1) // 2
        if self._sort_store.size < words:
            self._sort_store = _launch.empty(words, dtype=wp.uint64, device=device)
        self._keys = _launch.view(self._sort_store, 0, 2 * n)
        self._order, self._starts, start_store = _split_buffer(
            _launch.alias(self._sort_store, wp.int32, 16 * n, sum(widths)), *widths
        )
        self._start_scan = _exclusive_scan(n, device, self._scan_ticket, start_store)

    def _lay_out_edge_tables(self, edges: int) -> None:
        """
        Cut every table indexed by unique edge at a capacity of ``edges``, all from one store.

        An edge collapse removes at least three undirected edges and adds none, so a count one pass
        measured bounds every later one, and a narrower pass allocates nothing.
        """
        device = self._device
        self.n_edges = edges
        words = self._winner_word_count(edges)
        # Every ``int32`` table below, cut in the order they are listed, after the ``int64`` ones.
        widths = (
            2 * edges,
            edges + 1,
            2 * edges + 2,
            2 * edges + self.n_corners,
            edges,
            edges,
            edges,
            edges,
            2 * edges,
            _exclusive_scan_size(words),
            2 * edges,
            2 * edges,
            words,
            3 * edges,
        )
        size = edges + (sum(widths) + 1) // 2
        if self._edge_store.size < size:
            self._edge_store = _launch.empty(size, dtype=wp.uint64, device=device)
        self._lock_key = _launch.alias(self._edge_store, wp.int64, 0, edges)
        (
            unique_edges,
            self._edge_face_count,
            edge_faces,
            self._adjacency,
            self._candidates,
            self._survivor,
            self._removed,
            self._cost_rank,
            self._sort_order,
            winner_scan_store,
            edge_slots,
            sort_keys,
            winner_words,
            target_pos,
        ) = _split_buffer(
            _launch.alias(self._edge_store, wp.int32, 8 * edges, sum(widths)), *widths
        )
        self._unique_edges = odt.as_array2d(unique_edges.reshape((edges, 2)), wp.int32)
        # One row longer than the edge capacity: the dummy slot an overflowing corner lands in
        # (``_edge_face_count`` likewise).
        self._edge_faces = odt.as_array2d(edge_faces.reshape((edges + 1, 2)), wp.int32)
        self._edge_slots = _launch.view_as(edge_slots, wp.vec2i)
        # ``_adjacency``: vertex-vertex entries (two per edge) followed by vertex-face entries (one
        # per corner).
        self._target_pos = _launch.view_as(target_pos, wp.vec3)
        # ``radix_sort_pairs`` wants double-width key and payload buffers (``_sort_order`` too).
        self._sort_keys = _launch.view_as(sort_keys, wp.float32)
        # Two bitmasks of the round's winners in cost order, one word per 32: every winner, and the
        # winners that remove a single face.
        self._winner_words = _launch.view_as(winner_words, wp.uint32)
        self._winner_scan = _exclusive_scan(
            self._winner_words.size, device, self._scan_ticket, winner_scan_store
        )

    @staticmethod
    def _winner_word_count(edges: int) -> int:
        """Return the words of the two winner bitmasks over ``edges`` candidates."""
        return 2 * (-(-edges // 32))

    def run_pass(self) -> bool:
        """
        Run one decimation pass, and report whether another is worth running.

        The first pass is issued -- it is the one that measures the true edge count, which the
        allocation could only bound structurally at ``3 * n_faces`` -- and so is every pass over a
        large mesh, at the live width. The first pass after it over fewer than
        ``_DECIMATION_RECORD_BELOW_FACES`` faces is captured at that narrower width and replayed by
        every pass after it. The one host readback of a recorded pass is here rather than in its
        body, taken after it, and covers the "nothing legal left to collapse" exit of this pass and
        the "target reached" exit of the next.

        Without a conditional-graph device there is nothing to replay, so the width is re-tightened
        every pass instead and the pass is issued: that keeps the CPU path tracking the live mesh
        rather than paying the pass-0 width forever.
        """
        counts = self._host_state
        if int(counts[0]) <= self._target or int(counts[1]) == 0:
            return False
        if self._graph is not None:
            wp.capture_launch(self._graph)
        else:
            self._tighten(int(counts[0]), int(counts[2]))
            if (
                self._passes > 0
                and int(counts[0]) < _DECIMATION_RECORD_BELOW_FACES
                and self._device.is_cuda
                and wp.is_conditional_graph_supported()
            ):
                with scoped_capture(self._device) as capture:
                    self._issue_pass()
                self._graph = capture.graph
                assert self._graph is not None
                wp.capture_launch(self._graph)
            else:
                self._issue_pass()
        self._passes += 1
        self._host_state = [int(value) for value in read_values(self.state, 0, 5)]
        return self._host_state[3] != 0

    def _tighten(self, faces: int, edges: int) -> None:
        """
        Lay out the face- and edge-indexed tables at the bounds the previous pass measured.

        A collapse removes faces and at least three undirected edges and adds neither, so the
        previous pass's counts bound every later one. The allocation can only bound the
        unique-edge count by ``3 * n_faces``, which is 2x the true value on a closed mesh -- and
        every per-edge kernel, the candidate cost sort and each round's scan run at that width. A
        pass that groups its edges by buckets lays its edge tables out itself, at their own count.
        """
        if 0 < faces < self.n_faces:
            self._lay_out_face_tables(faces)
        if self._by_buckets():
            return
        self._lay_out_sort_tables()
        if self.n_edges == 0 or 0 < edges < self.n_edges:
            self._lay_out_edge_tables(edges or self.n_corners)

    def result(self) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32]]:
        """Copy the live prefixes out of the fixed buffers, which is the only place a size leaks."""
        counts = self._host_state
        n_faces, n_vertices = int(counts[0]), int(counts[1])
        vertices = _launch.empty(n_vertices, dtype=wp.vec3, device=self._device)
        faces = _launch.empty(3 * n_faces, dtype=wp.int32, device=self._device)
        if n_vertices > 0:
            _launch.copy(vertices, self.vertices, count=n_vertices)
        if n_faces > 0:
            _launch.copy(faces, self.faces, count=3 * n_faces)
        face_source = _launch.empty(0, dtype=wp.int32, device=self._device)
        if self._track_index:
            face_source = _launch.empty(n_faces, dtype=wp.int32, device=self._device)
            if n_faces > 0:
                _launch.copy(face_source, self.face_source, count=n_faces)
        return vertices, faces, face_source

    def _issue_pass(self) -> None:
        """
        Issue every launch of one pass, in order. Called once, when the graph is captured.

        The views this creates are kept in ``self._retain``. ``warp``'s ``Graph`` references the
        *modules* a captured launch needs but **not its arrays**; the buffers themselves belong to
        this object, and the list costs only a few object references.
        """
        device = self._device
        v_cap = self.n_vertices + 1
        # The buckets take no sort keys, and write every edge's face count outright.
        buckets = self._by_buckets()
        _launch.launch(
            kernel_remesh.begin_decimation_pass,
            dim=max(self.n_faces, 0 if buckets else self.n_edges + 1, 2 * v_cap + 1),
            inputs=[
                self.faces,
                self.vertices,
                self.state,
                wp.uint64(v_cap),
                *(
                    (None, None, None)
                    if buckets
                    else (self._keys, self._order, self._edge_face_count)
                ),
                self._adjacency_counts,
                self._feature_count,
                self._face_quadrics,
                self._locked,
                self._min_key,
                self._collapse_remap,
                self._positions,
                self._compact_flags[self.n_faces :],
                self._round_state,
                self.state,
            ],
            device=device,
        )
        offsets = self._adjacency_offsets
        csr_offsets = odt.as_dense(offsets[: v_cap + 1])
        face_offsets = odt.as_dense(offsets[v_cap:])
        # ``scored``: the CPU device ran the gather and the candidates with the grouping.
        scored = self._group_edges(face_offsets)
        if not scored and self._exact:
            # The two sums the plain gather leaves in arrival order -- a vertex-face row past
            # ``QUADRIC_ORDERED_ROW_MAX`` and three or more boundary planes -- summed exactly.
            _launch.launch(
                kernel_remesh.gather_vertex_quadrics_exact,
                dim=v_cap,
                inputs=[
                    self._face_quadrics,
                    face_offsets,
                    self._adjacency,
                    csr_offsets,
                    self._adjacency,
                    self.vertices,
                    self.faces,
                    self._unique_edges,
                    self._edge_face_count,
                    self._edge_faces,
                    self.state,
                    wp.uint64(v_cap),
                    self._boundary_quadrics,
                    self._boundary_flags,
                ],
                outputs=[self._hubs, self._hub_count, self._quadrics],
                device=device,
            )
            _launch.launch_tiled(
                kernel_remesh.gather_hub_quadrics,
                dim=kernel_remesh.HUB_BLOCKS,
                inputs=[
                    self._hubs,
                    self._hub_count,
                    self._face_quadrics,
                    face_offsets,
                    self._adjacency,
                    self._quadrics,
                ],
                block_dim=kernel_remesh.HUB_BLOCK_DIM,
                device=device,
            )
        elif not scored:
            _launch.launch(
                kernel_remesh.gather_vertex_quadrics,
                dim=v_cap,
                inputs=[
                    self._face_quadrics,
                    face_offsets,
                    self._adjacency,
                    self._boundary_quadrics,
                    self._boundary_flags,
                ],
                outputs=[self._quadrics],
                device=device,
            )
        if not scored:
            _launch.launch(
                kernel_remesh.quadric_collapse_candidates_exact
                if self._exact
                else kernel_remesh.quadric_collapse_candidates,
                dim=self.n_edges,
                inputs=[
                    self._unique_edges,
                    self.vertices,
                    self.faces,
                    self._quadrics,
                    self._feature_count,
                    self._edge_face_count,
                    csr_offsets,
                    self._adjacency,
                    face_offsets,
                    self._adjacency,
                    self.state,
                    self._min_quality,
                    self._candidates,
                    self._removed,
                    self._target_pos,
                    self._sort_keys,
                    self._sort_order,
                    self._lock_key,
                ],
                device=device,
            )

        # Two-stage selection, and both stages matter.
        #
        # Stage one narrows the field to the cheapest *half* of the candidate edges, which is what
        # makes the method quadric-driven. Stage two picks a maximal independent set from those
        # under a lock key that is a coarse cost bucket over a hash -- see ``bucketed_lock_key`` for
        # why neither the cost alone nor a hash alone will do.
        _launch.radix_sort_pairs(self._sort_keys, self._sort_order, count=self.n_edges)
        if device.is_cpu:
            self._issue_pass_tail_serial(csr_offsets)
            self._retain = [offsets, csr_offsets, face_offsets]
            return
        self._select_and_collapse(csr_offsets)
        # Rebuild the face and vertex buffers in place, publishing both new counts to ``state``:
        # the face compaction's ``flatnonzero`` and ``repair.remove_unreferenced_vertices`` with
        # their host readbacks removed, as one inclusive scan over both keep masks and one launch
        # that moves the surviving faces -- already renumbered -- and the surviving vertices
        # together.
        _launch.launch(
            kernel_remesh.remap_and_mark_faces,
            dim=self.n_faces,
            inputs=[self.faces, self._collapse_remap, self._remapped, self._compact_flags],
            device=device,
        )
        _launch_exclusive_scan(self._compact_scan, self._compact_flags)
        if self._track_index:
            # The compaction moves the provenance column with the faces, so it reads a copy.
            _launch.copy(self._face_source_scratch, self.face_source)
        _launch.launch(
            kernel_remesh.compact_decimation_pass,
            dim=max(self.n_faces, self.n_vertices),
            inputs=[
                self._remapped,
                self._positions,
                self._compact_flags,
                self._compact_scan.prefix,
                self._compact_scan.chunk_offsets,
                wp.int32(self.n_vertices),
                self._collapse_remap,
                self._face_source_scratch,
                self.vertex_index,
            ],
            outputs=[self.faces, self.vertices, self.face_source, self.state],
            device=device,
        )
        self._retain = [offsets, csr_offsets, face_offsets]

    def _issue_pass_tail_serial(self, csr_offsets: wp.array[wp.int32]) -> None:
        """
        Issue the pass from its candidate sort on as one launch: the CPU device's engine.

        The CPU device runs a launch's threads in turn, so ``rank_candidates``, the collapse rounds
        (five launches a round) and the compaction buy it no parallelism; one thread runs them all
        in the same order (``kernel_remesh.quadric_pass_tail``), bit for bit.
        """
        device = self._device
        if self._track_index:
            # The compaction moves the provenance column with the faces, so it reads a copy; no
            # step before it touches the column.
            _launch.copy(self._face_source_scratch, self.face_source)
        _launch.launch(
            kernel_remesh.quadric_pass_tail,
            dim=1,
            inputs=[
                self._sort_order,
                self._sort_keys,
                self._removed,
                csr_offsets,
                self._adjacency,
                self._target_pos,
                self._edge_face_count,
                wp.int32(self._target),
                wp.int32(_QUADRIC_ROUNDS),
                wp.int32(self.n_edges),
                wp.int32(max(self.n_edges, self.n_vertices + 1)),
                wp.int32(max(self.n_faces, self.n_vertices)),
                wp.int32(self.n_vertices),
                self._face_source_scratch,
                self._candidates,
                self._cost_rank,
                self._lock_key,
                self._survivor,
                self._min_key,
                self._winner_words,
                self._winner_scan.prefix,
                self._winner_scan.chunk_totals,
                self._winner_scan.chunk_offsets,
                self._locked,
                self._count,
                self._round_state,
                self._collapse_remap,
                self._positions,
                self._remapped,
                self._compact_flags,
                self._compact_scan.prefix,
                self._compact_scan.chunk_totals,
                self._compact_scan.chunk_offsets,
                self.vertex_index,
                self.faces,
                self.vertices,
                self.state,
            ],
            outputs=[self.face_source],
            device=device,
        )

    def _group_edges(self, face_offsets: wp.array[wp.int32]) -> bool:
        """
        Group the live face corners into unique edges and build the pass's adjacency, readback-free.

        The same edges as [`_edge_incidence`][ordito.remesh._edge_incidence] -- and in the same
        ascending-key order, which the lock keys depend on -- from one radix sort; plus, from the
        same launches, the per-vertex feature counts, the vertex-vertex and vertex-face CSRs and the
        vertex quadrics, into the shared offset table ``_adjacency_offsets``, whose first
        ``n_vertices + 2`` entries index the vertex-vertex rows and whose remainder,
        ``face_offsets``, indexes the vertex-face rows.

        Returns whether the pass's scoring (the vertex quadrics and the collapse candidates) ran
        too: on the CPU device, which runs this in one launch, with the deterministic setting off.
        """
        device = self._device
        n = self.n_corners
        v_cap = self.n_vertices + 1
        if self._by_buckets():
            if self._emit_bucketed_edges():
                self._count_edges()
                return False
            # A hub, or a mesh in no index order: ``begin_decimation_pass`` wrote no keys.
            self._lay_out_sort_tables()
            self._lay_out_edge_tables(self.n_edges or n)
            _launch.zero_(self._edge_face_count)
            _launch.launch(
                kernel_adjacency.face_edge_keys_and_order,
                dim=self.n_faces,
                inputs=[self.faces, wp.uint64(v_cap), self._keys, self._order],
                device=device,
            )
        _launch.radix_sort_pairs(self._keys, self._order, count=n, end_bit=self._key_bits)
        if device.is_cpu:
            # The CPU device runs a launch's threads in turn: one thread runs the launches and
            # scans below, in the same order (``kernel_remesh.quadric_pass_head``), bit for bit.
            _launch.launch(
                kernel_remesh.quadric_pass_head,
                dim=1,
                inputs=[
                    self._keys,
                    self._order,
                    self.vertices,
                    self.faces,
                    self._feature,
                    wp.int32(self.n_edges),
                    wp.int32(v_cap),
                    wp.int32(1 if self._exact else 0),
                    wp.int32(max(n, 2 * v_cap + 1)),
                    self._starts,
                    self._start_scan.prefix,
                    self._start_scan.chunk_totals,
                    self._start_scan.chunk_offsets,
                    self._unique_edges,
                    self._edge_face_count,
                    self._edge_faces,
                    self._adjacency_counts,
                    self._corner_slots,
                    self._feature_count,
                    self._edge_slots,
                    self._boundary_quadrics,
                    self._boundary_flags,
                    self._hub_count,
                    self._adjacency_scan.prefix,
                    self._adjacency_scan.chunk_totals,
                    self._adjacency_scan.chunk_offsets,
                    self.state,
                    wp.int32(0 if self._exact else 1),
                    self._min_quality,
                    face_offsets,
                    self._face_quadrics,
                    self._quadrics,
                    self._candidates,
                    self._removed,
                    self._target_pos,
                    self._sort_keys,
                    self._sort_order,
                    self._lock_key,
                ],
                outputs=[self._adjacency, self._adjacency_offsets],
                device=device,
            )
            return not self._exact
        _launch.launch(
            kernel_remesh.mark_unique_edge_starts,
            dim=n,
            inputs=[self._keys, self.state, self._starts],
            device=device,
        )
        _launch_exclusive_scan(self._start_scan, self._starts)
        _launch.launch(
            kernel_remesh.emit_pass_edges,
            dim=n,
            inputs=[
                self.faces,
                self._order,
                self._starts,
                self._start_scan.prefix,
                self._start_scan.chunk_offsets,
                self.state,
                wp.int32(self.n_edges),
                wp.int32(v_cap),
                self._unique_edges,
                self._edge_face_count,
                self._edge_faces,
                self._adjacency_counts,
                self._corner_slots,
                self.state,
            ],
            device=device,
        )
        self._count_edges()
        return False

    def _by_buckets(self) -> bool:
        """Whether the pass being issued groups its edges by buckets: a CUDA one, not recorded."""
        return self._device.is_cuda and self.n_faces >= _DECIMATION_RECORD_BELOW_FACES

    def _emit_bucketed_edges(self) -> bool:  # cuda only
        """Write the pass's edge tables off its edges' buckets, or return ``False`` untouched."""
        v_cap = self.n_vertices + 1
        ends, edges, findings = _split_buffer(
            _launch.zeros(2 * v_cap + 4, dtype=wp.int32, device=self._device),
            v_cap + 1,
            v_cap + 1,
            2,
        )
        buckets = _launch.empty(self.n_corners, dtype=wp.vec2i, device=self._device)
        if not mark_edge_buckets(
            self.faces, v_cap, ends, findings, buckets, edges, check_first=True
        ):
            return False
        # Readback: the edge count, which every table below and every launch over the edges takes.
        self._lay_out_edge_tables(int(read_scalar(edges, -1)))
        _launch.launch(
            kernel_remesh.emit_bucketed_pass_edges,
            dim=self.n_corners,
            inputs=[self.faces, ends, buckets, edges, wp.int32(v_cap)],
            outputs=[
                self._unique_edges,
                self._edge_face_count,
                self._edge_faces,
                self._adjacency_counts,
                self._corner_slots,
                self.state,
            ],
            device=self._device,
        )
        return True

    def _count_edges(self) -> None:  # cuda only
        """Count what every edge of the pass adds to its ends, and fill the two adjacencies."""
        device = self._device
        n = self.n_corners
        v_cap = self.n_vertices + 1
        counts = [
            self.vertices,
            self.faces,
            self._unique_edges,
            self._edge_face_count,
            self._edge_faces,
            self.state,
            self._feature,
            self._feature_count,
            self._adjacency_counts,
            self._edge_slots,
            self._boundary_quadrics,
            self._boundary_flags,
        ]
        if self._exact:
            # Each boundary vertex's flag counts its boundary edges, and the hub list is cleared.
            _launch.launch(
                kernel_remesh.count_pass_edges_exact,
                dim=self.n_edges,
                inputs=[*counts, self._hub_count],
                device=device,
            )
        else:
            _launch.launch(
                kernel_remesh.count_pass_edges, dim=self.n_edges, inputs=counts, device=device
            )
        _launch_exclusive_scan(self._adjacency_scan, self._adjacency_counts)
        _launch.launch(
            kernel_remesh.scatter_pass_adjacency,
            dim=max(n, 2 * v_cap + 1),
            inputs=[
                self.faces,
                self._unique_edges,
                self._edge_slots,
                self._corner_slots,
                self._adjacency_scan.prefix,
                self._adjacency_scan.chunk_offsets,
                self.state,
                wp.int32(v_cap),
                self._adjacency,
                self._adjacency_offsets,
            ],
            device=device,
        )

    def _select_and_collapse(self, csr_offsets: wp.array[wp.int32]) -> None:  # cuda only
        """
        Run the pass's rounds, ranking the candidates by cost only where the ranks decide anything.

        They only decide which winners a face budget trims, and writing them walks the edges in no
        order. So a large mesh's pass with a surplus few passes remove runs its rounds without, and
        runs on from where they stopped with the ranks if a round overshoots the budget
        (``COLLAPSE_NEEDS_ORDER``).
        """
        device = self._device
        live = self._host_state[0]
        asked = int(kernel_remesh.COLLAPSE_NEEDS_ORDER)
        if self._by_buckets() and live - self._target > live // _DECIMATION_SURPLUS_SHARE:
            self._run_collapse_rounds(csr_offsets, None)
            # Host readback: whether a round stopped for the ranks.
            if int(read_scalar(self._round_state, asked)) == 0:
                return
            _launch.launch(
                kernel_remesh.resume_collapse_rounds,
                dim=1,
                outputs=[self._round_state],
                device=device,
            )
        _launch.launch(
            kernel_remesh.rank_candidates,
            dim=self.n_edges,
            inputs=[self._sort_order],
            outputs=[self._cost_rank],
            device=device,
        )
        self._run_collapse_rounds(csr_offsets, self._cost_rank)

    def _run_collapse_rounds(  # cuda only
        self, csr_offsets: wp.array[wp.int32], rank: wp.array[wp.int32] | None
    ) -> None:
        """
        Commit independent sets of collapses against one scoring, until a round finds nothing new.

        Everything the loop decides with lives in device arrays -- the pass's face count in
        ``state``, and ``_round_state``, the shared round-loop state (``kernels/array.py``'s
        ``LOOP_ROUND`` / ``LOOP_CONDITION``) with slots appended for the commits and removed faces
        so far -- so the body holds no host readback and the whole loop is a single
        ``wp.capture_while`` node, nested as an inner ``while`` node of the pass graph the caller
        is capturing.

        A round is four launches and a scan: restore-and-claim, the win test, a scan of the
        winners' flags that ranks them by cost, the commit up to the face budget (which also marks
        the committed collapses' neighbourhoods and re-arms the claim keys), and the loop test.
        Every round runs the identical body, which is what makes one graph enough: on the first
        round ``locked`` is all-zero and the restore is the candidate list unchanged, and on the
        last the locks and re-armed keys are scratch nobody reads again. A budget-exhausted pass
        stops the way a saturated one does -- nothing commits, and ``end_collapse_round`` sees no
        progress.

        The issued first pass records the loop on its own and launches it once on a
        conditional-graph device, rather than letting ``wp.capture_while`` run it from the host,
        which reads and synchronizes on the condition every round and issues every launch again:
        the same device work, five launches recorded instead of five a round, and no host
        synchronization. The CPU device does not come here: it runs every round inside one
        launch (``_issue_pass_tail_serial``).
        """
        device = self._device
        m = self.n_edges
        width = max(m, self.n_vertices + 1)

        def round_body() -> None:
            _launch.launch(
                kernel_remesh.drop_locked_and_claim,
                dim=max(m, self._winner_words.size),
                inputs=[
                    self._candidates,
                    self._removed,
                    self._lock_key,
                    csr_offsets,
                    self._adjacency,
                    self._locked,
                    self._sort_order,
                    self._sort_keys,
                    self.state,
                    self._round_state,
                    self._survivor,
                    self._min_key,
                    self._winner_words,
                ],
                device=device,
            )
            _launch.launch(
                kernel_remesh.mark_collapse_winners,
                dim=m,
                inputs=[
                    self._survivor,
                    self._removed,
                    self._lock_key,
                    self._min_key,
                    self._edge_face_count,
                    rank,
                    self._survivor,
                    self._winner_words,
                ],
                device=device,
            )
            _launch_exclusive_scan(self._winner_scan, self._winner_words, words=True)
            _launch.launch(
                kernel_remesh.commit_budgeted_collapses,
                dim=width,
                inputs=[
                    self._survivor,
                    self._removed,
                    self._target_pos,
                    self._edge_face_count,
                    rank,
                    self._winner_words,
                    self._winner_scan.prefix,
                    self._winner_scan.chunk_offsets,
                    csr_offsets,
                    self._adjacency,
                    self.state,
                    wp.int32(self._target),
                    self._round_state,
                    self._collapse_remap,
                    self._positions,
                    self._count,
                    self._locked,
                    self._min_key,
                ],
                device=device,
            )
            _launch.launch(
                kernel_remesh.end_collapse_round,
                dim=1,
                inputs=[wp.int32(_QUADRIC_ROUNDS), self._count, self._round_state],
                device=device,
            )

        condition = odt.as_dense(self._round_state[kernel_array.LOOP_CONDITION_VIEW])
        if device.is_cuda and not device.is_capturing and wp.is_conditional_graph_supported():
            with scoped_capture(device) as capture:
                wp.capture_while(condition, round_body)
            self._rounds_graph = capture.graph
            assert self._rounds_graph is not None
            wp.capture_launch(self._rounds_graph)
        else:
            wp.capture_while(condition, round_body)


class _ExclusiveScan(NamedTuple):
    """
    An exclusive scan of a fixed-length ``int32`` buffer that allocates nothing when it runs.

    ``wp.utils.array_scan`` allocates its scratch on every call, which a ``wp.capture_while`` body
    may not do and which adds a memory node to any other captured graph. This one owns its
    buffers: ``scan_chunks_exclusive`` scans each ``SCAN_CHUNK`` into ``prefix`` and publishes the
    chunk totals, and its last block to finish scans those into ``chunk_offsets``. The result is
    split between the two -- a kernel reads entry ``i`` as
    ``kernel_remesh.scanned_prefix(prefix, chunk_offsets, i)``.

    ``ticket`` is a zeroed ``int32`` slot the last block draws on and re-arms, so scans that run
    one after another may share it. Laid out by [`_exclusive_scan`][ordito.remesh._exclusive_scan]
    and run by [`_launch_exclusive_scan`][ordito.remesh._launch_exclusive_scan].
    """

    prefix: wp.array[wp.int32]
    chunk_totals: wp.array[wp.int32]
    chunk_offsets: wp.array[wp.int32]
    ticket: wp.array[wp.int32]
    device: wp.Device


def _exclusive_scan(
    n: int, device: wp.Device, ticket: wp.array[wp.int32], storage: wp.array[wp.int32]
) -> _ExclusiveScan:
    """
    Lay out the scan of an ``n``-element buffer on ``device`` in ``storage``.

    ``storage`` holds ``_exclusive_scan_size(n)`` entries; ``ticket`` is the shared last-block slot.
    """
    chunks = _scan_chunks(n)
    prefix, chunk_totals, chunk_offsets = _split_buffer(storage, n, chunks, chunks)
    return _ExclusiveScan(prefix, chunk_totals, chunk_offsets, ticket, device)


def _exclusive_scan_size(n: int) -> int:
    """Return the ``int32`` entries the scan of an ``n``-element buffer holds."""
    return n + 2 * _scan_chunks(n)


def _scan_chunks(n: int) -> int:
    """Return the ``SCAN_CHUNK`` chunks an ``n``-element scan is cut into."""
    return max(1, -(-n // int(kernel_remesh.SCAN_CHUNK)))


def _launch_exclusive_scan(
    scan: _ExclusiveScan, values: wp.array[wp.int32] | wp.array[wp.uint32], *, words: bool = False
) -> None:
    """
    Scan ``values``, which must have the length ``scan`` was laid out for.

    With ``words`` the input is a ``uint32`` bitmask and the scan is of its words' set-bit counts.
    """
    _launch.launch_tiled(
        kernel_remesh.scan_word_counts_exclusive if words else kernel_remesh.scan_chunks_exclusive,
        dim=[scan.chunk_totals.size],
        inputs=[values, scan.ticket, scan.prefix, scan.chunk_totals, scan.chunk_offsets],
        block_dim=kernel_remesh.SCAN_BLOCK_DIM,
        device=scan.device,
    )


def flip_to_delaunay(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool] | None = None,
    max_angle_change: float | None = None,
    max_deviation: float | None = None,
    critical_aspect_ratio: float = 1000.0,
    max_iter: int = 100,
) -> wp.array[wp.int32]:
    """
    Improve triangle quality by flipping interior edges toward the Delaunay criterion.

    For every interior edge whose two incident faces are both in ``region``, the shared diagonal
    is flipped when the two angles opposite it sum to more than pi: the local Delaunay test of a
    surface, which on planar input is the empty-circumcircle test. Flips are subject to an
    optional dihedral-angle-change gate and a surface-deviation gate, so they never distort the
    surface. A flip that would fold the two faces onto each other, make a non-convex quadrangle
    or duplicate an existing edge is never made, so an edge around a valence-3 vertex can stay
    non-Delaunay. Rim edges (with a face outside the region, or on the mesh boundary) are never
    flipped. Vertices, face count and region membership are unchanged; only the triangulation of
    the region is rewritten.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    region
        ``(n_faces,)`` mask; only edges interior to the ``True`` faces are flippable. ``None``
        treats the whole mesh as flippable.
    max_angle_change
        Maximum dihedral-angle change (radians) a flip may introduce. ``None`` disables the gate.
    max_deviation
        Maximum surface deviation a flip may introduce. ``None`` disables the gate.
    critical_aspect_ratio
        Triangle aspect ratio above which the dihedral-angle gate is lifted, so degenerate
        triangles can still be repaired.
    max_iter
        Maximum number of parallel flip passes.

    Returns
    -------
    wp.array[wp.int32]
        ``(3 * n_faces,)`` flat face buffer with the region re-triangulated, on ``faces.device`` (a
        copy; the input is not modified).

    Raises
    ------
    ValueError
        If ``region`` is given and is not length ``n_faces``.
    RuntimeError
        If ``vertices``, ``faces`` and ``region`` are not all on one device.

    See Also
    --------
    [`flip_by_objective`][ordito.remesh.flip_by_objective]
        The same flip engine with a shape or flatness predicate in front of it instead of the
        Delone test.
    [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]
    [`delaunay_triangulation`][ordito.reconstruction.delaunay_triangulation]
    [`face_adjacency`][ordito.adjacency.face_adjacency]

    Examples
    --------
    A flat rhombus split along its long diagonal ``0-2`` into two obtuse triangles; the flip
    moves the diagonal to the short one, ``1-3``:

    ```python
    import warp as wp

    import ordito as od

    vertices = wp.array(
        [[-1.0, 0.0, 0.0], [0.0, -0.3, 0.0], [1.0, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=wp.vec3
    )
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    new_faces = od.remesh.flip_to_delaunay(vertices, faces)
    rows = new_faces.numpy().reshape(-1, 3).tolist()
    print(sorted(sorted(row) for row in rows))  # [[0, 1, 3], [1, 2, 3]]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, region=region)
    setup = _flip_setup(faces, region, vertices.size)
    if setup is None:
        return _launch.clone(faces)
    out_faces, n_vertices, region_flags = setup
    gates = _flip_gates(max_angle_change, max_deviation, critical_aspect_ratio)
    launch = _delone_candidates(
        vertices, out_faces, region_flags, gates, kernel_remesh.DELONE_CRITERION_ANGLE
    )
    _flip_interior_edges(out_faces, n_vertices, launch, max_iter)
    return out_faces


_OBJECTIVE_QUALITY_METRICS = ("radius_ratio", "area_max_side", "mean_ratio")


def flip_by_objective(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    objective: Literal["planarity", "t_vertex"] = "planarity",
    region: wp.array[wp.bool] | None = None,
    planar_angle: float = 1.0,
    metric: Literal["radius_ratio", "area_max_side", "mean_ratio"] = "area_max_side",
    aspect_threshold: float = 40.0,
    max_iter: int = 100,
) -> wp.array[wp.int32]:
    """
    Flip interior edges to optimize triangle shape, instead of the Delone test.

    Runs the same parallel flip engine as [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] —
    independent-set selection over the face adjacency, iterated until no edge is a candidate — with
    a different predicate at the front: MeshLab's ``meshing_edge_flip_by_planar_optimization`` and
    ``meshing_remove_t_vertices`` rules.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions. Never modified — only the triangulation changes.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    objective
        Which predicate to flip on:

        - ``"planarity"`` (default) — **shape only, surface preserved.** A quad is eligible when its
          two triangles meet within ``planar_angle`` of flat, and its diagonal is flipped when doing
          so raises the ``metric`` score of the *worse* of the two triangles. Because the quad is
          near-planar to begin with, the rewrite is a retriangulation and not a deformation. This is
          the one to reach for after any operation that leaves thin triangles across a flat region.
        - ``"t_vertex"`` — **slivers only.** A quad is eligible only when one of its two triangles
          is a sliver whose longest edge is the diagonal: that edge over the height onto it exceeds
          ``aspect_threshold``; the diagonal is then flipped if that raises the worse
          height-over-longest-edge of the two.
          A T-vertex — a vertex sitting in the interior of a neighbouring edge — is exactly what
          produces such a sliver, which is why this is the repair for one; see
          [`flip_t_vertices`][ordito.repair.flip_t_vertices] for the wrapper that says so.
          ``planar_angle`` and ``metric`` are ignored.
    region
        ``(n_faces,)`` mask; only edges interior to the ``True`` faces are flippable. ``None``
        treats the whole mesh as flippable.
    planar_angle
        Planarity tolerance in **degrees** for ``objective="planarity"``: a quad whose dihedral
        exceeds it is left alone. MeshLab's ``pthreshold``, whose default of ``1`` is this one. Must
        be in ``[0, 180]``.
    metric
        Which [`face_quality`][ordito.triangles.face_quality] measure ``objective="planarity"``
        maximizes. Only the three larger-is-better shape measures are accepted — ``"aspect_ratio"``
        runs the other way and ``"area"`` is not a shape measure at all. MeshLab's ``planartype``,
        whose default ``'area/max side'`` is this one.
    aspect_threshold
        Sliver threshold for ``objective="t_vertex"``, as a longest edge over the height onto it
        (see above). MeshLab's ``meshing_remove_t_vertices`` threshold, whose default of ``40`` is
        this one. Must be positive.
    max_iter
        Maximum number of parallel flip passes. Each pass commits a conflict-free independent set,
        so a mesh needing many local rewrites needs several.

    Returns
    -------
    wp.array[wp.int32]
        ``(3 * n_faces,)`` flat face buffer with the region re-triangulated, on ``faces.device`` (a
        copy; the input is not modified).

    Raises
    ------
    ValueError
        If ``objective`` or ``metric`` is unknown, ``planar_angle`` is outside ``[0, 180]``, or
        ``region`` has the wrong length.
    RuntimeError
        If ``vertices``, ``faces`` and ``region`` are not all on one device.

    See Also
    --------
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]
    [`ordito.triangles.face_quality`][ordito.triangles.face_quality]
    [`isotropic_remesh`][ordito.remesh.isotropic_remesh]

    Notes
    -----
    A quad whose two diagonals score *equally* — every quad of a regular grid — would flip back and
    forth forever, one pass each way, so a flip must beat the incumbent by a relative ``1e-6``
    rather than merely tie it. That margin is what makes ``max_iter`` a safety net rather than the
    normal stopping condition.

    Examples
    --------
    A flat rhombus split along its long diagonal ``0-2`` into two obtuse triangles; the flip
    moves the diagonal to the short one, ``1-3``:

    ```python
    import warp as wp

    import ordito as od

    vertices = wp.array(
        [[-1.0, 0.0, 0.0], [0.0, -0.3, 0.0], [1.0, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=wp.vec3
    )
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    new_faces = od.remesh.flip_by_objective(vertices, faces, objective="planarity")
    rows = new_faces.numpy().reshape(-1, 3).tolist()
    print(sorted(sorted(row) for row in rows))  # [[0, 1, 3], [1, 2, 3]]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, region=region)
    if objective not in ("planarity", "t_vertex"):
        raise ValueError(f"objective must be 'planarity' or 't_vertex', got {objective!r}")
    if aspect_threshold <= 0.0:
        raise ValueError(f"aspect_threshold must be positive, got {aspect_threshold}")
    if metric not in _OBJECTIVE_QUALITY_METRICS:
        raise ValueError(
            f"metric must be one of {list(_OBJECTIVE_QUALITY_METRICS)}, got {metric!r}"
        )
    if not 0.0 <= planar_angle <= 180.0:
        raise ValueError(f"planar_angle must be in [0, 180] degrees, got {planar_angle}")

    device = faces.device
    setup = _flip_setup(faces, region, vertices.size)
    if setup is None:
        return _launch.clone(faces)
    out_faces, n_vertices, region_flags = setup

    objective_flag = {
        "planarity": kernel_remesh.OBJECTIVE_PLANARITY,
        "t_vertex": kernel_remesh.OBJECTIVE_T_VERTEX,
    }[objective]
    metric_flag = od.triangles._QUALITY_METRICS[metric]  # pyright: ignore[reportPrivateUsage]
    # The gate is on the dihedral's cosine so the kernel needs no inverse trigonometry.
    planar_cos = wp.float32(math.cos(math.radians(planar_angle)))

    def launch(
        round_state: wp.array[wp.int32],
        adjacency: odt.Array2dInt32,
        adjacency_edges: odt.Array2dInt32,
        unshared: odt.Array2dInt32,
        sorted_keys: wp.array[wp.uint64],
        changed_edges: wp.array[wp.uint64],
        changed_mask: wp.int32,
        key_base: wp.uint64,
        out_flip: wp.array[wp.bool],
        out_quad: odt.Array2dInt32,
        settled: wp.array[wp.int32],
        _listed: wp.array[wp.int32] | None,
    ) -> None:
        _launch.launch(
            kernel_remesh.objective_flip_candidates,
            dim=int(adjacency.shape[0]),
            inputs=[
                round_state,
                vertices,
                out_faces,
                adjacency,
                adjacency_edges,
                unshared,
                region_flags,
                sorted_keys,
                changed_edges,
                changed_mask,
                key_base,
                objective_flag,
                metric_flag,
                planar_cos,
                wp.float32(aspect_threshold),
                settled,
                out_flip,
                out_quad,
            ],
            device=device,
        )

    _flip_interior_edges(out_faces, n_vertices, launch, max_iter)
    return out_faces


def _flip_setup(
    faces: wp.array[wp.int32], region: wp.array[wp.bool] | None, n_vertices: int
) -> tuple[wp.array[wp.int32], int, wp.array[wp.int32] | None] | None:
    """
    Working face buffer, vertex count and per-face region flags shared by the two flip drivers.

    Both [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] and
    [`flip_by_objective`][ordito.remesh.flip_by_objective] flip in place on a clone of the input
    and gate every candidate on the same ``int32`` region mask, which is ``None`` -- the whole
    mesh, to the candidate kernels -- when the caller named no region.

    Parameters
    ----------
    faces
        Length-``3 * n_faces`` ``wp.int32`` flat triangle index buffer.
    region
        Optional length-``n_faces`` ``wp.bool`` mask restricting which faces may flip.
    n_vertices
        The vertex count, ``len(vertices)``: the radix of the flip loop's edge keys, which the
        faces' indices must stay below (``_flip_region_faces`` keys the same way).

    Returns
    -------
    tuple[wp.array[wp.int32], int, wp.array[wp.int32] | None] | None
        ``(out_faces, n_vertices, region_flags)``, or ``None`` for an empty mesh.

    Raises
    ------
    ValueError
        If ``region`` is given and is not length ``n_faces``.
    """
    n_faces = faces.size // 3
    if n_faces == 0:
        return None
    if region is not None and region.size != n_faces:
        raise ValueError(f"region must have length n_faces={n_faces}, got {region.size}")

    region_flags = None if region is None else od.array.astype(region, wp.int32)
    return _launch.clone(faces), n_vertices, region_flags


def intrinsic_delaunay(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    epsilon: float = TOLERANCE_MOLLIFY,
    max_iter: int = 100,
    *,
    mates: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.int32], odt.Array2dFloat32, int]:
    """
    Retriangulate to the intrinsic Delaunay triangulation, without moving a vertex.

    Flips edges whose two opposite angles sum past ``pi`` — exactly the edges whose cotangent weight
    is negative — until none is left. The flip is *intrinsic*: the new edge is not a straight line
    in space but the geodesic across the two triangles, and its length comes from unfolding them
    into a plane and measuring the other diagonal. The surface, its vertices and its metric are all
    untouched; only which pairs of vertices count as connected changes, so every operator built from
    the result is a better-behaved operator for the *same* geometry.

    Its practical effect is that the cotangent weights all become non-negative, which is what a
    Laplacian needs to satisfy a maximum principle: no spurious extrema, no negative diffusion, far
    better conditioned solves on a badly-shaped mesh.

    Flips run in parallel rounds, each committing a conflict-free independent set (the same engine
    behind [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]) with the edge-length table carried
    alongside the connectivity.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer. Not modified.
    epsilon
        Mollification margin applied before flipping, relative to the mean edge length: a degenerate
        triangle has no well-defined angles to test.
    max_iter
        Cap on the number of parallel flip rounds.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        seed the flip loop's twin table without pairing the halfedges again. Trusted, not checked.

    Returns
    -------
    intrinsic_faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` connectivity of the intrinsic triangulation, over the same vertices.
    edge_lengths : odt.Array2dFloat32
        ``(n_faces, 3)`` intrinsic edge lengths for those faces, column ``e`` opposite corner ``e``.
    n_flips : int
        How many edges were flipped. Zero means the input was already intrinsically Delaunay.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    Notes
    -----
    Unlike the other flip passes in this module, this one *can* create a second edge between two
    vertices some other edge already connects — intrinsically that is a different geodesic, not a
    duplicate, and the flip loop tracks connectivity through an incrementally-maintained halfedge
    twin table rather than a vertex-pair key, so the two never collide. The one thing that still
    cannot be flipped away is a negative weight on a *boundary* edge: the Delaunay two-opposite-
    angles condition has nothing to compare a boundary edge's one incident angle against, so no
    flip of any kind addresses it. A caller that needs the maximum principle should check the
    weights it got ([`cotmatrix_entries_intrinsic`][ordito.laplacian.cotmatrix_entries_intrinsic])
    rather than inferring them from convergence.

    See Also
    --------
    [`robust_laplacian`][ordito.laplacian.robust_laplacian]
    [`mollify_intrinsic`][ordito.laplacian.mollify_intrinsic]
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]

    Examples
    --------
    A flat rhombus split along its long diagonal ``0-2`` into two obtuse triangles; the flip
    moves the diagonal to the short one, ``1-3``:

    ```python
    import warp as wp

    import ordito as od

    vertices = wp.array(
        [[-1.0, 0.0, 0.0], [0.0, -0.3, 0.0], [1.0, 0.0, 0.0], [0.0, 0.3, 0.0]], dtype=wp.vec3
    )
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    intrinsic_faces, edge_lengths, n_flips = od.remesh.intrinsic_delaunay(vertices, faces)
    print(n_flips)  # 1
    print(edge_lengths.shape)  # (2, 3)
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    lengths, _ = mollify_intrinsic(vertices, faces, epsilon=epsilon)
    if n_faces == 0:
        return _launch.clone(faces), lengths, 0

    n_half = n_faces * 3
    # The one point in this loop where a vertex-pair key is trustworthy: the caller's input is still
    # a simplicial complex, so the twins are the halfedge mates' pairs, derived once. Every later
    # round instead maintains ``twin`` in place, because a flip can make the vertex-pair key
    # ambiguous (see ``kernel_remesh.pair_intrinsic_twins``). The same launch copies the faces
    # into the buffer the loop flips in place and arms the claim table for the first round;
    # ``fixup_twin_remap`` re-arms it for every later one.
    if mates is None:
        # Before the loop's tables, which would stand under the pairing's own.
        mates = od.halfedge.halfedge_mates(faces, n_vertices)
    twin = _launch.full(n_half, -1, dtype=wp.int32, device=device)
    # Every other table of the loop in one allocation. ``remap`` is read only where a round wrote
    # it, and carries the candidates' new lengths to the commit first; the face lists are read only
    # up to the count read back.
    # The flipped faces are the caller's, so they are an allocation of their own.
    intrinsic_faces = _launch.empty(n_half, dtype=wp.int32, device=device)
    face_claim, flip_round, touched, spare, remap = _split_buffer(
        _launch.empty(4 * n_faces + n_half, dtype=wp.int32, device=device),
        n_faces,
        n_faces,
        n_faces,
        n_faces,
        n_half,
    )
    _launch.launch(
        kernel_remesh.pair_intrinsic_twins,
        dim=n_half,
        inputs=[faces, mates],
        outputs=[twin, intrinsic_faces, face_claim, flip_round],
        device=device,
    )
    del mates

    # The faces the running round has claimed, and the flips of every round so far.
    counts = _launch.zeros(2, dtype=wp.int32, device=device)
    active = None
    n_active = n_faces
    for round_index in range(max_iter):
        # A round tests the edges of the faces the last one claimed (every face, the first time)
        # and claims for the ones that must flip: independent-set selection over just the flipping
        # pair -- the kernel's comment says why that is enough here, unlike the vertex-pair-keyed
        # flip loops. Its claimed faces are the round's whole remaining work and the next round's
        # list.
        _launch.launch(
            kernel_remesh.intrinsic_delaunay_candidates,
            dim=3 * n_active,
            inputs=[intrinsic_faces, lengths, twin, active],
            outputs=[remap, face_claim, touched, counts],
            device=device,
        )
        # The stop test and the width of the round's other two launches; when nothing was claimed
        # the total is final, so it comes in the same read.
        n_active, total = (int(value) for value in read_values(counts, 0, 2))
        if n_active == 0:
            return intrinsic_faces, lengths, total
        _launch.launch(
            kernel_remesh.commit_intrinsic_flips,
            dim=n_active,
            inputs=[touched, face_claim, round_index, intrinsic_faces, lengths, twin, remap],
            outputs=[flip_round, counts],
            device=device,
        )
        _launch.launch(
            kernel_remesh.fixup_twin_remap,
            dim=n_active,
            inputs=[touched, flip_round, round_index, remap, twin],
            outputs=[face_claim],
            device=device,
        )
        active, touched, spare = touched, spare, touched
    # The last round's flips have not been read yet.
    return intrinsic_faces, lengths, int(read_scalar(counts, 1))


@overload
def subdivide(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def subdivide(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def subdivide(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Subdivide a mesh by splitting every face into four triangles.

    Each triangle is split by placing a new vertex at the midpoint of each
    edge. The four child triangles share these midpoints and preserve the
    original winding order, matching [`trimesh.remesh.subdivide`][] exactly.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    unique_edges, inverse
        ``(n_edges, 2)`` and ``(3 * n_faces,)`` [`edges_unique`][ordito.edges.edges_unique] pair
        for ``faces`` when the caller holds it --
        [`Trimesh.edges_unique`][ordito.mesh.Trimesh.edges_unique] and
        [`Trimesh.edges_unique_inverse`][ordito.mesh.Trimesh.edges_unique_inverse] -- to spare the
        edge sort. Trusted, not checked. Both must be given together; either being ``None``
        rebuilds them.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_vertices + n_edges,)`` the input vertices followed by one midpoint per unique edge,
        on ``vertices.device``, ``n_edges`` the unique edge count.
    new_faces : wp.array[wp.int32]
        ``(12 * n_faces,)`` flat triangle index buffer, each input face's four children in turn.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: a midpoint interpolates its edge's two
        endpoints, and a child face comes from its parent.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``unique_edges`` and ``inverse`` are not all on one device.

    See Also
    --------
    [`trimesh.remesh.subdivide`][]

    Examples
    --------
    A box's 12 faces become 48, with one new vertex on each of its 18 edges:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    new_vertices, new_faces = od.remesh.subdivide(vertices, faces)
    print(new_vertices.shape, new_faces.shape)  # (26,) (144,)
    ```
    """
    require_same_device(vertices=vertices, faces=faces, unique_edges=unique_edges, inverse=inverse)
    device = vertices.device
    n_vertices = vertices.size

    n_faces = faces.size // 3
    if n_faces == 0:
        # Cloned, not aliased: every other entry point in this module returns independent buffers,
        # and a caller that mutates a "subdivided" mesh must not reach back into its own input.
        if return_provenance:
            return (
                _launch.clone(vertices),
                _launch.clone(faces),
                od.interpolation.Provenance.identity(n_vertices, n_faces, device),
            )
        return _launch.clone(vertices), _launch.clone(faces)

    if unique_edges is None or inverse is None:
        unique_edges, inverse = _edges_unique(faces, n_vertices)
    n_unique = int(unique_edges.shape[0])

    # One buffer sized for its final use: the originals copied into the prefix and one midpoint per
    # unique edge written straight into the tail -- new vertex ``n_vertices + e`` belongs to unique
    # edge ``e``, so shifting the corner -> edge map by ``n_vertices`` is the whole index
    # translation the face table needs. Both are written by one launch.
    new_vertices = _launch.empty(n_vertices + n_unique, dtype=wp.vec3, device=device)
    new_faces = _launch.empty(n_faces * 12, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.subdivide_mesh,
        # A face a thread on the CPU, a child triangle a thread on CUDA.
        dim=max(n_vertices + n_unique, n_faces if wp.get_device(device).is_cpu else 4 * n_faces),
        inputs=[vertices, faces, unique_edges, inverse],
        outputs=[new_vertices, new_faces],
        device=device,
    )
    if not return_provenance:
        return new_vertices, new_faces
    # The originals, then each unique edge's midpoint; a face's four children follow it.
    return (
        new_vertices,
        new_faces,
        od.interpolation.Provenance.from_edge_points(
            n_vertices, unique_edges, od.array.arange_repeat(4 * n_faces, 4, device), n_faces
        ),
    )


@overload
def subdivide_loop(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    return_provenance: Literal[False] = False,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def subdivide_loop(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    return_provenance: Literal[True],
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def subdivide_loop(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    return_provenance: bool = False,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """

    Subdivide a mesh with one pass of Loop subdivision.

    Same 1-to-4 split as [`subdivide`][ordito.remesh.subdivide] -- identical face table, identical
    index layout -- but the positions are the smooth Loop stencils rather than midpoints, so the
    surface is *approximated* instead of interpolated: original vertices move, and repeated
    application converges to a C² limit surface (C¹ at irregular vertices).

    - **Odd (edge) vertices**, one per unique edge: ``3/8`` on each endpoint and ``1/8`` on each of
      the two vertices opposite the edge. A boundary edge takes the midpoint instead.
    - **Even (original) vertices**, interior: ``(1 - n * beta) * v + beta * sum(ring)`` with
      **Warren's** ``beta`` -- ``3/16`` at valence 3, ``3/(8n)`` above -- which is the variant
      ``igl.loop`` uses, rather than Loop's original trigonometric weight.
    - **Even vertices on a boundary**: ``3/4 * v`` plus ``1/8`` of each of the two neighbours along
      the boundary, with interior neighbours excluded, so a boundary curve subdivides identically
      from either side of a seam.

    The mesh should be edge-manifold. Where it is not, the stencils are not defined and the
    fallbacks are conservative rather than arbitrary: an edge with three or more incident faces
    takes the midpoint rule, and a vertex where one or three-plus boundary edges meet -- or one with
    no edges at all -- keeps its position.


    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] whose
        ``vertex_operator`` is the sparse matrix ``P`` this pass applies, so that
        ``new_vertices == P @ vertices`` and **any** per-vertex attribute is carried through the
        subdivision by the same weights.
    unique_edges, inverse
        ``(n_edges, 2)`` and ``(3 * n_faces,)`` [`edges_unique`][ordito.edges.edges_unique] pair
        for ``faces`` when the caller holds it --
        [`Trimesh.edges_unique`][ordito.mesh.Trimesh.edges_unique] and
        [`Trimesh.edges_unique_inverse`][ordito.mesh.Trimesh.edges_unique_inverse] -- to spare the
        edge sort. Trusted, not checked. Both must be given together; either being ``None``
        rebuilds them.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_vertices + n_edges,)`` positions on ``vertices.device``, ``n_edges`` the unique edge
        count: the ``n_vertices`` relocated originals first and then one vertex per unique edge, so
        the leading ``n_vertices`` rows are the input vertex set *displaced* -- unlike
        ``subdivide``, where that prefix is unchanged.
    new_faces : wp.array[wp.int32]
        ``(12 * n_faces,)`` flat triangle index buffer.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its ``vertex_operator`` is the
        ``(n_vertices + n_edges, n_vertices)`` matrix of Loop weights, one row per output vertex in
        the same layout as ``new_vertices``, every row summing to 1; a vertex's representative is
        itself and an edge vertex's the lower-numbered endpoint of its edge, and a child face comes
        from its parent.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``unique_edges`` and ``inverse`` are not all on one device.

    Notes
    -----
    **Why the provenance carries an operator.** An odd vertex is an affine combination of four
    inputs and an even vertex of its whole 1-ring, so no index map can express where a vertex came
    from, and a float attribute could not otherwise follow this function at all. The operator is
    the standard prolongation object, and it costs nothing unless asked for.

    The operator is assembled from the same three grids and through the same two weight functions
    (``kernels/remesh.loop_odd_weights`` / ``loop_even_weights``) that the position kernels use, so
    the two cannot drift onto different surfaces. It is *not* used to compute the positions -- those
    stay two direct kernels, since a sparse build plus a ``bsr_mv`` would make every
    caller pay for the matrix.

    One pass over each of three grids -- faces, unique edges, vertices -- plus the shared topology.
    Neither stencil needs an ordered 1-ring: the valence and the ring sum come from an atomic pass
    over the *unique* edges, which is the deduplicated neighbour count ``igl::loop`` reads off a
    sorted adjacency list, and the two boundary neighbours are found as the ones joined by boundary
    edges rather than as the ends of that list. Under
    [`is_deterministic`][ordito.config.is_deterministic] each vertex's ring is summed in one fixed
    order instead, for a sort of the edge endpoints and one more pass, so the positions repeat bit
    for bit on CUDA.

    For several passes, call this repeatedly -- that is what ``igl.loop``'s ``number_of_subdivs``
    does internally, and each pass multiplies the face count by four.

    See Also
    --------
    [`subdivide`][ordito.remesh.subdivide]
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size]
    ``igl.loop``

    Examples
    --------
    One Loop pass over an icosahedron adds a vertex per edge and pulls the surface inward,
    toward its smooth limit; the provenance's operator maps the 12 input vertices to the 42 output
    ones:

    ```python
    import ordito as od

    vertices, faces = od.creation.icosahedron()
    new_vertices, new_faces, provenance = od.remesh.subdivide_loop(
        vertices, faces, return_provenance=True
    )
    print(new_vertices.shape, new_faces.shape)  # (42,) (240,)
    print(provenance.vertex_operator.shape)  # (42, 12)
    print(od.measures.volume(new_vertices, new_faces) < od.measures.volume(vertices, faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, unique_edges=unique_edges, inverse=inverse)
    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    if n_faces == 0:
        # No faces means no edges and no relocation, so the pass is the identity -- but it
        # returns independent buffers all the same, as every other entry point here does.
        if return_provenance:
            return (
                _launch.clone(vertices),
                _launch.clone(faces),
                od.interpolation.Provenance.identity(n_vertices, n_faces, device),
            )
        return _launch.clone(vertices), _launch.clone(faces)

    if unique_edges is None or inverse is None:
        unique_edges, inverse = _edges_unique(faces, n_vertices)
    n_unique = int(unique_edges.shape[0])

    # Two zeroed buffers, one per dtype, split into the six accumulators: per unique edge, how many
    # faces carry it and the sum of the vertices opposite it; per vertex, the valence and ring sum
    # and the boundary-edge count and boundary-neighbour sum.
    bounds = [0, n_unique, n_unique + n_vertices, n_unique + 2 * n_vertices]
    counts = _launch.zeros(bounds[-1], dtype=wp.int32, device=device)
    sums = _launch.zeros(bounds[-1], dtype=wp.vec3, device=device)
    edge_face_count, valence, boundary_count = od.array.split(counts, bounds)
    edge_opposite_sum, ring_sum, boundary_sum = od.array.split(sums, bounds)
    # The 1-to-4 face table is written by the same pass over the faces, in ``subdivide``'s
    # layout.
    new_faces = _launch.empty(n_faces * 12, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.loop_edge_opposites,
        dim=n_faces,
        inputs=[vertices, faces, inverse, wp.int32(n_vertices)],
        outputs=[edge_opposite_sum, edge_face_count, new_faces],
        device=device,
    )

    # One buffer sized for its final use, written through two views: the relocated originals in the
    # prefix and the new edge vertices after them, which is the index layout ``subdivide``
    # assumes and the one ``igl.loop`` returns. The edge vertices are written by the ring pass,
    # which has their endpoints in hand.
    new_vertices = _launch.empty(n_vertices + n_unique, dtype=wp.vec3, device=device)
    # Under the deterministic setting the ring pass stores each edge's two ring terms instead of
    # adding them in arrival order, and each vertex's are added over one stable sort of the edge
    # endpoints, in ascending edge order.
    ring_terms = odt.empty_2d((n_unique, 2), wp.vec3, device=device) if is_deterministic() else None
    _launch.launch(
        kernel_remesh.loop_vertex_rings,
        dim=n_unique,
        inputs=[vertices, unique_edges, edge_face_count, edge_opposite_sum],
        outputs=[
            valence,
            ring_sum,
            boundary_count,
            boundary_sum,
            new_vertices[n_vertices:],
            ring_terms,
        ],
        device=device,
    )
    if ring_terms is not None:
        sorted_endpoints, endpoint_order = od.array.sort_and_argsort(
            unique_edges.flatten(), end_bit=_launch.key_bits(n_vertices)
        )
        empty = _launch.empty(0, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_scatter.SUM_SORTED_CORNER_VALUES[wp.vec3],
            dim=n_vertices,
            inputs=[sorted_endpoints, endpoint_order, ring_terms],
            outputs=[ring_sum, empty, empty],
            device=device,
        )
    # The operator's triplets, when asked for: the even self-weights are written by the even
    # position pass below, the rest after it.
    operator_triplets = (
        od.array.triplet_buffers(
            _loop_triplet_count(n_vertices, n_unique, n_faces), wp.float32, device
        )
        if return_provenance
        else None
    )
    _launch.launch(
        kernel_remesh.loop_even_positions,
        dim=n_vertices,
        inputs=[vertices, valence, ring_sum, boundary_count, boundary_sum],
        outputs=[new_vertices[:n_vertices], *(operator_triplets or (None, None, None))],
        device=device,
    )
    if operator_triplets is None:
        return new_vertices, new_faces
    # The rest of the triplets, over the other two grids the positions come from -- unique edges
    # and faces -- into the buffer ``_loop_triplet_count`` sized. ``array.csr_from_triplets`` sums
    # coincident entries, which is what lets the odd rows' 3/8 endpoints (edge grid) and 1/8 wings
    # (face grid) be emitted independently.
    edge_base = n_vertices
    face_base = edge_base + 4 * n_unique
    rows, cols, values = operator_triplets
    _launch.launch(
        kernel_remesh.loop_edge_triplets,
        dim=n_unique,
        inputs=[
            unique_edges,
            edge_face_count,
            valence,
            boundary_count,
            wp.int32(n_vertices),
            wp.int32(edge_base),
            rows,
            cols,
            values,
        ],
        device=device,
    )
    _launch.launch(
        kernel_remesh.loop_opposite_triplets,
        dim=n_faces,
        inputs=[
            faces,
            inverse,
            edge_face_count,
            wp.int32(n_vertices),
            wp.int32(face_base),
            rows,
            cols,
            values,
        ],
        device=device,
    )
    operator = od.array.csr_from_triplets(n_vertices + n_unique, n_vertices, rows, cols, values)
    provenance = od.interpolation.Provenance(
        od.interpolation.operator_representatives(operator),
        od.array.arange_repeat(4 * n_faces, 4, device),
        operator,
        n_vertices,
        n_faces,
    )
    return new_vertices, new_faces, provenance


def _loop_triplet_count(n_vertices: int, n_unique: int, n_faces: int) -> int:
    """Triplet count of one Loop pass's operator: one per vertex, four per edge, three per face."""
    return n_vertices + 4 * n_unique + 3 * n_faces


@overload
def subdivide_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_edge: float | wp.array[wp.float32],
    max_iter: int = 10,
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def subdivide_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_edge: float | wp.array[wp.float32],
    max_iter: int = 10,
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def subdivide_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_edge: float | wp.array[wp.float32],
    max_iter: int = 10,
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Subdivide a mesh until every edge is at most ``max_edge`` long.

    Every edge longer than ``max_edge`` is bisected at a single shared midpoint,
    so the two faces on either side stay in sync and a watertight input stays
    watertight — no T-junctions (cracks) are introduced. Faces already small
    enough are left untouched. Each pass splits every over-long edge once and
    re-triangulates the incident faces with per-face templates (1, 2, or 3 split
    edges; the 2-split quad is cut along its shorter diagonal), iterating until
    no edge exceeds the threshold, matching
    [`trimesh.remesh.subdivide_to_size`][].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    max_edge
        Maximum length of any edge in the result. A **scalar** gives the uniform target; a
        ``(n_vertices,)`` ``wp.float32`` array is a per-vertex **sizing field**, and an edge's own
        target is then the mean of its two endpoints', so the refinement is fine where the field is
        small and coarse where it is large. The field is *extended* to each inserted midpoint as the
        mean of the endpoints it splits, so no resampling is needed between passes and a field that
        satisfies the target cannot be driven past it by a later pass.
    max_iter
        Maximum number of subdivision passes. A ``ValueError`` is raised if the
        mesh still has an over-long edge after this many passes.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` refined vertex positions on ``vertices.device`` (original vertices
        first, then the inserted edge midpoints).
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat buffer of the refined faces.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: an inserted vertex interpolates the input
        vertices of the edge it was split from (a midpoint of midpoints, of several), and an output
        face comes from the input face it was refined from.

    Raises
    ------
    ValueError
        If any edge is still longer than ``max_edge`` after ``max_iter`` passes.
    RuntimeError
        If ``vertices``, ``faces`` and ``max_edge`` are not all on one device.

    See Also
    --------
    [`subdivide`][ordito.remesh.subdivide]
    [`trimesh.remesh.subdivide_to_size`][]

    Examples
    --------
    Refining a unit box until no edge is longer than 0.5:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    new_vertices, new_faces = od.remesh.subdivide_to_size(vertices, faces, 0.5)
    print(od.edges.edges_unique_length(new_vertices, new_faces).numpy().max() <= 0.5)  # True
    print(od.validation.is_watertight(new_vertices, new_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, max_edge=max_edge)
    passes: list[od.interpolation.Provenance] | None = [] if return_provenance else None
    new_vertices, new_faces, index, _grouping = _subdivide_to_size(
        vertices, faces, max_edge, max_iter, index=return_provenance, passes=passes, regroup=False
    )
    if passes is None:
        return new_vertices, new_faces
    assert index is not None  # tracked whenever the provenance is
    provenance = _chained_provenance(
        passes, vertices.size, faces.size // 3, vertices.device, face_index=index
    )
    return new_vertices, new_faces, provenance


def _subdivide_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_edge: float | wp.array[wp.float32],
    max_iter: int,
    *,
    index: bool = True,
    copy: bool = True,
    grouping: tuple[odt.Array2dInt32, wp.array[wp.int32]] | None = None,
    passes: list[od.interpolation.Provenance] | None = None,
    regroup: bool = True,
) -> tuple[
    wp.array[wp.vec3],
    wp.array[wp.int32],
    wp.array[wp.int32] | None,
    tuple[odt.Array2dInt32, wp.array[wp.int32]] | None,
]:
    """
    ``subdivide_to_size`` with its face index and the returned faces' edge grouping.

    The grouping is ``edges_unique``'s ``(unique_edges, inverse)``, which the pass that found
    nothing left to split computed for exactly the faces returned; ``None`` for an empty mesh.
    ``grouping``, when given, is the same pair for the input ``faces``, already in hand from the
    stage before, and the first pass takes it instead of regrouping them.

    ``index=False`` tracks no face index and returns ``None`` in its place. ``copy=False`` returns
    a mesh with nothing to split as the input buffers themselves rather than copies, for a caller
    that copies only before writing in place (``isotropic_remesh``). ``passes``, when a list,
    receives each pass's vertex provenance (with no faces: the face index rides through the split).
    ``regroup=False`` is for a caller with no use for the returned grouping (``None`` then): each
    pass's split tests the edges it makes (``_LengthCheck``), and the loop stops after a split that
    left none too long instead of grouping the result to find nothing to split.
    """
    device = vertices.device
    sizing = max_edge if isinstance(max_edge, wp.array) else None
    max_edge_f = wp.float32(0.0 if isinstance(max_edge, wp.array) else max_edge)

    current_vertices = vertices
    current_faces = faces
    n_faces = faces.size // 3
    face_index = od.array.arange(n_faces, device=device) if index else None

    if n_faces == 0:
        if not copy:
            return vertices, faces, face_index, None
        return _launch.clone(vertices), _launch.clone(faces), face_index, None

    for i in range(max_iter + 1):
        n_vertices = current_vertices.size
        use_sizing = wp.bool(sizing is not None)

        # Flag the edges that are longer than the target length, measuring each where it is tested:
        # over a grouping in hand, or in the emit of the grouping built here (``edges_unique``'s
        # sort), with its tables in one allocation.
        if grouping is None and _groups_by_buckets(current_faces):
            grouping = _edges_unique(current_faces, n_vertices)
        if grouping is not None:
            unique_edges, inverse = grouping
            m = int(unique_edges.shape[0])
            long_mask = _launch.empty(m, dtype=wp.bool, device=device)
            bits = _launch.empty(_long_edge_bits_size(m), dtype=wp.int32, device=device)
            words, counts, word_ranks = _long_edge_bits(bits)
            _launch.launch(
                kernel_remesh.mark_long_edges,
                dim=m,
                inputs=[current_vertices, unique_edges, max_edge_f, sizing, use_sizing],
                outputs=[long_mask, words, counts],
                device=device,
            )
            split_bits, n_split, _m = _rank_long_edge_bits(bits, words, word_ranks)
        else:
            # The tables are sized for the corners, which bound the unique edges, so the edge
            # count comes back with the split count rather than in a readback of its own.
            n = current_faces.size
            key_buffer, order, ranks, _m = _sorted_corner_edges(
                current_faces, n_vertices, read_count=False
            )
            size = _long_edge_bits_size(n)
            unique_rows, inverse, bits = _split_buffer(
                _launch.empty(3 * n + size, dtype=wp.int32, device=device), 2 * n, n, size
            )
            unique_edges = odt.as_array2d(unique_rows.reshape((n, 2)), wp.int32)
            long_mask = _launch.empty(n, dtype=wp.bool, device=device)
            words, counts, word_ranks = _long_edge_bits(bits)
            _launch.launch(
                kernel_remesh.emit_long_edges,
                dim=n,
                inputs=[
                    current_faces,
                    key_buffer,
                    order,
                    ranks,
                    current_vertices,
                    max_edge_f,
                    sizing,
                    use_sizing,
                ],
                outputs=[unique_edges, inverse, long_mask, words, counts],
                device=device,
            )
            split_bits, n_split, m = _rank_long_edge_bits(bits, words, word_ranks)
            unique_edges = odt.as_array2d(
                _launch.view(unique_rows, 0, 2 * m).reshape((m, 2)), wp.int32
            )
            long_mask = _launch.view(long_mask, 0, m)
        grouping = None

        # Every edge is short enough: we are done. The count is already on the host, so the pass
        # that finds nothing to split stops here rather than running a split that only copies.
        if n_split == 0:
            grouping = (unique_edges, inverse)
            break
        # Ran out of passes with over-long edges still present.
        if i >= max_iter:
            raise ValueError("max_iter exceeded!")
        # A sizing field must grow with the vertex buffer, and it is *extended* rather than
        # re-sampled: a midpoint's target is the mean of the endpoints it splits, which is the same
        # value the edge was tested against, so a run of passes cannot drift the field. Computed
        # before the split because it reads the pre-split edge rows.
        # The ranks are taken once above and shared by the sizing extension and the split.
        next_sizing = None
        if sizing is not None:
            # Sized for its final use: the current field copied into the prefix and the new values
            # written straight into the tail, in the same order the split appends the midpoints.
            next_sizing = _launch.empty(sizing.size + n_split, dtype=wp.float32, device=device)
            _launch.launch(
                kernel_remesh.extend_edge_mean_sizing,
                dim=max(sizing.size, int(unique_edges.shape[0])),
                inputs=[sizing, unique_edges, long_mask, *split_bits],
                outputs=[next_sizing],
                device=device,
            )

        if passes is not None:
            # The pass appends one midpoint per long edge, in ascending edge order.
            split_rows = odt.as_array2d(
                od.array.gather(unique_edges, od.array.flatnonzero(long_mask)), wp.int32
            )
            passes.append(
                od.interpolation.Provenance.from_edge_points(
                    n_vertices, split_rows, _launch.empty(0, dtype=wp.int32, device=device), 0
                )
            )
        # ``index`` rides through the split rather than being gathered afterwards.
        check = None if regroup else _LengthCheck(max_edge_f, next_sizing)
        new_vertices, new_faces, new_index, long_left = _split_ranked_edges(
            current_vertices,
            current_faces,
            long_mask,
            None,
            n_split,
            unique_edges,
            inverse,
            face_index,
            face_index,
            None,
            True,
            split_bits=split_bits,
            length_check=check,
        )
        current_vertices, current_faces, face_index, sizing = (
            new_vertices,
            new_faces,
            new_index,
            next_sizing,
        )
        if check is not None and not long_left:
            break

    # Nothing ever split, so ``current_*`` are still the caller's own buffers. Every entry point in
    # this module returns independent ones -- ``subdivide`` says so in as many words -- and a caller
    # that mutates a "subdivided" mesh must not reach back into its own input. Cloning here rather
    # than up front keeps the path that *did* split free, since ``split_edges`` already handed back
    # fresh buffers there.
    if copy and current_vertices is vertices:
        current_vertices, current_faces = _launch.clone(vertices), _launch.clone(faces)
    return current_vertices, current_faces, face_index, grouping


class _LengthCheck(NamedTuple):
    """
    A refinement pass's request that its split test the edges it makes.

    ``max_edge`` and ``sizing`` (the field extended to the new vertices, or ``None``) are the
    targets the next pass would test against; ``_split_ranked_edges`` returns whether any edge of
    its result exceeds its own (``kernels/remesh.emit_size_faces_checked``).
    """

    max_edge: wp.float32
    sizing: wp.array[wp.float32] | None


def _sorted_corner_edges(
    faces: wp.array[wp.int32],
    n_vertices: int,
    keys: tuple[wp.array[wp.uint64], wp.array[wp.int32], int] | None = None,
    *,
    presorted: bool = False,
    read_count: bool = True,
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32], wp.array[wp.int32], int]:
    """
    ``(keys, order, ranks, m)``: the radix sort of every corner's edge key and its run ranks.

    The sort [`edges_unique`][ordito.edges.edges_unique] runs for a non-empty ``faces`` with a
    known ``n_vertices``: ``keys`` and ``order`` are the double-width sort buffers, ``ranks`` the
    inclusive scan of the run starts in the payload's upper half (``ranks[i] - 1`` is the unique
    edge at sorted position ``i``) and ``m`` the unique-edge count, read back. ``keys``, ``(keys,
    order, base)``, are such buffers already holding every corner's key packed against ``base``
    (at least ``n_vertices``) and the identity payload, so the key launch is skipped; any such base
    sorts the corners as ``n_vertices`` does. ``presorted`` says they are sorted already (a flip
    loop's current sort), which skips the sort too. ``read_count=False`` reads nothing back and
    returns ``-1`` for ``m``, for a caller sizing its tables by the corners and reading ``m``
    later with another value (``_rank_long_edge_bits``).
    """
    device = faces.device
    n = faces.size
    if keys is None:
        key_buffer, order = _launch.sort_buffers(n, wp.uint64, device)
        base = _launch.key_radix(n_vertices)
        _launch.launch(
            kernel_adjacency.face_edge_keys_and_order,
            dim=n // 3,
            inputs=[faces, wp.uint64(base), key_buffer, order],
            device=device,
        )
    else:
        key_buffer, order, base = keys
    if not presorted:
        _launch.radix_sort_pairs(key_buffer, order, count=n, end_bit=_launch.key_bits(base * base))
    ranks = _launch.view(order, n, 2 * n)
    _launch.launch(
        kernel_grouping.MARK_SORTED_RUN_STARTS[wp.uint64],
        dim=n,
        inputs=[key_buffer, ranks],
        device=device,
    )
    _launch.array_scan(ranks, ranks, inclusive=True)
    if not read_count:
        return key_buffer, order, ranks, -1
    # The edge count sizes the caller's tables.
    return key_buffer, order, ranks, int(read_scalar(ranks, n - 1))


def _long_edge_bits_size(n: int) -> int:
    """Return the ``int32`` entries of ``_long_edge_bits``' buffer over ``n`` slots."""
    return 2 * ((n + 31) // 32) + 1


def _long_edge_bits(
    buffer: wp.array[wp.int32],
) -> tuple[wp.array[wp.uint32], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Zero a long-edge pass's ranked bitmask in place; return its ``(words, counts, word_ranks)``.

    ``buffer`` (``_long_edge_bits_size`` entries, carved from the pass's other tables, so that
    the pass allocates no more often than its ``int32`` flags did) holds the ``uint32`` words (a
    bit a slot), their set-bit counts and one entry past them, where a corner-bounded emit
    publishes the unique-edge count (``kernels/remesh.publish_unique_edge_count``); ``counts``
    spans the counts and that entry, ``word_ranks`` the counts alone (scanned into the ranks by
    ``_rank_long_edge_bits``). The slots are the unique edges, or the sorted corners that bound
    them.
    """
    n_words = (buffer.size - 1) // 2
    _launch.zero_(buffer)
    words = _launch.view_as(_launch.view(buffer, 0, n_words), wp.uint32)
    counts = _launch.view(buffer, n_words, 2 * n_words + 1)
    return words, counts, _launch.view(counts, 0, n_words)


def _rank_long_edge_bits(
    buffer: wp.array[wp.int32], words: wp.array[wp.uint32], word_ranks: wp.array[wp.int32]
) -> tuple[tuple[wp.array[wp.uint32], wp.array[wp.int32]], int, int]:
    """
    Scan a ``_long_edge_bits`` buffer's word counts in place; return its ranks and two counts.

    The ranks are ``(words, word_ranks)``, the ranked bitmask the split, the sizing extension and
    the budget read (``kernels/remesh.split_edge_rank``), at a 32nd of the ``int32`` flags a slot
    and of their scan; the counts are the set bits and the published unique-edge count (0 when
    nothing published one), both in one copy.
    """
    _launch.array_scan(word_ranks, word_ranks, inclusive=True)
    # The flagged count sizes the split and decides the loop; the edge count cuts the tables.
    n_flagged, m = read_values(buffer, 2 * word_ranks.size - 1, 2)
    return (words, word_ranks), int(n_flagged), int(m)


def _groups_by_buckets(faces: wp.array[wp.int32]) -> bool:
    """Whether ``_edges_unique`` with a launch of its own beats a pass fused into a corner sort."""
    return faces.size >= EDGE_BUCKETS_FROM_HALFEDGES and wp.get_device(faces.device).is_cuda


def _edges_unique(
    faces: wp.array[wp.int32], n_vertices: int
) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]:
    """
    ``edges.edges_unique(faces, n_vertices=n_vertices, validate=False)``, both tables in one buffer.

    The same rows and corner map, by the same buckets or sort (``_sorted_corner_edges``), for this
    module's trusted faces.
    """
    device = faces.device
    n = faces.size
    if n == 0:
        return od.edges.edges_unique(faces, n_vertices=n_vertices, validate=False)
    bucketed = bucket_unique_edges(faces, n_vertices)
    if bucketed is not None:
        m, kernel = bucketed.n_edges, kernel_edges.emit_bucketed_unique_edges
        sources = [bucketed.ends, bucketed.buckets, bucketed.edges]
    else:
        key_buffer, order, ranks, m = _sorted_corner_edges(faces, n_vertices)
        kernel, sources = kernel_edges.emit_sorted_unique_edges, [key_buffer, order, ranks]
    unique_rows, inverse = _split_buffer(
        _launch.empty(2 * m + n, dtype=wp.int32, device=device), 2 * m, n
    )
    unique_edges = odt.as_array2d(unique_rows.reshape((m, 2)), wp.int32)
    _launch.launch(
        kernel, dim=n, inputs=[faces, *sources, unique_edges, inverse, None], device=device
    )
    return unique_edges, inverse


@overload
def subdivide_region_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    max_edge: float,
    max_iter: int = 10,
    max_splits: int | None = None,
    delaunay: bool = True,
    max_angle_change: float | None = math.pi / 6.0,
    max_deviation: float | None = None,
    *,
    longest_first: bool = False,
    return_edges: Literal[False] = False,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def subdivide_region_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    max_edge: float,
    max_iter: int = 10,
    max_splits: int | None = None,
    delaunay: bool = True,
    max_angle_change: float | None = math.pi / 6.0,
    max_deviation: float | None = None,
    *,
    longest_first: bool = False,
    return_edges: Literal[True],
    return_provenance: Literal[False] = False,
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], odt.Array2dInt32, wp.array[wp.int32]
]: ...
@overload
def subdivide_region_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    max_edge: float,
    max_iter: int = 10,
    max_splits: int | None = None,
    delaunay: bool = True,
    max_angle_change: float | None = math.pi / 6.0,
    max_deviation: float | None = None,
    *,
    longest_first: bool = False,
    return_edges: Literal[False] = False,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
@overload
def subdivide_region_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    max_edge: float,
    max_iter: int = 10,
    max_splits: int | None = None,
    delaunay: bool = True,
    max_angle_change: float | None = math.pi / 6.0,
    max_deviation: float | None = None,
    *,
    longest_first: bool = False,
    return_edges: Literal[True],
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3],
    wp.array[wp.int32],
    wp.array[wp.bool],
    odt.Array2dInt32,
    wp.array[wp.int32],
    od.interpolation.Provenance,
]: ...
def subdivide_region_to_size(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    max_edge: float,
    max_iter: int = 10,
    max_splits: int | None = None,
    delaunay: bool = True,
    max_angle_change: float | None = math.pi / 6.0,
    max_deviation: float | None = None,
    *,
    longest_first: bool = False,
    return_edges: bool = False,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[
        wp.array[wp.vec3],
        wp.array[wp.int32],
        wp.array[wp.bool],
        odt.Array2dInt32,
        wp.array[wp.int32],
    ]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
    | tuple[
        wp.array[wp.vec3],
        wp.array[wp.int32],
        wp.array[wp.bool],
        odt.Array2dInt32,
        wp.array[wp.int32],
        od.interpolation.Provenance,
    ]
):
    """
    Subdivide only a face region until its edges are at most ``max_edge`` long.

    The region-restricted form of [`subdivide_to_size`][ordito.remesh.subdivide_to_size], and the
    refinement stage of the smooth-patch pipeline: every edge with at least one incident region
    face and length
    greater than ``max_edge`` is bisected, the incident faces are re-triangulated crack-free
    (the [`subdivide_to_size`][ordito.remesh.subdivide_to_size] 1/2/3-split templates, so faces
    outside the region that touch a split edge stay watertight), and — unless disabled — a
    parallel edge-flip pass improves the region triangulation after each pass. That pass keeps
    the diagonal whose larger circumcircle is the smaller, which on planar input is
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]'s Delaunay test and on a curved region
    may differ from it. New vertices are appended after the
    originals, so the caller derives the new-vertex set as the index range
    ``[len(vertices), len(new_vertices))``.

    Where a sequential implementation would drive this from a longest-edge-first priority queue,
    splitting is done in parallel passes; ``max_splits`` is honoured as a soft budget by keeping
    only the longest eligible edges of the pass that would exceed it. A pass splits every long edge,
    which grades a region of even triangles well. ``longest_first`` follows the queue's order more
    closely, for a region of long thin ones such as a new hole's triangulation.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    region
        ``(n_faces,)`` mask; only edges touching a ``True`` face are refined.
    max_edge
        Target maximum edge length inside the region.
    max_iter
        Maximum number of subdivision passes.
    max_splits
        Optional soft cap on the total number of edge splits. ``None`` keeps
        splitting until convergence and raises if ``max_iter`` is exhausted first.
    delaunay
        When ``True`` (default), interleave and finish with the Delaunay flip pass.
    max_angle_change
        Dihedral-angle-change gate (radians) for the flip pass (default 30°). ``None`` disables
        the gate.
    max_deviation
        Surface-deviation gate for the flip pass. ``None`` disables it.
    longest_first
        When ``True``, a pass splits only the edges that are the longest of every region face beside
        them and over half the region's longest, so a face is cut once and the flips see it before
        it is cut again. Lengths within a fifth of each other count as equal, one of them picked at
        random but the same in every run. Thin triangles then give far fewer slivers, and a
        ``max_splits`` budget goes to the longest edges, for more and smaller passes: raise
        ``max_iter`` with it.
    return_edges
        Also return the [`edges_unique`][ordito.edges.edges_unique] pair of ``new_faces``, which
        the passes already hold the sort for, so a caller about to group the result's edges need
        not sort them again.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` original vertices followed by the inserted midpoints, on
        ``vertices.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat buffer of the refined faces.
    new_region : wp.array[wp.bool]
        ``(n_out_faces,)`` region mask; child faces inherit their parent's membership.
    unique_edges : odt.Array2dInt32
        ``(n_edges, 2)`` [`edges_unique`][ordito.edges.edges_unique] of ``new_faces``, only with
        ``return_edges``.
    inverse : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` its corner map, only with ``return_edges``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: an inserted vertex interpolates the input
        vertices of the edge it was split from (a midpoint of midpoints, over several passes), and
        an output face comes from the input face it was refined from; a face the Delaunay pass
        flipped keeps the source of the face whose slot it took.

    Raises
    ------
    ValueError
        If ``region`` length does not match the face count, or if over-long region edges remain
        after ``max_iter`` passes and ``max_splits`` is ``None``.
    RuntimeError
        If ``vertices``, ``faces`` and ``region`` are not all on one device.

    See Also
    --------
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size]
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]
    [`fill_smooth`][ordito.holes.fill_smooth]

    Examples
    --------
    Refine only the left half of a grid to edges of at most 0.1. The right half is split only where
    it borders a refined edge, which keeps the mesh free of cracks:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    corners = vertices.numpy()[faces.numpy().reshape(-1, 3)]
    region = wp.array(corners.mean(axis=1)[:, 0] < 0.0, dtype=wp.bool)
    new_vertices, new_faces, new_region = od.remesh.subdivide_region_to_size(
        vertices, faces, region, 0.1
    )
    print(int(region.numpy().sum()), int(new_region.numpy().sum()))  # 16 256
    print(int((~new_region.numpy()).sum()))  # 28
    ```
    """
    require_same_device(vertices=vertices, faces=faces, region=region)
    device = vertices.device
    n_faces = faces.size // 3
    if region.size != n_faces:
        raise ValueError(f"region must have length n_faces={n_faces}, got {region.size}")
    if n_faces == 0:
        result = (_launch.clone(vertices), _launch.clone(faces), _launch.clone(region))
        edge_pair = (odt.empty_2d((0, 2), wp.int32, device=device), result[1])
        identity = od.interpolation.Provenance.identity(vertices.size, 0, device)
        if return_edges and return_provenance:
            return *result, *edge_pair, identity
        if return_edges:
            return *result, *edge_pair
        if return_provenance:
            return *result, identity
        return result

    # A small region of a large mesh is refined in the piece of the mesh it reads, put back at the
    # end.
    whole_vertices, whole_faces = vertices, faces
    cut = None if return_provenance else _refinement_piece(vertices, faces, region)
    piece, vertex_names = (None, None) if cut is None else cut
    if piece is not None:
        vertices, faces = piece.vertices, piece.faces
        region = od.array.gather(region, piece.face_index)
        n_faces = region.size

    max_edge_f = wp.float32(max_edge)
    current_vertices = vertices
    current_faces = faces
    region_flags = od.array.astype(region, wp.int32)
    splits_done = 0
    # With the provenance, or a piece to put back, each face's source rides through the splits in
    # place of its region flag, which is the source's own and is gathered from it after each pass.
    input_flags = region_flags
    face_index = (
        od.array.arange(n_faces, device=device) if return_provenance or piece is not None else None
    )
    passes: list[od.interpolation.Provenance] = []
    # The flip pass's working set over ``current_faces``, kept while that buffer lives: its edge
    # sort already is the next pass's ``edges_unique``, and the closing flip pass starts from it.
    topology: _FlipTopology | None = None
    # Whether the last flip pass's flips ended at their fixpoint (none ran yet).
    flips_settled = False
    # The last pass's edge grouping, which is of the faces the loop leaves (``return_edges``).
    unique_edges: odt.Array2dInt32 | None = None
    inverse: wp.array[wp.int32] | None = None

    for i in range(max_iter + 1):
        n_faces = current_faces.size // 3
        n_vertices = current_vertices.size

        # The region's long edges and the edge tables the split reads. A pass over a large mesh with
        # no sort held lists the long edges alone, and its tables then hold no other edge, so they
        # are not the grouping ``return_edges`` asks for.
        found = None
        if topology is None or not topology.built:
            found = _listed_long_region_edges(
                current_vertices, current_faces, region_flags, max_edge_f
            )
        if found is None:
            found = _grouped_long_region_edges(
                current_vertices, current_faces, region_flags, max_edge_f, topology
            )
            unique_edges, inverse = found.edges, found.inverse
        else:
            unique_edges = inverse = None
        split_edge_rows, corner_edge, long_mask, split_bits, n_long = found
        if n_long == 0:
            break
        if i >= max_iter:
            if max_splits is None:
                raise ValueError("max_iter exceeded!")
            break
        if longest_first:
            split_bits, n_long = _keep_longest_of_faces(
                current_vertices,
                region_flags,
                split_edge_rows,
                corner_edge,
                long_mask,
                vertex_names,
            )

        if max_splits is not None:
            remaining = max_splits - splits_done
            if remaining <= 0:
                break
            if n_long > remaining:
                # It keeps exactly ``remaining`` of the flagged edges, by construction, so the
                # new count needs no readback.
                split_bits = _keep_longest_edges(
                    current_vertices, split_edge_rows, long_mask, split_bits, n_long, remaining
                )
                n_long = remaining

        if return_provenance:
            # The pass appends one midpoint per split edge, in ascending edge order.
            split_rows = odt.as_array2d(
                od.array.gather(split_edge_rows, od.array.flatnonzero(long_mask)), wp.int32
            )
            passes.append(
                od.interpolation.Provenance.from_edge_points(
                    n_vertices, split_rows, _launch.empty(0, dtype=wp.int32, device=device), 0
                )
            )
        # The crack-free split itself is [`split_edges`][ordito.remesh.split_edges], which is
        # exactly what this loop contributes nothing new to: all this function decides is *which*
        # edges (long, and inside the region) and what rides along (``region_flags``, carried
        # through ``index`` so the grown region comes back resolved onto the new faces).
        carried = region_flags if face_index is None else face_index
        # With the flags carried (not the provenance's face index), the split marks the faces the
        # last flip pass settled and leaves unchanged, for the next pass's first round.
        settling = topology if face_index is None and topology is not None else None
        current_vertices, current_faces, carried, _long_left = _split_ranked_edges(
            current_vertices,
            current_faces,
            long_mask,
            None,
            n_long,
            split_edge_rows,
            corner_edge,
            carried,
            carried,
            None,
            True,
            split_bits=split_bits,
            settling=settling,
        )
        if face_index is None:
            region_flags = carried
        else:
            face_index = carried
            region_flags = cast("wp.array[wp.int32]", od.array.gather(input_flags, face_index))
        splits_done += n_long

        topology = None
        if delaunay:
            # A large mesh may flip its region's patch alone (``_flip_region``); no topology over
            # the whole mesh is held then, so the next pass sorts its own edges and settles nothing
            # ahead.
            flips_settled, topology = _flip_region(
                current_vertices,
                current_faces,
                region_flags,
                max_angle_change,
                max_deviation,
                8,
                carried_flags=region_flags if settling is not None else None,
                vertex_names=vertex_names,
            )

    # Nothing in the region needed splitting, so ``current_*`` are still the caller's own buffers;
    # see ``subdivide_to_size``'s tail for why that has to be broken here. ``new_region`` is always
    # freshly allocated by ``astype``, so only the two mesh buffers are at stake. This has to run
    # *above* the closing flip pass, not below it: ``_flip_region_faces`` rewrites its face buffer
    # in place, so cloning afterwards would hand back a copy of an already-mutated input.
    if current_vertices is vertices:
        current_vertices, current_faces = _launch.clone(vertices), _launch.clone(faces)

    # Every exit from the loop above follows its grouping and precedes any split, so a pass whose
    # flips ended at their fixpoint left the faces the closing pass would start from: the same
    # predicate over them flips nothing, and the loop's last grouping is already of them.
    if delaunay and not flips_settled:
        # The closing pass reuses a topology the loop held, and when it builds one returns it with
        # the sort its edge grouping needs.
        _settled, topology = _flip_region(
            current_vertices,
            current_faces,
            region_flags,
            max_angle_change,
            max_deviation,
            50,
            topology,
            vertex_names=vertex_names,
        )
        if return_edges and piece is None:
            if topology is not None and topology.built:
                unique_edges, inverse = topology.edges_unique()
            else:
                unique_edges, inverse = _edges_unique(current_faces, current_vertices.size)
    new_region = od.array.astype(region_flags, wp.bool)
    if piece is not None:
        assert face_index is not None
        assert vertex_names is not None
        current_vertices, current_faces, new_region = _splice_refined_piece(
            whole_vertices,
            whole_faces,
            piece,
            vertex_names,
            (current_vertices, current_faces, new_region, face_index),
        )
        # The piece's own grouping, if any, is not of the faces returned.
        unique_edges = inverse = None
    provenance = (
        _chained_provenance(passes, vertices.size, faces.size // 3, device, face_index=face_index)
        if return_provenance
        else None
    )
    if return_edges:
        # Without the flip pass, the grouping the loop's last pass took is of the faces it left:
        # every pass that splits loops back to group again before it can stop.
        if unique_edges is None or inverse is None:
            unique_edges, inverse = _edges_unique(current_faces, current_vertices.size)
        if provenance is not None:
            return current_vertices, current_faces, new_region, unique_edges, inverse, provenance
        return current_vertices, current_faces, new_region, unique_edges, inverse
    if provenance is not None:
        return current_vertices, current_faces, new_region, provenance
    return current_vertices, current_faces, new_region


# Face count from which a region refinement looks for the piece of the mesh it reads
# (``_refinement_piece``): where its flips take their patch alone (``_flip_region``). A smaller
# mesh's flips claim their diagonals in a table of the whole mesh's size, where other flips meet
# than in the piece's, so it would be refined to another triangulation.
_REFINEMENT_PIECE_FROM_FACES = 1 << 18


def _refinement_piece(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], region: wp.array[wp.bool]
) -> tuple[MeshPiece, wp.array[wp.int32]] | None:
    """
    Cut out what a region refinement reads of a mesh much larger than its region, or ``None``.

    That is every face with a corner on a region face. A pass splits only edges of region faces and
    flips only between two of them, and the duplicate-edge guard asks only about edges at a region
    vertex, so all it changes or reads is there, a split face outside the region included, and it
    stays there as the piece grows. The piece keeps the mesh's order, and what hashes a vertex reads
    the mesh's own number off the ``(n_piece_vertices + 1,)`` names returned beside it
    (``kernel_remesh.mesh_vertex``), so the piece is refined as the mesh would be.
    """
    if region.size < _REFINEMENT_PIECE_FROM_FACES:
        return None
    corners = _launch.zeros(vertices.size, dtype=wp.bool, device=faces.device)
    _launch.launch(
        kernel_remesh.mark_region_corners,
        dim=region.size,
        inputs=[faces, region],
        outputs=[corners],
        device=faces.device,
    )
    piece = mesh_piece(vertices, faces, corners)
    if piece is None:
        return None
    n_cut = piece.vertices.size
    names = _launch.full(n_cut + 1, vertices.size, dtype=wp.int32, device=faces.device)
    _launch.copy(names, piece.vertex_index, count=n_cut)
    return piece, names


def _splice_refined_piece(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    piece: MeshPiece,
    vertex_names: wp.array[wp.int32],
    refined: tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], wp.array[wp.int32]],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]:
    """
    Put a refined piece back into its mesh, as refining the whole mesh would have written it.

    ``refined`` is the piece's vertices, faces, region mask and each face's source among the
    piece's faces, ascending. The new vertices follow the mesh's own, and every face's children
    stand in its place. Returns the mesh's vertices, faces and region mask.
    """
    device = faces.device
    piece_vertices, piece_faces, piece_region, face_source = refined
    n_cut = piece.vertices.size
    n_added = piece_vertices.size - n_cut
    out_vertices = _launch.empty(vertices.size + n_added, dtype=wp.vec3, device=device)
    _launch.copy(out_vertices, vertices, count=vertices.size)
    if n_added > 0:
        _launch.copy(
            out_vertices, piece_vertices, dest_offset=vertices.size, src_offset=n_cut, count=n_added
        )
    first_child = _launch.empty(piece.face_index.size + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.piece_first_children,
        dim=first_child.size,
        inputs=[face_source],
        outputs=[first_child],
        device=device,
    )
    n_out = faces.size // 3 - piece.face_index.size + face_source.size
    out_faces = _launch.empty(3 * n_out, dtype=wp.int32, device=device)
    out_region = _launch.empty(n_out, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_remesh.splice_mesh_faces,
        dim=faces.size // 3,
        inputs=[faces, piece.face_index, first_child],
        outputs=[out_faces, out_region],
        device=device,
    )
    _launch.launch(
        kernel_remesh.splice_piece_faces,
        dim=face_source.size,
        inputs=[piece_faces, piece_region, face_source, piece.face_index, vertex_names],
        outputs=[out_faces, out_region],
        device=device,
    )
    return out_vertices, out_faces, out_region


class _LongRegionEdges(NamedTuple):
    """
    A region refinement pass's long edges, and the edge tables ``_split_ranked_edges`` reads.

    ``edges`` ``(m, 2)`` rows and ``inverse`` each corner's row, ``long_mask`` the rows to split,
    ``bits`` that mask's ranked bitmask and ``n_long`` its count. The long rows are in ascending
    edge order in either producer's tables, so the split numbers its midpoints alike.
    """

    edges: odt.Array2dInt32
    inverse: wp.array[wp.int32]
    long_mask: wp.array[wp.bool]
    bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]]
    n_long: int


def _grouped_long_region_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32],
    max_edge: wp.float32,
    topology: _FlipTopology | None,
) -> _LongRegionEdges:
    """
    Group every edge of ``faces``, marking the region's long ones in the emit.

    The grouping reads the flip loop's sort when ``topology`` holds one (it is of these faces). The
    edge tables are [`edges_unique`][ordito.edges.edges_unique]'s; they, the corner map and the
    ranked bitmask share one allocation.
    """
    device = faces.device
    n_vertices = vertices.size
    held = (
        (*topology.sorted_corner_keys(), n_vertices)
        if topology is not None and topology.built
        else None
    )
    # The tables are sized for the corners, which bound the unique edges, so the edge count
    # comes back with the long-edge count rather than in a readback of its own.
    n = faces.size
    key_buffer, order, ranks, _m = _sorted_corner_edges(
        faces, n_vertices, held, presorted=held is not None, read_count=False
    )
    size = _long_edge_bits_size(n)
    unique_rows, inverse, bits = _split_buffer(
        _launch.empty(3 * n + size, dtype=wp.int32, device=device), 2 * n, n, size
    )
    unique_edges = odt.as_array2d(unique_rows.reshape((n, 2)), wp.int32)
    long_mask = _launch.zeros(n, dtype=wp.bool, device=device)
    words, counts, word_ranks = _long_edge_bits(bits)
    _launch.launch(
        kernel_remesh.emit_long_region_edges,
        dim=n,
        inputs=[faces, key_buffer, order, ranks, vertices, region_flags, max_edge],
        outputs=[unique_edges, inverse, long_mask, words, counts],
        device=device,
    )
    # The count drives the stopping test, the budget and the running total. The ranks are the
    # split's own and their scan total is the count, so the split reuses them rather than
    # scanning the mask a second time; a budget-trimmed mask re-ranks.
    split_bits, n_long, m = _rank_long_edge_bits(bits, words, word_ranks)
    unique_edges = odt.as_array2d(_launch.view(unique_rows, 0, 2 * m).reshape((m, 2)), wp.int32)
    return _LongRegionEdges(
        unique_edges, inverse, _launch.view(long_mask, 0, m), split_bits, n_long
    )


def _listed_long_region_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32],
    max_edge: wp.float32,
) -> _LongRegionEdges | None:
    """
    List the region's long edges alone; ``None`` for a small mesh or where they are many.

    The mesh is read twice and nothing the size of it is sorted: the region's faces append their
    long corners' keys, the short list is made unique, and each corner of the mesh looks its edge up
    there, only where both its ends are marked. Row 0 of the tables stands for every other edge and
    never splits.
    """
    device = faces.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    if n_faces < _SCOPED_FLIP_FROM_FACES:
        return None
    base = _launch.key_radix(n_vertices)
    keys = _launch.empty(n_faces // _LISTED_EDGE_FACES, dtype=wp.uint64, device=device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    ends = _launch.zeros(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_remesh.list_long_region_corners,
        dim=n_faces,
        inputs=[faces, vertices, region_flags, max_edge, wp.uint64(base)],
        outputs=[keys, count, ends],
        device=device,
    )
    # The count decides the form and sizes the sort.
    n_listed = int(read_scalar(count))
    if n_listed > keys.size:
        return None
    if n_listed == 0:
        # The caller stops here and reads none of the tables.
        no_rows = _launch.empty(0, dtype=wp.int32, device=device)
        return _LongRegionEdges(
            odt.as_array2d(no_rows.reshape((0, 2)), wp.int32),
            no_rows,
            ends,
            (_launch.view_as(no_rows, wp.uint32), no_rows),
            0,
        )
    keys = od.grouping.unique_1d(_launch.view(keys, 0, n_listed), max_value=base * base - 1)
    m = keys.size + 1
    n_words = (m + 31) // 32
    rows, inverse = _split_buffer(
        _launch.empty(2 * m + faces.size, dtype=wp.int32, device=device), 2 * m, faces.size
    )
    edges = odt.as_array2d(rows.reshape((m, 2)), wp.int32)
    long_mask = _launch.empty(m, dtype=wp.bool, device=device)
    bits = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
    words = _launch.view_as(_launch.view(bits, 0, n_words), wp.uint32)
    word_ranks = _launch.view(bits, n_words, 2 * n_words)
    _launch.launch(
        kernel_remesh.emit_listed_edges,
        dim=m,
        inputs=[keys, wp.uint64(base)],
        outputs=[edges, long_mask, words, word_ranks],
        device=device,
    )
    _launch.array_scan(word_ranks, word_ranks, inclusive=True)
    _launch.launch(
        kernel_remesh.look_up_listed_edges,
        dim=n_faces,
        inputs=[faces, ends, keys, wp.uint64(base)],
        outputs=[inverse],
        device=device,
    )
    return _LongRegionEdges(edges, inverse, long_mask, (words, word_ranks), keys.size)


def _keep_longest_edges(
    vertices: wp.array[wp.vec3],
    unique_edges: odt.Array2dInt32,
    long_mask: wp.array[wp.bool],
    split_bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]],
    n_long: int,
    remaining: int,
) -> tuple[wp.array[wp.uint32], wp.array[wp.int32]]:
    """
    Keep only the ``remaining`` longest edges flagged in ``long_mask``, in place, and rank them.

    ``split_bits`` is the flags' ranked bitmask (``_rank_long_edge_bits``), ``n_long`` set bits.
    The flagged edges are sorted by length on the device rather than read back to pick the top
    ``remaining`` with ``numpy.argsort``, the spelling
    [`sample_surface_poisson_disk`][ordito.sample.sample_surface_poisson_disk]'s final round uses:
    one launch writes each flagged edge's negated length and index at its rank, straight into the
    sort's buffers, with the length measured there -- only on the pass the budget actually trims --
    and one launch over the sorted edges clears all but the first ``remaining``. The returned ranks
    are the trimmed mask's ranked bitmask (``kernels/array.mask_ballot_bits``), without its count
    readback.

    Ties are not ordered by contract on either path -- ``numpy.argsort``'s introsort is unstable and
    the radix sort is stable, and the budget is documented as soft and as keeping "the longest
    eligible edges", which every tie-break satisfies equally.
    """
    device = vertices.device
    m = int(unique_edges.shape[0])
    keys_buffer = _launch.empty(2 * n_long, dtype=wp.float32, device=device)
    edges_buffer = _launch.empty(2 * n_long, dtype=wp.int32, device=device)
    dim, by_rank = _launch.set_bit_launch(m, n_long, device)
    _launch.launch(
        kernel_remesh.longest_edge_sort_keys,
        dim=dim,
        inputs=[vertices, unique_edges, *split_bits, by_rank],
        outputs=[keys_buffer, edges_buffer],
        device=device,
    )
    _sorted, sorted_edges = od.array.sort_and_argsort_in_place(keys_buffer, edges_buffer)
    _launch.launch(
        kernel_remesh.keep_longest_edges,
        dim=n_long,
        inputs=[sorted_edges, wp.int32(remaining)],
        outputs=[long_mask],
        device=device,
    )
    return _ranked_mask_bits(long_mask)


def _keep_longest_of_faces(
    vertices: wp.array[wp.vec3],
    region_flags: wp.array[wp.int32],
    unique_edges: odt.Array2dInt32,
    corner_edge: wp.array[wp.int32],
    long_mask: wp.array[wp.bool],
    vertex_names: wp.array[wp.int32] | None,
) -> tuple[tuple[wp.array[wp.uint32], wp.array[wp.int32]], int]:
    """
    Keep the long edges that are the longest of every region face beside them, in place.

    Those no longer than half the longest go too (``_LONGEST_FIRST_SHARE``). Returns the ranked
    bitmask of what is left and its count. Nearly equal lengths tie (``_LONGEST_FIRST_STEPS``) and a
    hash settles them; some edge of the longest step always wins, so a pass always splits. Over a
    piece of a mesh, ``vertex_names`` gives the hash the mesh's vertices.
    """
    device = vertices.device
    m = int(unique_edges.shape[0])
    lengths = _launch.empty(m, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_remesh.long_edge_lengths,
        dim=m,
        inputs=[vertices, unique_edges, long_mask],
        outputs=[lengths],
        device=device,
    )
    # The longest edge sets the pass's bar.
    bar = _LONGEST_FIRST_SHARE * float(od.reduce.max(lengths))
    _launch.launch(
        kernel_remesh.keep_longest_of_faces,
        dim=region_flags.size,
        inputs=[
            region_flags,
            corner_edge,
            unique_edges,
            lengths,
            wp.float32(bar),
            wp.float32(_LONGEST_FIRST_STEPS),
            vertex_names,
        ],
        outputs=[long_mask],
        device=device,
    )
    # The count sizes the split and is what the budget spends.
    return _ranked_mask_bits(long_mask), od.reduce.sum(long_mask)


# ``_keep_longest_of_faces``: the share of the longest edge an edge must exceed to be split in the
# same pass. Hole patches of 1 000 splits took 17 passes at most at 0.5, 23 at 0.7 and 36 at 0.85
# for the same patches; without a bar (10 passes) the budget ran out with edges of 1.46 left where
# 0.5 left 0.62.
_LONGEST_FIRST_SHARE = 0.5
# ``_keep_longest_of_faces``: length steps an octave, within which two edges tie. Without ties two
# 512-vertex rims took 21 passes, as a fan's lengths rise slowly to a few peaks; 4 with 2, 4 or 8
# steps. Hole patches of 1 000 splits: 14 passes without, 12 at 4 and 8, 13-14 at 2, 17 at 1, all as
# close to the serial result.
_LONGEST_FIRST_STEPS = 4.0


def _ranked_mask_bits(mask: wp.array[wp.bool]) -> tuple[wp.array[wp.uint32], wp.array[wp.int32]]:
    """Return the ranked bitmask of ``mask`` (``kernels/array.mask_ballot_bits``)."""
    device = mask.device
    n_words = (mask.size + 31) // 32
    kept = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
    words = _launch.view_as(_launch.view(kept, 0, n_words), wp.uint32)
    word_ranks = _launch.view(kept, n_words, 2 * n_words)
    _launch.launch(
        kernel_array.mask_ballot_bits,
        dim=mask.size,
        inputs=[mask, words, word_ranks],
        device=device,
    )
    _launch.array_scan(word_ranks, word_ranks, inclusive=True)
    return words, word_ranks


@overload
def refine_region_to_density(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    *,
    max_iter: int = 10,
    alpha: float = math.sqrt(2.0),
    delaunay: bool = True,
    max_angle_change: float | None = math.radians(30.0),
    max_deviation: float | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def refine_region_to_density(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    *,
    max_iter: int = 10,
    alpha: float = math.sqrt(2.0),
    delaunay: bool = True,
    max_angle_change: float | None = math.radians(30.0),
    max_deviation: float | None = None,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
def refine_region_to_density(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region: wp.array[wp.bool],
    *,
    max_iter: int = 10,
    alpha: float = math.sqrt(2.0),
    delaunay: bool = True,
    max_angle_change: float | None = math.radians(30.0),
    max_deviation: float | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Refine a face region until its sampling matches the surrounding mesh's, not a target length.

    The density-driven sibling of
    [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size], and the difference is the
    criterion rather than the mechanism. That one bisects every region edge longer than a single
    global ``max_edge``; this one gives each vertex a **scale attribute** -- the average length of
    the edges incident to it -- and splits a region triangle only while its own scale is coarse
    relative to its corners'. On a uniformly sampled neighbourhood the two agree; on a *graded* one
    they do not, because a single length cannot be right at both ends of the grading.

    The rule is Liepa's (see Notes). Writing ``sigma(v)`` for the scale attribute, ``c`` for a
    triangle's centroid and ``sigma(c)`` for the mean of its three corners' attributes, the triangle
    is split at ``c`` when

        ``alpha * |c - v_m| > sigma(c)``  and  ``alpha * sigma(c) > sigma(v_m)``

    holds for every corner ``m``. The first clause refines; the second is what makes the process
    *terminate at the surrounding sampling* rather than at a tolerance. A pass that splits nothing
    ends the loop.

    The split is a **1 -> 3 centroid split**, which is what makes this cheap in parallel: the new
    vertex is interior to the triangle and no edge is divided, so there is nothing to agree with the
    neighbours about and no crack-free template is needed -- unlike edge bisection, which is why
    ``subdivide_region_to_size`` carries the 1/2/3 split families. One pass is one prefix scan and
    one kernel.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    region
        ``(n_faces,)`` mask; only ``True`` faces are refined. Child faces inherit
        their parent's membership.
    max_iter
        Cap on refinement passes. Unlike ``subdivide_region_to_size`` this does **not** raise when
        the cap is reached: the criterion is a density match rather than a hard bound, so stopping
        early leaves a coarser patch and not a wrong one.
    alpha
        The criterion's constant, ``sqrt(2)`` in the paper. Larger refines further, smaller stops
        sooner; it is the only real tuning knob here.
    delaunay
        When ``True`` (default), run the parallel Delone edge-flip pass over the region after each
        split pass, which is the relaxation step the paper pairs with the criterion.
    max_angle_change
        Dihedral-angle-change gate for that flip pass (default 30 degrees). ``None`` disables the
        gate.
    max_deviation
        Surface-deviation gate for the flip pass. ``None`` disables it.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` positions with the centroid vertices appended after the originals, so
        the caller derives the new-vertex set as the index range
        ``[len(vertices), len(new_vertices))``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat buffer of the refined faces.
    new_region : wp.array[wp.bool]
        ``(n_out_faces,)`` region mask.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: a centroid interpolates its triangle's three
        corners equally (and so, over several passes, the input vertices those were formed from),
        and an output face comes from the input face it was split from; a face the flip pass
        flipped keeps the source of the face whose slot it took.

    Raises
    ------
    ValueError
        If ``region`` length does not match the face count.
    RuntimeError
        If ``vertices``, ``faces`` and ``region`` are not all on one device.

    See Also
    --------
    [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]
        The same operation driven by a target edge length instead.
    [`smoothing.refine_and_smooth_region`][ordito.smoothing.refine_and_smooth_region]
        Where the two criteria are selected between, and what the hole fillers reach through.
    [`holes.fill_smooth`][ordito.holes.fill_smooth]

    Notes
    -----
    The criterion is section 3 of P. Liepa, *"Filling holes in meshes"*, Eurographics/ACM SIGGRAPH
    Symposium on Geometry Processing (2003).

    The scale attribute is computed **once**, from the mesh as given, and only *extended* as
    vertices are added -- a centroid inherits the mean of its parents'. That is the point of it: it
    carries the surrounding sampling inward across the patch instead of being re-measured from the
    increasingly fine triangles it is producing, which would never converge.

    Examples
    --------
    A coarse patch in the middle of a finely refined grid (whose rim faces the outer refinement
    already split) is refined until it matches its surroundings:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(5, 5))
    corners = vertices.numpy()[faces.numpy().reshape(-1, 3)]
    inner = (abs(corners.mean(axis=1)[:, :2]) < 0.25).all(axis=1)
    vertices, faces, outer = od.remesh.subdivide_region_to_size(
        vertices, faces, wp.array(~inner, dtype=wp.bool), 0.07
    )
    patch = wp.array(~outer.numpy(), dtype=wp.bool)
    new_vertices, new_faces, new_patch = od.remesh.refine_region_to_density(vertices, faces, patch)
    print(int(patch.numpy().sum()), int(new_patch.numpy().sum()))  # 32 60
    ```
    """
    require_same_device(vertices=vertices, faces=faces, region=region)
    device = vertices.device
    n_faces = faces.size // 3
    if region.size != n_faces:
        raise ValueError(f"region must have length n_faces={n_faces}, got {region.size}")
    if n_faces == 0:
        if return_provenance:
            return (
                _launch.clone(vertices),
                _launch.clone(faces),
                _launch.clone(region),
                od.interpolation.Provenance.identity(vertices.size, 0, device),
            )
        return _launch.clone(vertices), _launch.clone(faces), _launch.clone(region)

    # A small region of a large mesh is refined in the piece of the mesh it reads, put back at the
    # end. A region with no other face beside it is not: its scale is the rest of the mesh's.
    whole_vertices, whole_faces = vertices, faces
    cut = None if return_provenance else _refinement_piece(vertices, faces, region)
    vertex_names = face_source = None
    if cut is not None:
        piece_region = od.array.gather(region, cut[0].face_index)
        if od.reduce.all(piece_region):
            cut = None
        else:
            vertices, faces, vertex_names = cut[0].vertices, cut[0].faces, cut[1]
            region = piece_region
            face_source = od.array.arange(region.size, device=device)

    passes: list[od.interpolation.Provenance] | None = [] if return_provenance else None
    alpha_f = wp.float32(alpha)
    current_vertices = vertices
    current_faces = faces
    current_region = region
    # The attribute's sum and count; the first pass forms each mean where it reads it, and its
    # emit writes the means into the grown table, so ``valence`` is spent after it.
    scale, first_valence = _vertex_scale_attribute(vertices, faces, region)
    valence: wp.array[wp.float32] | None = first_valence

    for _ in range(max_iter):
        n_faces = current_faces.size // 3
        # The flags are written into the tail of the ranks buffer and scanned there, so the emit
        # reads each face's verdict back as a step in the scan.
        split_offsets = _launch.empty(n_faces + 1, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_remesh.mark_density_splits,
            dim=n_faces,
            inputs=[current_vertices, current_faces, current_region, scale, valence, alpha_f],
            outputs=[split_offsets],
            device=device,
        )
        # An inclusive scan of the flags behind the leading zero makes the buffer the exclusive
        # ranks with their count in its last entry.
        split_flags = odt.as_dense(split_offsets[1:])
        _launch.array_scan(split_flags, split_flags, inclusive=True)
        # The count sizes the split's outputs and decides whether the loop stops, so it has to come
        # back to the host.
        n_split = int(read_scalar(split_offsets))
        if n_split == 0:
            break

        # A split face becomes three, so the output face count needs no second scan; and the new
        # centroids and their scales are written straight into the tails of buffers sized for the
        # grown mesh, whose prefixes the same launch copies from the current ones.
        n_vertices = current_vertices.size
        n_out_faces = n_faces + 2 * n_split
        new_vertices = _launch.empty(n_vertices + n_split, dtype=wp.vec3, device=device)
        new_scale = _launch.empty(n_vertices + n_split, dtype=wp.float32, device=device)
        out_faces = _launch.empty(3 * n_out_faces, dtype=wp.int32, device=device)
        out_region = _launch.empty(n_out_faces, dtype=wp.bool, device=device)
        region_flags = (
            _launch.empty(n_out_faces, dtype=wp.int32, device=device) if delaunay else None
        )
        _launch.launch(
            kernel_remesh.emit_density_splits,
            dim=max(n_faces, n_vertices),
            inputs=[
                current_vertices,
                current_faces,
                current_region,
                scale,
                valence,
                split_offsets,
                wp.int32(n_vertices),
            ],
            outputs=[new_vertices, new_scale, out_faces, out_region, region_flags],
            device=device,
        )
        if face_source is not None:
            carried = _launch.empty(n_out_faces, dtype=wp.int32, device=device)
            _launch.launch(
                kernel_remesh.density_split_sources,
                dim=n_faces,
                inputs=[face_source, split_offsets],
                outputs=[carried],
                device=device,
            )
            face_source = carried
        if passes is not None:
            # The pass's provenance, read off the split scan as ``emit_density_splits`` read it.
            sources = odt.empty_2d((n_vertices + n_split, 3), wp.int32, device=device)
            weights = odt.empty_2d((n_vertices + n_split, 3), wp.float32, device=device)
            face_index = _launch.empty(n_out_faces, dtype=wp.int32, device=device)
            _launch.launch(
                kernel_remesh.density_split_provenance,
                dim=max(n_faces, n_vertices),
                inputs=[current_faces, split_offsets, wp.int32(n_vertices)],
                outputs=[sources, weights, face_index],
                device=device,
            )
            passes.append(
                od.interpolation.Provenance.from_rows(
                    sources, weights, face_index, n_vertices, n_faces
                )
            )
        current_vertices = new_vertices
        scale = new_scale
        valence = None
        current_faces = out_faces
        current_region = out_region

        if region_flags is not None:
            _flip_region(
                current_vertices,
                current_faces,
                region_flags,
                max_angle_change,
                max_deviation,
                8,
                vertex_names=vertex_names,
            )

    # No face was dense enough to split, so all three are still the caller's own buffers -- this one
    # aliases ``region`` outright, with no ``astype`` in between. See ``subdivide_to_size``'s tail.
    if current_vertices is vertices:
        current_vertices, current_faces, current_region = (
            _launch.clone(vertices),
            _launch.clone(faces),
            _launch.clone(region),
        )
    if cut is not None:
        assert face_source is not None
        return _splice_refined_piece(
            whole_vertices,
            whole_faces,
            *cut,
            (current_vertices, current_faces, current_region, face_source),
        )
    if passes is None:
        return current_vertices, current_faces, current_region
    provenance = _chained_provenance(passes, vertices.size, faces.size // 3, device)
    return current_vertices, current_faces, current_region, provenance


def _vertex_scale_attribute(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], region: wp.array[wp.bool]
) -> tuple[wp.array[wp.float32], wp.array[wp.float32]]:
    """
    Liepa's per-vertex scale attribute, as the ``(sum, count)`` its readers divide.

    The attribute is the mean incident edge length in the *surrounding* mesh,
    ``kernel_array.divide_if_positive(sum, count)``, formed where it is read.

    "Surrounding" is load-bearing, not a synonym for "whole": the edges counted are those of the
    faces **outside** ``region``. Including the region's own edges is the natural-looking mistake
    and it defeats the criterion -- a minimum-weight patch spans its rim with long chords, so a rim
    vertex that happens to carry two of them reads a scale several times its neighbourhood's, the
    ``alpha * sigma(c) > sigma(v_m)`` clause fails there, and the patch is left unrefined.

    Over the **unique** edge list, so an interior edge counts once at each endpoint rather than
    twice -- which is why the scatter reads one edge per run of the sorted edge keys rather than
    one per halfedge. A vertex with no surrounding edge at all keeps ``0`` (the guarded
    division rather than ``nan``), which makes its clause fail and leaves its triangles alone; when
    the region is the *whole* mesh there is no surrounding mesh to measure and every edge is
    counted instead, so the criterion degrades to the mesh's own average rather than to zero.

    Over a large mesh the sum and the count hold only at the region's own vertices, the ones its
    readers divide (``_listed_scale_attribute_edges``).
    """
    device = vertices.device
    n_vertices = vertices.size
    n_faces = region.size
    radix = _launch.key_radix(n_vertices)
    base = wp.uint64(radix)
    listed = _listed_scale_attribute_edges(faces, region, n_vertices, radix)
    if listed is not None:
        keys, n = listed
    else:
        # Every halfedge's edge key, the region's lifted past the surrounding mesh's, sorted once:
        # the unique surrounding edges are the leading runs, in ``edges_unique``'s order, so the
        # class the attribute measures is chosen on the device and nothing is compacted or read
        # back. The sort's buffers are double width, the upper halves its scratch; its payload is
        # carried and never read, so it is not initialized.
        n = 3 * n_faces
        keys, order = _launch.sort_buffers(n, wp.uint64, device)
        _launch.launch(
            kernel_remesh.scale_attribute_edge_keys,
            dim=n_faces,
            inputs=[faces, region, base, keys],
            device=device,
        )
        _launch.radix_sort_pairs(keys, order, count=n, end_bit=_launch.key_bits(2 * radix * radix))
    # The sum and the valence share one zeroed buffer.
    sums = _launch.zeros(2 * n_vertices, dtype=wp.float32, device=device)
    total = odt.as_dense(sums[:n_vertices])
    valence = odt.as_dense(sums[n_vertices:])
    if not is_deterministic():
        _launch.launch(
            kernel_remesh.SCATTER_SCALE_ATTRIBUTE[wp.float32],
            dim=n,
            inputs=[vertices, keys, base, total, valence],
            device=device,
        )
        return total, valence
    # The ``float32`` lengths sum exactly in ``float64``, the same bits in any commit order, and
    # are rounded once into the table the readers take.
    exact_total = _launch.zeros(n_vertices, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_remesh.SCATTER_SCALE_ATTRIBUTE[wp.float64],
        dim=n,
        inputs=[vertices, keys, base, exact_total, valence],
        device=device,
    )
    od.array.copyto(total, exact_total)
    return total, valence


def _listed_scale_attribute_edges(
    faces: wp.array[wp.int32], region: wp.array[wp.bool], n_vertices: int, radix: int
) -> tuple[wp.array[wp.uint64], int] | None:
    """
    Sort the keys of the surrounding edges at the region's vertices alone; return them, counted.

    ``None`` for a small mesh, where they are many (a wide or scattered region), and where there are
    none, which a region covering the whole mesh must tell from a component of its own.
    """
    device = faces.device
    n_faces = region.size
    if n_faces < _SCOPED_FLIP_FROM_FACES:
        return None
    corners = _launch.zeros(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_remesh.mark_region_corners,
        dim=n_faces,
        inputs=[faces, region],
        outputs=[corners],
        device=device,
    )
    capacity = n_faces // _LISTED_EDGE_FACES
    keys, order = _launch.sort_buffers(capacity, wp.uint64, device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.list_scale_attribute_edges,
        dim=n_faces,
        inputs=[faces, region, corners, wp.uint64(radix)],
        outputs=[_launch.view(keys, 0, capacity), count],
        device=device,
    )
    # The count decides the form and sizes the sort.
    n_listed = int(read_scalar(count))
    if n_listed == 0 or n_listed > capacity:
        return None
    _launch.radix_sort_pairs(keys, order, count=n_listed, end_bit=_launch.key_bits(radix * radix))
    return keys, n_listed


def _chained_provenance(
    steps: list[od.interpolation.Provenance],
    n_vertices: int,
    n_faces: int,
    device: wp.DeviceLike,
    *,
    face_index: wp.array[wp.int32] | None = None,
) -> od.interpolation.Provenance:
    """
    Chain a refinement's or remesh's per-pass provenances into one from its input.

    The identity when no pass changed the mesh. ``face_index``, when given, is the face map of the
    whole chain, for split passes that carry none of their own (a ``_subdivide_to_size`` pass's
    face index rides through the split instead).
    """
    if not steps:
        return od.interpolation.Provenance.identity(n_vertices, n_faces, device)
    chained = steps[0]
    for later in steps[1:]:
        chained = chained.then(later)
    if face_index is None:
        return chained
    return chained._replace(face_index=face_index, n_faces=n_faces)


@overload
def split_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    split_positions: wp.array[wp.vec3] | None = None,
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def split_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    split_positions: wp.array[wp.vec3] | None = None,
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def split_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    split_positions: wp.array[wp.vec3] | None = None,
    *,
    unique_edges: odt.Array2dInt32 | None = None,
    inverse: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Split a chosen set of edges in one crack-free pass, inserting one vertex per edge.

    The primitive the whole ``subdivide_*`` family is built from, exposed because the *choice* of
    edges and the *position* of the new vertex are the only things that differ between its members:
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size] iterates this with a length test and
    midpoints, and
    [`ordito.intersection.split_mesh_with_plane`][ordito.intersection.split_mesh_with_plane] calls
    it once with the edges a plane crosses and the crossing points. A caller with a different
    criterion — a curvature threshold, a paint selection, an isovalue — needs no new machinery.

    Crack-free means the new vertex of an edge is inserted **once** and both incident faces
    reference it, so a watertight input stays watertight and no T-junction is introduced. Each face
    is re-triangulated by how many of its three edges were split: 1 gives two triangles, 2 gives
    three (the quad cut along its shorter diagonal), 3 gives the regular 1-to-4 split, and 0 passes
    through unchanged.

    Every return is freshly allocated and independently owned, on the path where nothing was
    flagged and the mesh comes back unchanged as much as on the splitting one.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device. Never mutated.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    split_mask
        ``(n_edges,)`` mask over the **unique undirected edges** in
        [`edges_unique`][ordito.edges.edges_unique] order, ``True`` for each edge to split.
    split_positions
        ``(n_split,)`` positions for the new vertices, ``n_split`` the number of ``True`` entries of
        ``split_mask``, indexed by the **exclusive scan of** ``split_mask`` — that is, in ascending
        unique-edge order among the flagged edges, which is where a kernel writing
        ``out[offsets[e]]`` naturally puts them. ``None`` uses each edge's midpoint.
    unique_edges, inverse
        ``(n_edges, 2)`` and ``(3 * n_faces,)`` [`edges_unique`][ordito.edges.edges_unique] pair
        for ``faces``, when the caller has already built it to compute ``split_mask``. Both must be
        given together; either being ``None`` rebuilds them.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result. An iterated caller chains the passes'
        with [`Provenance.then`][ordito.interpolation.Provenance.then].

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_vertices + n_split,)`` original vertices followed by the ``n_split`` inserted ones, in
        ascending edge order.
    new_faces : wp.array[wp.int32]
        ``(3 * m,)`` flat triangle index buffer for the refined mesh, ``m`` the output face count.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: an inserted vertex interpolates its edge's
        endpoints at its position along the edge (a ``split_positions`` point off the edge at its
        projection onto it), and an output face comes from the input face it was cut from.

    Raises
    ------
    ValueError
        If ``split_mask`` does not have one entry per unique edge, or ``split_positions`` does not
        have one entry per flagged edge.
    RuntimeError
        If ``vertices``, ``faces``, ``split_mask``, ``split_positions``, ``unique_edges`` and
        ``inverse`` are not all on one device.

    See Also
    --------
    [`subdivide_to_size`][ordito.remesh.subdivide_to_size]
    [`subdivide`][ordito.remesh.subdivide]
    [`ordito.intersection.split_mesh_with_plane`][ordito.intersection.split_mesh_with_plane]
    [`ordito.edges.edges_unique`][ordito.edges.edges_unique]

    Examples
    --------
    Splitting *every* edge is the regular 1-to-4 subdivision, so the face count quadruples:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    unique_edges, inverse = od.edges.edges_unique(faces)
    every_edge = wp.full(unique_edges.shape[0], True, dtype=wp.bool)
    new_vertices, new_faces = od.remesh.split_edges(
        vertices, faces, every_edge, unique_edges=unique_edges, inverse=inverse
    )
    print(faces.size // 3, new_faces.size // 3)  # 12 48
    ```

    A mask over a single edge, with the new vertex placed at a chosen point instead of the midpoint,
    splits just the two faces sharing that edge:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    unique_edges, inverse = od.edges.edges_unique(faces)
    split_mask = wp.array([True] + [False] * (unique_edges.shape[0] - 1), dtype=wp.bool)
    edge = unique_edges.numpy()[0]
    point = 0.25 * vertices.numpy()[edge[0]] + 0.75 * vertices.numpy()[edge[1]]
    new_vertices, new_faces = od.remesh.split_edges(
        vertices, faces, split_mask, wp.array([point], dtype=wp.vec3)
    )
    print(new_vertices.shape, new_faces.size // 3)  # (9,) 14
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        split_mask=split_mask,
        split_positions=split_positions,
        unique_edges=unique_edges,
        inverse=inverse,
    )
    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    # Bound in one expression rather than an ``if`` that reassigns the parameters, so the optional
    # annotations narrow for the type checker without an ``assert``.
    edges, corner_edge = (
        (unique_edges, inverse)
        if unique_edges is not None and inverse is not None
        else _edges_unique(faces, n_vertices)
    )
    n_edges = int(edges.shape[0])
    if split_mask.size != n_edges:
        raise ValueError(
            f"split_mask must have one entry per unique edge ({n_edges}), got {split_mask.size}."
        )

    # The face provenance is threaded only when it is returned: without ``return_provenance``
    # nothing reads it, so no identity is built and the emission writes none.
    carried = od.array.arange(n_faces, device=device) if return_provenance else None

    # A bit a split edge, ranked: the scan both counts the split edges and assigns each one its new
    # vertex slot (its bit's rank), which is the indexing ``split_positions`` is documented against.
    # A 32nd of ``array.mask_to_compact_ranks``' ``(m + 1,)`` offsets and of their scan, which on
    # ``lucy``'s 42 M edges were 14 % of ``split_edges``' pool and its time. The refinement loops'
    # flags come off the corner sort (``emit_long_edges``), not an edge-ordered launch a ballot
    # could follow, and take ``store_counted_bit`` instead.
    n_words = (n_edges + 31) // 32
    bits = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
    words = _launch.view_as(_launch.view(bits, 0, n_words), wp.uint32)
    word_ranks = _launch.view(bits, n_words, 2 * n_words)
    if n_edges > 0:
        _launch.launch(
            kernel_array.mask_ballot_bits,
            dim=n_edges,
            inputs=[split_mask, words, word_ranks],
            device=device,
        )
        _launch.array_scan(word_ranks, word_ranks, inclusive=True)
    # Sizes the new vertices.
    n_split = int(read_scalar(word_ranks)) if n_edges > 0 else 0
    new_vertices, new_faces, new_index, _long_left = _split_ranked_edges(
        vertices,
        faces,
        split_mask,
        None,
        n_split,
        edges,
        corner_edge,
        carried,
        None,
        split_positions,
        return_provenance,
        split_bits=(words, word_ranks),
    )
    if not return_provenance:
        return new_vertices, new_faces
    assert new_index is not None  # ``carried`` is an array whenever the provenance is asked for
    # The new vertices follow the split edges in ascending order, at their position along each.
    split_rows = odt.as_array2d(od.array.gather(edges, od.array.flatnonzero(split_mask)), wp.int32)
    t = None
    if split_positions is not None and n_split > 0:
        t = _launch.empty(n_split, dtype=wp.float32, device=device)
        _launch.launch(
            kernel_remesh.edge_parameters,
            dim=n_split,
            inputs=[vertices, split_rows, split_positions],
            outputs=[t],
            device=device,
        )
    return (
        new_vertices,
        new_faces,
        od.interpolation.Provenance.from_edge_points(
            n_vertices, split_rows, new_index, n_faces, t=t
        ),
    )


@overload
def _split_ranked_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32] | None,
    n_split: int,
    edges: odt.Array2dInt32,
    corner_edge: wp.array[wp.int32],
    carried: wp.array[wp.int32],
    index: wp.array[wp.int32] | None,
    split_positions: wp.array[wp.vec3] | None,
    return_index: bool,
    *,
    split_bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]] | None = None,
    length_check: _LengthCheck | None = None,
    settling: _FlipTopology | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], bool]: ...
@overload
def _split_ranked_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32] | None,
    n_split: int,
    edges: odt.Array2dInt32,
    corner_edge: wp.array[wp.int32],
    carried: None,
    index: None,
    split_positions: wp.array[wp.vec3] | None,
    return_index: bool,
    *,
    split_bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]] | None = None,
    length_check: _LengthCheck | None = None,
    settling: _FlipTopology | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], None, bool]: ...
@overload
def _split_ranked_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32] | None,
    n_split: int,
    edges: odt.Array2dInt32,
    corner_edge: wp.array[wp.int32],
    carried: wp.array[wp.int32] | None,
    index: wp.array[wp.int32] | None,
    split_positions: wp.array[wp.vec3] | None,
    return_index: bool,
    *,
    split_bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]] | None = None,
    length_check: _LengthCheck | None = None,
    settling: _FlipTopology | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32] | None, bool]: ...
def _split_ranked_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    split_mask: wp.array[wp.bool],
    offsets: wp.array[wp.int32] | None,
    n_split: int,
    edges: odt.Array2dInt32,
    corner_edge: wp.array[wp.int32],
    carried: wp.array[wp.int32] | None,
    index: wp.array[wp.int32] | None,
    split_positions: wp.array[wp.vec3] | None,
    return_index: bool,
    *,
    split_bits: tuple[wp.array[wp.uint32], wp.array[wp.int32]] | None = None,
    length_check: _LengthCheck | None = None,
    settling: _FlipTopology | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32] | None, bool]:
    """
    Split the ranked edges: the body of [`split_edges`][ordito.remesh.split_edges] past its scan.

    ``offsets`` / ``n_split`` are ``mask_to_compact_ranks(split_mask)``, or with ``offsets=None``
    ``split_bits`` is the ranked bitmask of the same split edges: ``split_edges`` passes
    ``kernels/array.mask_ballot_bits``', and the two refinement loops ``_rank_long_edge_bits``',
    which they already hold for their own bookkeeping, so the scan and its count readback do not
    run twice per pass. ``carried`` is the provenance to thread through (``index`` or a fresh
    ``arange``); the no-split path copies it when it is the caller's ``index`` and
    ``return_index`` asks for it back. The provenance is always the third element;
    ``split_edges`` drops it when not asked. ``carried=None`` threads none and returns ``None``.
    The fourth return is ``length_check``'s answer when one is given: whether any edge of the
    result is still longer than its target (one more readback); ``True`` otherwise.
    ``settling``, the last flip pass's topology over ``faces``, has the carried region flags
    recompute ``kernel_remesh.REGION_FLIP_SETTLED`` (``kernel_remesh.emit_size_faces_settling``),
    set only where that pass ended at its fixpoint.
    """
    device = vertices.device
    n_vertices = vertices.size
    n_faces = faces.size // 3
    n_edges = int(edges.shape[0])
    if n_split == 0 or n_faces == 0:
        # ``carried`` is still the caller's own ``index`` buffer when one was supplied, so it is
        # copied for the same reason ``vertices`` and ``faces`` are: every return is independently
        # owned on the no-split path exactly as on the splitting one. When ``index`` was ``None``
        # the ``arange`` already allocated it fresh.
        owned = (
            _launch.clone(carried)
            if return_index and carried is not None and carried is index
            else carried
        )
        return _launch.clone(vertices), _launch.clone(faces), owned, True

    if split_positions is not None and split_positions.size != n_split:
        raise ValueError(
            f"split_positions must have one entry per flagged edge ({n_split}), "
            f"got {split_positions.size}."
        )
    # One buffer sized for its final use, the originals in the prefix and the new vertices in the
    # tail, so the face emission below resolves every index against it. Each face's child count,
    # scanned, is its first output row -- so the emission writes the compact face buffer directly
    # and the provenance with it, rather than four fixed slots per face and a compaction of both.
    # The same launch fills the vertex buffer: the prefix copy, and the caller's positions or else
    # the midpoints.
    words_and_ranks = (None, None) if split_bits is None else split_bits
    new_vertices = _launch.empty(n_vertices + n_split, dtype=wp.vec3, device=device)
    # ``array.counts_to_offsets``' total-terminated form, the counts written straight into its tail,
    # and a length check's flag one entry past it.
    checked = 0 if length_check is None else 1
    face_offsets = _launch.empty(n_faces + 1 + checked, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.split_child_counts_and_midpoints,
        dim=max(n_faces, n_edges, n_vertices),
        inputs=[
            corner_edge,
            split_mask,
            vertices,
            edges,
            offsets,
            *words_and_ranks,
            split_positions,
        ],
        outputs=[face_offsets, new_vertices],
        device=device,
    )
    tail = _launch.view(face_offsets, 1, n_faces + 1)
    # The face total sizes the outputs.
    n_out_faces = scan_count(tail)
    out_faces = odt.empty_2d((n_out_faces, 3), wp.int32, device=device)
    # ``None`` reaches the kernel as an empty array, which ``write_split_children`` skips.
    out_index = (
        None if carried is None else _launch.empty(n_out_faces, dtype=wp.int32, device=device)
    )
    if settling is not None:
        assert carried is not None
        assert out_index is not None
        at_fixpoint = settling.at_fixpoint
        _launch.launch(
            kernel_remesh.emit_size_faces_settling,
            dim=n_faces,
            inputs=[
                faces,
                corner_edge,
                split_mask,
                offsets,
                *words_and_ranks,
                wp.int32(n_vertices),
                new_vertices,
                carried,
                settling.settled if at_fixpoint else None,
                settling.halfedge_row if at_fixpoint else None,
                face_offsets,
                out_faces,
                out_index,
            ],
            device=device,
        )
        return new_vertices, out_faces.reshape(-1), out_index, True
    if length_check is None:
        _launch.launch(
            kernel_remesh.emit_size_faces,
            dim=n_faces,
            inputs=[
                faces,
                corner_edge,
                split_mask,
                offsets,
                *words_and_ranks,
                wp.int32(n_vertices),
                new_vertices,
                carried,
                face_offsets,
                out_faces,
                out_index,
            ],
            device=device,
        )
        return new_vertices, out_faces.reshape(-1), out_index, True
    sizing = length_check.sizing
    _launch.launch(
        kernel_remesh.emit_size_faces_checked,
        dim=n_faces,
        inputs=[
            faces,
            corner_edge,
            split_mask,
            offsets,
            *words_and_ranks,
            wp.int32(n_vertices),
            new_vertices,
            carried,
            length_check.max_edge,
            sizing,
            wp.bool(sizing is not None),
            face_offsets,
            out_faces,
            out_index,
            _launch.view(face_offsets, n_faces + 1, n_faces + 2),
        ],
        device=device,
    )
    # Whether the caller's refinement loop has another pass to run.
    long_left = bool(read_scalar(face_offsets, n_faces + 1))
    return new_vertices, out_faces.reshape(-1), out_index, long_left


def _flip_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32],
    max_angle_change: float | None,
    max_deviation: float | None,
    max_iter: int,
    topology: _FlipTopology | None = None,
    *,
    carried_flags: wp.array[wp.int32] | None = None,
    vertex_names: wp.array[wp.int32] | None = None,
) -> tuple[bool, _FlipTopology | None]:
    """
    Run ``_flip_region_faces`` in place; return whether it ended at a fixpoint, and its topology.

    From ``_SCOPED_FLIP_FROM_FACES`` faces, when the faces with a corner in the region are at most
    ``1 / _SCOPED_FLIP_MAX_SHARE`` of the mesh, the loop runs on them alone, gathered into a buffer
    of their own and scattered back, and no topology comes back. A candidate needs both its faces
    in the region, so every candidate row is there with both its faces, and so is every edge at a
    region vertex, which is every edge the duplicate-edge guard can ask about (a new diagonal joins
    two apexes of region faces). The rows differ from the whole mesh's only at the patch's rim,
    between faces outside the region, which never flip. The claims rank by the same edge keys, but
    the patch's smaller edge-claim table collides elsewhere than the mesh's, so a flip may wait a
    round it would not have waited and the loop may settle on other flips.

    Otherwise the loop runs over the whole mesh on ``topology`` (a fresh one when ``None``) and
    returns it; ``carried_flags`` is ``_flip_region_faces``', and ``vertex_names`` a piece's
    (``_refinement_piece``).
    """
    device = faces.device
    n_faces = faces.size // 3
    if n_faces >= _SCOPED_FLIP_FROM_FACES:
        vertex_mask = _launch.zeros(vertices.size, dtype=wp.bool, device=device)
        _launch.launch(
            kernel_remesh.mark_region_face_vertices,
            dim=n_faces,
            inputs=[faces, region_flags],
            outputs=[vertex_mask],
            device=device,
        )
        flags = _launch.empty(n_faces, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_selection.face_flags_from_vertex_mask,
            dim=n_faces,
            inputs=[faces, vertex_mask, False],
            outputs=[flags],
            device=device,
        )
        # The count is read back with the indices; it sizes the patch and decides the scope.
        index = od.array.flatnonzero_in_place(flags)
        n_ring = index.size
        if n_ring == 0:
            return True, None
        if n_ring * _SCOPED_FLIP_MAX_SHARE <= n_faces:
            ring_faces, ring_flags = _launch.carve(wp.int32, [3 * n_ring, n_ring], device)
            _launch.launch(
                kernel_remesh.gather_ring_faces,
                dim=n_ring,
                inputs=[faces, region_flags, index],
                outputs=[ring_faces, ring_flags],
                device=device,
            )
            ring_topology = _FlipTopology(ring_faces, vertices.size, vertex_names=vertex_names)
            flips = _flip_region_faces(
                vertices,
                ring_faces,
                ring_flags,
                max_angle_change,
                max_deviation,
                max_iter,
                ring_topology,
            )
            if flips > 0:
                _launch.launch(
                    kernel_remesh.scatter_ring_faces,
                    dim=n_ring,
                    inputs=[ring_faces, index],
                    outputs=[faces],
                    device=device,
                )
            return ring_topology.at_fixpoint, None
    if topology is None:
        topology = _FlipTopology(faces, vertices.size, vertex_names=vertex_names)
    _flip_region_faces(
        vertices,
        faces,
        region_flags,
        max_angle_change,
        max_deviation,
        max_iter,
        topology,
        carried_flags=carried_flags,
    )
    return topology.at_fixpoint, topology


def _flip_region_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32],
    max_angle_change: float | None,
    max_deviation: float | None,
    max_iter: int,
    topology: _FlipTopology | None = None,
    *,
    critical_aspect_ratio: float = 1000.0,
    carried_flags: wp.array[wp.int32] | None = None,
) -> int:
    """
    Run the parallel Delone flip pass over the region, mutating ``faces`` in place.

    ``topology`` is handed through to ``_flip_interior_edges``, which leaves it describing
    ``faces`` as the pass leaves it. ``critical_aspect_ratio`` is
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay]'s. ``carried_flags`` is
    ``region_flags`` itself when the split just before this pass marked the faces whose flip
    verdicts stand (``kernel_remesh.emit_size_faces_settling``), for the pass's first round to
    settle their rows untested.
    """
    gates = _flip_gates(max_angle_change, max_deviation, critical_aspect_ratio)
    launch = _delone_candidates(
        vertices,
        faces,
        region_flags,
        gates,
        kernel_remesh.DELONE_CRITERION_CIRCUMCIRCLE,
        carried_flags,
    )
    return _flip_interior_edges(faces, vertices.size, launch, max_iter, topology)


def _delone_candidates(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    region_flags: wp.array[wp.int32] | None,
    gates: tuple[wp.float32, wp.float32, wp.float32],
    criterion: wp.int32,
    carried_flags: wp.array[wp.int32] | None = None,
) -> _LaunchCandidates:
    """
    Delone candidate pass over ``faces``, for ``_flip_interior_edges``.

    ``gates`` is ``_flip_gates``' triple and ``criterion`` a ``kernel_remesh.DELONE_CRITERION_*``.
    Where the loop lends its ``listed`` scratch, the rows ``float32`` cannot decide are listed and
    decided by a second launch; the marks are the same either way.
    """
    device = faces.device

    def launch(
        round_state: wp.array[wp.int32],
        adjacency: odt.Array2dInt32,
        adjacency_edges: odt.Array2dInt32,
        unshared: odt.Array2dInt32,
        sorted_keys: wp.array[wp.uint64],
        changed_edges: wp.array[wp.uint64],
        changed_mask: wp.int32,
        key_base: wp.uint64,
        out_flip: wp.array[wp.bool],
        out_quad: odt.Array2dInt32,
        settled: wp.array[wp.int32],
        listed: wp.array[wp.int32] | None,
    ) -> None:
        rows = [adjacency, adjacency_edges, unshared]
        guard = [sorted_keys, changed_edges, changed_mask, key_base]
        m = int(adjacency.shape[0])
        if listed is None:
            _launch.launch(
                kernel_remesh.delone_flip_candidates,
                dim=m,
                inputs=[
                    round_state,
                    vertices,
                    faces,
                    *rows,
                    region_flags,
                    *guard,
                    *gates,
                    criterion,
                    carried_flags,
                    settled,
                    out_flip,
                    out_quad,
                ],
                device=device,
            )
            return
        _launch.launch(
            kernel_remesh.list_delone_flip_rows,
            dim=m,
            inputs=[
                vertices,
                faces,
                *rows,
                region_flags,
                criterion,
                carried_flags,
                round_state,
                settled,
                out_flip,
                listed,
            ],
            device=device,
        )
        _launch.launch(
            kernel_remesh.decide_delone_flip_rows,
            dim=m,
            inputs=[
                round_state,
                vertices,
                faces,
                *rows,
                *guard,
                *gates,
                criterion,
                listed,
                settled,
                out_flip,
                out_quad,
            ],
            device=device,
        )

    return launch


def _flip_gates(
    max_angle_change: float | None,
    max_deviation: float | None,
    critical_aspect_ratio: float = 1000.0,
) -> tuple[wp.float32, wp.float32, wp.float32]:
    """
    Build the three gate scalars ``delone_flip_candidates`` takes from a caller's optional bounds.

    Both flip drivers that reach that kernel --
    [`flip_to_delaunay`][ordito.remesh.flip_to_delaunay] and ``_flip_region_faces`` -- built this
    triple inline and identically, differing only in that the region driver exposes no
    ``critical_aspect_ratio`` and so takes the public default.

    ``None`` means "no gate", and each is disabled by a sentinel the kernel cannot exceed rather
    than by a branch: a full turn for the dihedral change, and a squared deviation near the top of
    ``float32``. The deviation is squared here so the kernel compares against a squared length and
    needs no root per candidate.
    """
    mac = wp.float32(max_angle_change if max_angle_change is not None else float(2.0 * math.pi))
    mdsq = wp.float32(max_deviation * max_deviation if max_deviation is not None else 3.0e38)
    return mac, mdsq, wp.float32(critical_aspect_ratio)


# ``Partition``'s cache: each sorted set of side divisions' barycentrics and sub-triangles.
_PARTITIONS: dict[
    tuple[int, int, int, int],
    tuple[list[tuple[float, float, float, float]], list[tuple[int, int, int]]],
] = {}


def simplify(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], tolerance: float = 0.0
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Return a closed mesh decimated by edge collapses that move its surface less than ``tolerance``.

    Degenerate triangles go first, and vertices on a straight line or inside a flat region of
    their neighbours. Then edges collapse cheapest first, each to the point nearest the planes of
    the faces around it, while the surface moves less than ``tolerance``, no triangle turns over
    and no corner opens much past 120 degrees; a flat triangle's long edge is flipped instead.
    Collapsed vertices may move.

    Parameters
    ----------
    vertices, faces
        ``(n_vertices,)`` and ``(3 * n_faces,)`` closed, consistently wound mesh.
    tolerance
        How far the surface may move. Zero, or less than the mesh's own precision
        (``float32`` epsilon times its largest coordinate), uses that precision.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices,)`` the vertices kept, where collapses left them.
    faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` result triangles.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not on one device.
    ValueError
        If the mesh is not closed, has an edge shared by more than two faces, or is not
        consistently wound.

    See Also
    --------
    [`remesh.quadric_decimate`][ordito.remesh.quadric_decimate]

    Notes
    -----
    Manifold's ``Manifold.simplify``.

    Examples
    --------
    A subdivided box simplifies back to its twelve triangles:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    vertices, faces = od.remesh.subdivide(vertices, faces)
    print(faces.size // 3)  # 48
    vertices, faces = od.remesh.simplify(vertices, faces)
    print(faces.size // 3)  # 12
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    device = vertices.device
    solid = solid_from_mesh(vertices, faces, 0, "")
    if solid.is_empty:
        return mesh_from_solid(solid, device)
    # ``Manifold::Simplify``: ``RemoveDegenerates``, then ``Decimate(tolerance)`` (its own
    # ``CleanupTopology``, then the collapse rounds) and ``SortGeometry`` in the box the solid had
    # before (it does not ``CalculateBBox``).
    epsilon = solid.epsilon
    mesh = halfedge_mesh_from_solid(solid)
    sizes = remove_degenerates(mesh, (solid.faces.size, solid.n_vertices), epsilon, device)
    sizes = simplify_topology(mesh, sizes, 0, epsilon, epsilon, device, cleanup_only=True)
    sizes = _decimate(mesh, sizes, epsilon, max(epsilon, float(tolerance)) ** 2)
    return mesh_from_solid(
        finish_solid(mesh, sizes, epsilon, solid.tolerance, device, (solid.lower, solid.upper)),
        device,
    )


def _decimate(
    mesh: HalfedgeMesh, sizes: tuple[int, int], epsilon: float, max_cost: float
) -> tuple[int, int]:
    """
    ``Decimate``'s collapse rounds on a halfedge mesh, in place; returns its new counts.

    A round prices the edges, sorts the affordable mergers by total cost and edits down them,
    greedily. CUDA commits the edits that cannot meet side by side, the CPU (for a small CUDA mesh
    too) one after another; the mesh is the same, its numbering included.
    """
    device = mesh.start.device
    n_h, _ = sizes
    capacity = mesh.pos.shape[0]
    inf, nan = float("inf"), float("nan")
    merger_cost = _launch.full(n_h, wp.vec3d(inf, inf, nan), dtype=wp.vec3d, device=device)
    merger_pos = _launch.full(n_h, wp.vec3d(nan, nan, nan), dtype=wp.vec3d, device=device)
    visited = _launch.zeros(capacity, dtype=wp.int32, device=device)
    total_cost = _launch.zeros(capacity, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_remesh.decimate_price_halfedges,
        dim=n_h,
        inputs=[mesh, epsilon, visited, total_cost],
        outputs=[merger_cost, merger_pos],
        device=device,
    )
    if wp.get_device(device).is_cuda and n_h > _DECIMATE_HOST_MAX:
        return _decimate_rounds(
            mesh, sizes, epsilon, max_cost, merger_cost, merger_pos, visited, total_cost
        )
    struct = mesh
    if wp.get_device(device).is_cuda:
        struct = mesh_to_host(mesh, sizes)
        host = struct.start.device
        merger_cost = _launch.clone(merger_cost, device=host)
        merger_pos = _launch.clone(merger_pos, device=host)
        visited = _launch.zeros(capacity, dtype=wp.int32, device=host)
        total_cost = _launch.zeros(capacity, dtype=wp.float64, device=host)
    counts = _decimate_rounds_serial(
        struct, sizes, epsilon, max_cost, merger_cost, merger_pos, visited, total_cost
    )
    return counts if struct is mesh else mesh_from_host(mesh, struct)


# Halfedges up to which one CPU thread beats the sub-rounds' launches on a CUDA mesh.
_DECIMATE_HOST_MAX = 1 << 14


def _decimate_rounds_serial(
    mesh: HalfedgeMesh,
    sizes: tuple[int, int],
    epsilon: float,
    max_cost: float,
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
) -> tuple[int, int]:
    """Run [`_decimate`][ordito.remesh._decimate]'s rounds in one thread, first prices given."""
    device = mesh.start.device
    n_h, n_v = sizes
    edges = _launch.empty(n_h, dtype=wp.int32, device=device)
    orbit = _launch.empty(n_h, dtype=wp.int32, device=device)
    state = _launch.array([n_h, n_v, 0, 0], dtype=wp.int32, device=device)
    # The radix sort's double-width buffers.
    candidates = _launch.empty(2 * n_h, dtype=wp.int32, device=device)
    keys = _launch.empty(2 * n_h, dtype=wp.int64, device=device)
    first = 1
    end = n_h
    while end > 0:
        _launch.launch(
            kernel_remesh.decimate_select,
            dim=1,
            inputs=[
                mesh,
                epsilon,
                max_cost,
                first,
                edges,
                merger_cost,
                merger_pos,
                visited,
                total_cost,
                state,
            ],
            outputs=[candidates, keys],
            device=device,
        )
        first = 0
        # Host readback (a host array): the candidate count sizes the sort.
        count = int(read_values(state, 3, 1)[0])
        if count == 0:
            break
        _launch.radix_sort_pairs(keys, candidates, count)
        _launch.launch(
            kernel_remesh.decimate,
            dim=1,
            inputs=[
                mesh,
                epsilon,
                candidates,
                merger_cost,
                merger_pos,
                edges,
                orbit,
                visited,
                total_cost,
                state,
            ],
            device=device,
        )
        # Host readback (a host array): the live edges left, and whether the round changed any.
        end, _, changed = (int(x) for x in read_values(state, 0, 3))
        if changed == 0:
            break
    # Host readback: the rounds split vertices, and the counts size the compaction.
    n_h_out, n_v_out = read_values(mesh.sizes, 0, 2)
    return int(n_h_out), int(n_v_out)


def _decimate_rounds(  # cuda only
    mesh: HalfedgeMesh,
    sizes: tuple[int, int],
    epsilon: float,
    max_cost: float,
    merger_cost: wp.array[wp.vec3d],
    merger_pos: wp.array[wp.vec3d],
    visited: wp.array[wp.int32],
    total_cost: wp.array[wp.float64],
) -> tuple[int, int]:
    """Run [`_decimate`][ordito.remesh._decimate]'s rounds on CUDA, first prices given."""
    device = mesh.start.device
    n_h, n_v = sizes
    capacity = mesh.pos.shape[0]
    edges = od.array.arange(n_h, device=device)
    # The radix sort's double-width buffers; ``slots`` holds each scan in turn.
    candidates = _launch.empty(2 * n_h, dtype=wp.int32, device=device)
    keys = _launch.empty(2 * n_h, dtype=wp.int64, device=device)
    slots = _launch.empty(n_h, dtype=wp.int32, device=device)
    pending = odt.empty_2d((2, n_h), wp.int32, device=device)
    dead = odt.as_dense(pending[0])
    work = kernel_remesh.DecimateRound()
    work.merger_cost = merger_cost
    work.merger_pos = merger_pos
    work.candidates = candidates
    work.visited = visited
    work.total_cost = total_cost
    work.bids = _launch.full(capacity, _NO_BID, dtype=wp.int64, device=device)
    work.marks = _launch.zeros(capacity, dtype=wp.int32, device=device)
    work.admitted = _launch.empty(n_h, dtype=wp.int32, device=device)
    # The append counters, then ``decimate_finish_block``'s summary.
    counts = _launch.zeros(5, dtype=wp.int32, device=device)
    work.counts = _launch.view(counts, 0, 3)
    summary = _launch.view(counts, 3, 5)
    base = [0, 0, 0]
    sub_round = 0
    end = n_h
    while True:
        _launch.launch(
            kernel_remesh.decimate_flag_candidates,
            dim=end,
            inputs=[mesh, max_cost, edges, merger_cost],
            outputs=[slots],
            device=device,
        )
        listed = _launch.view(slots, 0, end)
        _launch.array_scan(listed, listed)
        _launch.launch(
            kernel_remesh.decimate_emit_candidates,
            dim=end,
            inputs=[mesh, max_cost, edges, merger_cost, slots],
            outputs=[candidates, keys],
            device=device,
        )
        # Host readback: the candidate count sizes the sort and the sub-rounds.
        count = int(read_scalar(listed))
        if count == 0:
            break
        _launch.radix_sort_pairs(keys, candidates, count)
        visited.zero_()
        changed = 0
        first_vertex = n_v
        n_pending = 0
        taken = 0
        row = 0
        while taken < count or n_pending > 0:
            fresh = count - taken
            dim = n_pending + fresh
            sub_round += 1
            round_key = (_DECIMATE_SUB_ROUNDS - sub_round) << 32
            if fresh == 0 and dim <= _DECIMATE_BLOCK_MAX:
                # The sort is done with ``keys`` and the scan with ``slots``: the splits number
                # their vertices in one and orbit in the other.
                _launch.launch_tiled(
                    kernel_remesh.decimate_finish_block,
                    dim=1,
                    inputs=[
                        mesh,
                        work,
                        epsilon,
                        pending,
                        row,
                        n_pending,
                        round_key,
                        sub_round,
                        wp.vec3i(*base),
                        first_vertex,
                        slots,
                    ],
                    outputs=[keys, summary],
                    block_dim=kernel_remesh.DECIMATE_FINISH_BLOCK_DIM,
                    device=device,
                )
                # Host readback: whether the round changed any edge, and the vertices it added.
                *now, taken_sub_rounds, n_v = (int(x) for x in read_values(counts, 0, 5))
                changed += sum(_counted_since(base, now)[1:])
                base = now
                sub_round += taken_sub_rounds
                break
            _launch.launch(
                kernel_remesh.decimate_reserve,
                dim=dim,
                inputs=[mesh, work, pending, row, n_pending, taken, round_key],
                device=device,
            )
            _launch.launch(
                kernel_remesh.decimate_admit,
                dim=dim,
                inputs=[
                    mesh,
                    work,
                    epsilon,
                    pending,
                    row,
                    n_pending,
                    taken,
                    round_key,
                    sub_round,
                    wp.vec3i(*base),
                ],
                device=device,
            )
            # Host readback: how many mergers the sub-round admits and puts off, the next
            # launches' sizes.
            now = [int(x) for x in read_values(counts, 0, 3)]
            n_pending, n_plain, n_splitting = _counted_since(base, now)
            base = now
            taken += fresh
            row = 1 - row
            if n_plain > 0:
                _launch.launch(
                    kernel_remesh.decimate_apply, dim=n_plain, inputs=[mesh, work], device=device
                )
            if n_splitting > 0:
                _launch.launch(
                    kernel_remesh.decimate_apply_splitting,
                    dim=1,
                    inputs=[mesh, work, n_splitting, first_vertex, slots],
                    outputs=[keys],
                    device=device,
                )
                # Host readback: the vertices the splits added.
                n_v = int(read_values(mesh.sizes, 1, 1)[0])
            changed += n_plain + n_splitting
        if changed == 0:
            break
        if n_v > first_vertex:
            _rename_added_vertices(mesh, n_h, first_vertex, n_v, keys)
        _launch.launch(
            kernel_remesh.decimate_refresh_normals,
            dim=n_h // 3,
            inputs=[mesh, visited],
            device=device,
        )
        _launch.launch(
            kernel_remesh.decimate_flag_live,
            dim=end,
            inputs=[mesh, edges],
            outputs=[slots],
            device=device,
        )
        _launch.array_scan(listed, listed)
        for kernel in (
            kernel_remesh.decimate_list_dead_slots,
            kernel_remesh.decimate_fill_dead_slots,
        ):
            _launch.launch(kernel, dim=end, inputs=[mesh, end, edges, slots, dead], device=device)
        # Host readback: the live edges left, the next round's launch size.
        end = int(read_scalar(listed))
        if end == 0:
            break
        _launch.launch(
            kernel_remesh.decimate_price_live,
            dim=end,
            inputs=[mesh, epsilon, edges, merger_cost, merger_pos, visited, total_cost],
            device=device,
        )
    return n_h, n_v


# A vertex no merger bids on, and the sub-rounds a key has room to count down from.
_NO_BID = (1 << 63) - 1
_DECIMATE_SUB_ROUNDS = 1 << 30
# Pending mergers one block finishes faster than launches with a readback a sub-round.
_DECIMATE_BLOCK_MAX = 512


def _counted_since(before: list[int], now: list[int]) -> list[int]:
    """Return what running ``int32`` counters added between two readbacks, a wrap included."""
    return [(b - a) & 0xFFFFFFFF for a, b in zip(before, now, strict=True)]


def _rename_added_vertices(  # cuda only
    mesh: HalfedgeMesh, n_h: int, first_vertex: int, n_v: int, keys: wp.array[wp.int64]
) -> None:
    """Renumber the vertices from ``first_vertex`` on in the order of their ``keys``."""
    device = mesh.start.device
    added = n_v - first_vertex
    order = _launch.empty(2 * added, dtype=wp.int32, device=device)
    _launch.copy(order, od.array.arange(added, device=device), count=added)
    _launch.radix_sort_pairs(keys, order, added)
    renamed = _launch.empty(added, dtype=wp.int32, device=device)
    positions = _launch.empty(added, dtype=wp.vec3d, device=device)
    _launch.launch(
        kernel_remesh.decimate_rename_positions,
        dim=added,
        inputs=[mesh, first_vertex, order],
        outputs=[renamed, positions],
        device=device,
    )
    _launch.copy(mesh.pos, positions, dest_offset=first_vertex, count=added)
    _launch.launch(
        kernel_remesh.decimate_rename_starts,
        dim=n_h,
        inputs=[mesh, first_vertex, renamed],
        device=device,
    )


def subdivide_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n: int | None = None,
    *,
    length: float | None = None,
    tolerance: float | None = None,
    min_sharp_angle: float = 52.5,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Return a closed mesh refined onto a smooth surface through its vertices, keeping sharp edges.

    Each edge becomes a curve leaving its ends along the surface's tangent planes, circular where
    it can be, and each face a patch between its edges' curves. Edges bent past
    ``min_sharp_angle`` stay creases: a vertex takes one normal for each group of faces between
    them. Pairs of triangles whose four corners are near right angles are smoothed as one quad.
    The refinement is chosen by exactly one of ``n``, ``length`` and ``tolerance``.

    Parameters
    ----------
    vertices, faces
        ``(n_vertices,)`` and ``(3 * n_faces,)`` closed, consistently wound mesh.
    n
        The pieces each edge is split into, each face tiled to match; ``1`` returns the mesh as
        [`union`][ordito.boolean.union] lays out a result.
    length
        Split each edge into ``floor(|edge| / length)`` added vertices instead, evenly spaced.
    tolerance
        Split each edge until the faceted result is within about this distance of the smooth
        surface instead; curved regions take more vertices than flat ones.
    min_sharp_angle
        Degrees: edges whose faces meet at more than this stay sharp.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_vertices_out,)`` the input vertices and the added ones, on the smooth surface.
    faces : wp.array[wp.int32]
        ``(3 * n_faces_out,)`` result triangles.

    Raises
    ------
    RuntimeError
        If ``vertices`` and ``faces`` are not on one device.
    ValueError
        If not exactly one of ``n``, ``length`` and ``tolerance`` is given, ``n`` is below one,
        ``length`` or ``tolerance`` is zero or not finite, the mesh is not closed, has an edge
        shared by more than two faces, or is not consistently wound, or the result would have
        more triangles than ``int32`` indices can number.

    See Also
    --------
    [`remesh.subdivide`][ordito.remesh.subdivide]
    [`remesh.subdivide_to_size`][ordito.remesh.subdivide_to_size]

    Notes
    -----
    Manifold's ``Manifold.calculate_normals(min_sharp_angle).smooth_by_normals()`` followed by
    ``refine``, ``refine_to_length`` or ``refine_to_tolerance``.

    Examples
    --------
    ```python
    import ordito as od

    vertices, faces = od.remesh.subdivide_smooth(*od.creation.icosphere(subdivisions=1), 3)
    print(faces.size // 3)  # 720
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if sum(x is not None for x in (n, length, tolerance)) != 1:
        raise ValueError("pass exactly one of n, length and tolerance")
    if n is not None and n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    target = abs(float(length if length is not None else tolerance or 0.0))
    if n is None and (target == 0.0 or not math.isfinite(target)):
        raise ValueError(f"length or tolerance must be finite and nonzero, got {target}")
    device = vertices.device
    solid = solid_from_mesh(vertices, faces, 0, "")
    if solid.is_empty or n == 1:
        return mesh_from_solid(solid, device)
    # ``CalculateNormals`` and ``SmoothByNormals``, then ``Refine(n)``, ``RefineToLength`` or
    # ``RefineToTolerance``: tangents from the normals, then the refined vertices on the surface
    # they define, normals and coplanar groups recomputed and sorted in the new box.
    n_h = solid.faces.size
    twins = halfedge_twins(solid.faces, solid.n_vertices, validate=False)
    tangents = _smoothing_tangents(solid, twins, float(min_sharp_angle))
    inside = _launch.empty(n_h, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.quad_diagonal_flags,
        dim=n_h,
        inputs=[tangents],
        outputs=[inside],
        device=device,
    )
    sub = _subdivide(
        solid,
        twins,
        inside,
        (int(n) if n is not None else 1) - 1,
        target if length is not None else 0.0,
        tangents,
        target if tolerance is not None else 0.0,
    )
    positions = _launch.empty(sub.bary_tri.size, dtype=wp.vec3d, device=device)
    _launch.launch(
        kernel_remesh.interp_tri_positions,
        dim=sub.bary_tri.size,
        inputs=[solid.positions, solid.faces, twins, inside, tangents, sub.bary_tri, sub.bary_uvw],
        outputs=[positions],
        device=device,
    )
    lower, upper = positions_box(positions)
    smoothed = solid_from_positions(
        positions, sub.faces, 0, solid.epsilon, solid.tolerance, lower, upper, ""
    )
    return mesh_from_solid(smoothed, device)


def _smoothing_tangents(
    solid: Solid, twins: wp.array[wp.int32], min_sharp_angle: float
) -> wp.array[wp.vec4d]:
    """
    ``SetNormals(min_sharp_angle)`` then ``CreateTangents()``.

    Each halfedge's weighted cubic Bezier tangent from its start's normal property, a quad's
    diagonal marked with weight ``-1``.
    """
    device = solid.positions.device
    n_h = solid.faces.size
    n_v = solid.n_vertices
    first = _launch.full(n_v, 2147483647, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_solid.least_outgoing_halfedges,
        dim=n_h,
        inputs=[solid.faces],
        outputs=[first],
        device=device,
    )
    normals = _launch.empty(n_h, dtype=wp.vec3d, device=device)
    _launch.launch(
        kernel_remesh.smoothing_corner_normals,
        dim=n_v,
        inputs=[
            solid.positions,
            solid.faces,
            twins,
            solid.face_normals,
            solid.vertex_normals,
            first,
            max(min_sharp_angle, 1e-4),
        ],
        outputs=[normals],
        device=device,
    )
    tangents = _launch.empty(n_h, dtype=wp.vec4d, device=device)
    fixed = _launch.zeros(n_h, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.create_tangents,
        dim=n_v,
        inputs=[
            solid.positions,
            solid.faces,
            twins,
            solid.face_normals,
            solid.vertex_normals,
            normals,
            first,
        ],
        outputs=[tangents, fixed],
        device=device,
    )
    _launch.launch(
        kernel_remesh.distribute_tangents,
        dim=n_v,
        inputs=[solid.positions, solid.faces, twins, solid.vertex_normals, first, tangents, fixed],
        device=device,
    )
    # ``MarkQuads``: the candidates' costs, then its greedy pass in their order.
    costs = _launch.empty(n_h, dtype=wp.float64, device=device)
    _launch.launch(
        kernel_remesh.quad_costs,
        dim=n_h,
        inputs=[solid.faces, twins, tangents, fixed],
        outputs=[costs],
        device=device,
    )
    if wp.get_device(device).is_cuda and _pair_quads(solid.faces, twins, costs, tangents):
        return tangents
    # Host readback: the greedy pass takes the candidates in ``std::stable_sort``'s cost order.
    costs_np = read_array(costs)
    candidates = np.flatnonzero(costs_np >= 0.0)
    if candidates.size > 0:
        order = candidates[np.argsort(costs_np[candidates], kind="stable")]
        _launch.launch(
            kernel_remesh.mark_quads,
            dim=1,
            inputs=[_launch.array(order.astype(np.int32), dtype=wp.int32, device=device), twins],
            outputs=[tangents],
            device=device,
        )
    return tangents


# Rounds of ``kernels/remesh.pair_quads`` between two reads of whether any face still waits.
_PAIR_QUADS_ROUNDS = 4


def _pair_quads(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    costs: wp.array[wp.float64],
    tangents: wp.array[wp.vec4d],
) -> bool:
    """
    Mark ``MarkQuads``' quads in rounds over every face; ``False`` when they ran out unfinished.

    What the rounds marked stands, and the serial pass over all the candidates finishes from it.
    """
    device = faces.device
    n_t = faces.size // 3
    paired = _launch.zeros(n_t + 1, dtype=wp.int32, device=device)
    waiting = _launch.view(paired, n_t, n_t + 1)
    turn = 0
    while turn < max(n_t // 64, 64):
        for _ in range(_PAIR_QUADS_ROUNDS):
            turn += 1
            _launch.launch(
                kernel_remesh.pair_quads,
                dim=n_t,
                inputs=[faces, twins, costs, turn, paired, tangents],
                outputs=[waiting],
                device=device,
            )
        # Host readback: the last round that left a face waiting ends the loop when it is not this.
        if read_scalar(waiting) != turn:
            return True
    return False


class _Subdivision(NamedTuple):
    """``Subdivide``'s triangles, their inherited attributes, and every vertex's barycentric."""

    faces: wp.array[wp.int32]
    face_normals: wp.array[wp.vec3d]
    face_mesh: wp.array[wp.int32]
    face_coplanar: wp.array[wp.int32]
    bary_tri: wp.array[wp.int32]
    bary_uvw: wp.array[wp.vec4d]


def _subdivide(
    solid: Solid,
    twins: wp.array[wp.int32],
    inside: wp.array[wp.int32],
    added: int,
    length: float,
    tangents: wp.array[wp.vec4d] | None = None,
    tolerance: float = 0.0,
) -> _Subdivision:
    """
    ``Impl::Subdivide``: split the edges and tile each face with its sides' cached partition.

    A quad is the face whose diagonal ``inside`` marks. Vertices keep their indices, each edge's
    added vertices follow in edge order, then each face's interior ones; every vertex records the
    face (a quad's lower triangle) and the barycentric it sits at.
    """
    device = solid.positions.device
    n_h = solid.faces.size
    n_v = solid.n_vertices
    n_t = solid.n_faces
    ranks, forward = offsets_buffer(n_h, device)
    _launch.launch(
        kernel_remesh.forward_halfedge_flags,
        dim=n_h,
        inputs=[solid.faces],
        outputs=[forward],
        device=device,
    )
    # ``ranks[h]`` is then each forward halfedge's edge index.
    n_edges = scan_count(forward)
    added_offsets, added_counts = offsets_buffer(n_edges, device)
    edge_halfedge = _launch.empty(n_edges, dtype=wp.int32, device=device)
    if tangents is None:
        tangents = _launch.empty(1, dtype=wp.vec4d, device=device)
    # ``RefineToTolerance`` keeps some interior: its raw counts feed a second pass.
    raw = added_counts
    if tolerance > 0.0:
        raw = _launch.zeros(n_edges, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.refine_edge_added,
        dim=n_h,
        inputs=[
            solid.positions,
            solid.faces,
            twins,
            ranks,
            inside,
            tangents,
            added,
            length,
            tolerance,
        ],
        outputs=[raw, edge_halfedge],
        device=device,
    )
    if tolerance > 0.0:
        _launch.launch(
            kernel_remesh.keep_interior_added,
            dim=n_h,
            inputs=[solid.faces, twins, ranks, inside, raw],
            outputs=[added_counts],
            device=device,
        )
    n_added = scan_count(added_counts)
    keys = odt.empty_2d((n_t, 4), wp.int32, device=device)
    _launch.launch(
        kernel_remesh.refine_face_keys,
        dim=n_t,
        inputs=[solid.faces, twins, ranks, inside, added_offsets],
        outputs=[keys],
        device=device,
    )
    unique_keys, face_key, key_counts = od.grouping.unique_rows(
        keys, return_inverse=True, return_counts=True
    )
    # Host readback: the partitions are built on the host, one per distinct set of divisions.
    keys_np = read_array(unique_keys)
    counts_np = read_array(key_counts).astype(np.int64)
    # The result's indices are ``int32``: its size is checked before any partition is built.
    bound_np = np.minimum(_triangle_bound(keys_np), INT32_MAX) * counts_np
    if float(bound_np.sum()) > INT32_MAX // 3:
        raise ValueError("the refinement has too many triangles for int32 indices")
    partitions = [_partition((int(a), int(b), int(c), int(d))) for a, b, c, d in keys_np]
    key_triangles_np = np.cumsum([0] + [len(tris) for _, tris in partitions], dtype=np.int64)
    key_vertices_np = np.cumsum([0] + [len(bary) for bary, _ in partitions], dtype=np.int64)
    key_interior_np = np.diff(key_vertices_np) - keys_np.sum(axis=1)
    first_interior = n_v + n_added
    n_new_t = int((np.diff(key_triangles_np) * counts_np).sum())
    n_new_v = first_interior + int((key_interior_np * counts_np).sum())
    partition_triangles = np.asarray(
        [t for _, tris in partitions for t in tris], dtype=np.int32
    ).reshape(-1, 3)
    partition_bary = np.asarray(
        [b for bary, _ in partitions for b in bary], dtype=np.float64
    ).reshape(-1, 4)

    def upload(values: np.ndarray) -> wp.array[wp.int32]:
        return _launch.array(values.astype(np.int32), dtype=wp.int32, device=device)

    key_triangles = upload(key_triangles_np)
    triangle_offsets = _launch.empty(n_t + 1, dtype=wp.int32, device=device)
    interior_offsets = _launch.empty(n_t + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.refine_face_counts,
        dim=n_t,
        inputs=[face_key, key_triangles, upload(key_interior_np), first_interior],
        outputs=[triangle_offsets, interior_offsets],
        device=device,
    )
    _launch.array_scan(triangle_offsets, triangle_offsets)
    _launch.array_scan(interior_offsets, interior_offsets)
    bary_tri = _launch.empty(n_new_v, dtype=wp.int32, device=device)
    bary_uvw = _launch.empty(n_new_v, dtype=wp.vec4d, device=device)
    last = _launch.full(n_v, -1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.last_corner_halfedges,
        dim=n_h,
        inputs=[solid.faces, inside],
        outputs=[last],
        device=device,
    )
    _launch.launch(
        kernel_remesh.refine_retained_bary,
        dim=n_v,
        inputs=[twins, inside, last],
        outputs=[bary_tri, bary_uvw],
        device=device,
    )
    _launch.launch(
        kernel_remesh.refine_edge_bary,
        dim=n_edges,
        inputs=[twins, inside, edge_halfedge, added_offsets, n_v],
        outputs=[bary_tri, bary_uvw],
        device=device,
    )
    faces = _launch.empty(3 * n_new_t, dtype=wp.int32, device=device)
    face_normals = _launch.empty(n_new_t, dtype=wp.vec3d, device=device)
    face_mesh = _launch.empty(n_new_t, dtype=wp.int32, device=device)
    face_coplanar = _launch.empty(n_new_t, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_remesh.refine_faces,
        dim=n_t,
        inputs=[
            solid.faces,
            twins,
            ranks,
            inside,
            added_offsets,
            n_v,
            face_key,
            key_triangles,
            upload(key_vertices_np),
            _launch.array(partition_triangles, dtype=wp.vec3i, device=device),
            _launch.array(partition_bary, dtype=wp.vec4d, device=device),
            triangle_offsets,
            interior_offsets,
            solid.face_normals,
            solid.face_mesh,
            solid.face_coplanar,
        ],
        outputs=[faces, face_normals, face_mesh, face_coplanar, bary_tri, bary_uvw],
        device=device,
    )
    return _Subdivision(faces, face_normals, face_mesh, face_coplanar, bary_tri, bary_uvw)


def _triangle_bound(keys_np: np.ndarray) -> np.ndarray:
    """
    ``Partition::NumTriBound`` of each face's sorted divisions, zero for a quad's upper half.

    A quad's ``2 (max(n0, n2) + 1) (max(n1, n3) + 1)``; a triangle's interior bounded by the product
    of its two shorter sides, or for an obtuse one by its strips' height, plus its perimeter.
    """
    n = keys_np.astype(np.float64)
    quad = 2.0 * (np.maximum(n[:, 0], n[:, 2]) + 1) * (np.maximum(n[:, 1], n[:, 3]) + 1)
    s = -np.sort(-n[:, :3], axis=1)
    perimeter = s[:, 0] + s[:, 1] + s[:, 2]
    bound = 2.0 * (s[:, 1] + 1) * (s[:, 2] + 1) + perimeter
    # ``ObtuseSplit``'s height, zero for a triangle it does not split.
    f = s[:, 2] * s[:, 2] + s[:, 0] * s[:, 0]
    split = (s[:, 1] != 1) & ~(s[:, 1] * s[:, 1] > f - math.sqrt(2.0) * s[:, 0] * s[:, 2])
    with np.errstate(divide="ignore", invalid="ignore"):
        ns = np.minimum(s[:, 0] - 2, _round_half_away_np((f - s[:, 1] * s[:, 1]) / (2.0 * s[:, 0])))
        nh = np.fmax(1.0, _round_half_away_np(np.sqrt(s[:, 2] * s[:, 2] - ns * ns)))
    split_bound = np.minimum(bound, 2.0 * (s[:, 1] + s[:, 2] + 2) * (nh + 1) + perimeter)
    triangle = np.where(split, split_bound, bound)
    return np.where(n[:, 0] == 0, 0.0, np.where(n[:, 3] > 0, quad, triangle))


def _round_half_away_np(x: np.ndarray) -> np.ndarray:
    """``std::round`` of each entry: to the nearest integer, halves away from zero."""
    return np.copysign(np.floor(np.abs(x) + 0.5), x)


def _partition(
    n: tuple[int, int, int, int],
) -> tuple[list[tuple[float, float, float, float]], list[tuple[int, int, int]]]:
    """
    ``Partition::GetCachedPartition`` of the sorted side divisions ``n``.

    A quad's when ``n[3]`` is positive, a triangle's (``n[0] >= n[1] >= n[2]``) otherwise,
    nothing for all zeros. Purely topological: each vertex's barycentric (corners, then each
    side's added vertices, then the interior) and the sub-triangles over them, cached by the
    divisions.
    """
    cached = _PARTITIONS.get(n)
    if cached is not None:
        return cached
    bary: list[tuple[float, float, float, float]] = []
    tris: list[tuple[int, int, int]] = []
    if n[0] > 0 and n[3] > 0:  # quad
        bary.extend(
            [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0)]
        )
        offsets = [4, 0, 0, 0]
        for i in range(4):
            if i > 0:
                offsets[i] = offsets[i - 1] + n[i - 1] - 1
            next_bary = bary[(i + 1) % 4]
            for j in range(1, n[i]):
                bary.append(_lerp4(bary[i], next_bary, j / n[i]))
        _partition_quad(
            tris, bary, [0, 1, 2, 3], offsets, [k - 1 for k in n], [True, True, True, True]
        )
    elif n[0] > 0:
        _triangle_partition(bary, tris, (n[0], n[1], n[2]))
    _PARTITIONS[n] = (bary, tris)
    return bary, tris


def _triangle_partition(
    bary: list[tuple[float, float, float, float]],
    tris: list[tuple[int, int, int]],
    n: tuple[int, int, int],
) -> None:
    """``GetCachedPartition``'s triangle branch, sides of ``n[0] >= n[1] >= n[2]`` pieces."""
    bary.extend([(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)])
    for i in range(3):
        next_bary = bary[(i + 1) % 3]
        for j in range(1, n[i]):
            bary.append(_lerp4(bary[i], next_bary, j / n[i]))
    offsets = (3, 3 + n[0] - 1, 3 + n[0] - 1 + n[1] - 1)
    f = float(n[2] * n[2] + n[0] * n[0])
    if n[1] == 1:
        if n[0] == 1:
            tris.append((0, 1, 2))
        else:
            _partition_fan(tris, (0, 1, 2), n[0] - 1, offsets[0])
    elif n[1] * n[1] > f - math.sqrt(2.0) * n[0] * n[2]:  # acute-ish
        tris.append((offsets[1] - 1, 1, offsets[1]))
        _partition_quad(
            tris,
            bary,
            [offsets[1] - 1, offsets[1], 2, 0],
            [-1, offsets[1] + 1, offsets[2], offsets[0]],
            [0, n[1] - 2, n[2] - 1, n[0] - 2],
            [True, True, True, True],
        )
    else:  # obtuse: split into two acute
        ns = min(n[0] - 2, int(_round_half_away((f - n[1] * n[1]) / (2 * n[0]))))
        # Height from n[0], at most n[2]. Where ns exceeds n[2] Manifold's ``std::sqrt`` is NaN
        # and ``std::max(1., NaN)`` returns its first argument, so the height is one piece.
        height_sq = n[2] * n[2] - ns * ns
        nh = int(max(1.0, _round_half_away(math.sqrt(height_sq)))) if height_sq > 0 else 1
        h_offset = len(bary)
        middle = bary[offsets[0] + ns - 1]
        for j in range(1, nh):
            bary.append(_lerp4(bary[2], middle, j / nh))
        tris.append((offsets[1] - 1, 1, offsets[1]))
        _partition_quad(
            tris,
            bary,
            [offsets[1] - 1, offsets[1], 2, offsets[0] + ns - 1],
            [-1, offsets[1] + 1, h_offset, offsets[0] + ns],
            [0, n[1] - 2, nh - 1, n[0] - ns - 2],
            [True, True, True, True],
        )
        if n[2] == 1:
            _partition_fan(tris, (0, offsets[0] + ns - 1, 2), ns - 1, offsets[0])
        elif ns == 1:
            tris.append((h_offset, 2, offsets[2]))
            _partition_quad(
                tris,
                bary,
                [h_offset, offsets[2], 0, offsets[0]],
                [-1, offsets[2] + 1, -1, h_offset + nh - 2],
                [0, n[2] - 2, ns - 1, nh - 2],
                [True, True, True, False],
            )
        else:
            tris.append((h_offset - 1, 0, offsets[0]))
            _partition_quad(
                tris,
                bary,
                [h_offset - 1, offsets[0], offsets[0] + ns - 1, 2],
                [-1, offsets[0] + 1, h_offset + nh - 2, offsets[2]],
                [0, ns - 2, nh - 1, n[2] - 2],
                [True, True, False, True],
            )


def _lerp4(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float], t: float
) -> tuple[float, float, float, float]:
    """``la::lerp`` of two barycentrics: ``a * (1 - t) + b * t``, component by component."""
    s = 1.0 - t
    return (a[0] * s + b[0] * t, a[1] * s + b[1] * t, a[2] * s + b[2] * t, a[3] * s + b[3] * t)


def _round_half_away(x: float) -> float:
    """``std::round``: to the nearest integer, halves away from zero."""
    r = math.floor(abs(x))
    if abs(x) - r >= 0.5:
        r += 1.0
    return math.copysign(r, x)


def _partition_fan(
    tris: list[tuple[int, int, int]], corners: tuple[int, int, int], added: int, offset: int
) -> None:
    """``PartitionFan``: side 0's added vertices fanned from corner 2."""
    last = corners[0]
    for i in range(added):
        nxt = offset + i
        tris.append((last, nxt, corners[2]))
        last = nxt
    tris.append((last, corners[1], corners[2]))


def _partition_quad(
    tris: list[tuple[int, int, int]],
    bary: list[tuple[float, float, float, float]],
    corners: list[int],
    offsets: list[int],
    added: list[int],
    forward: list[bool],
) -> None:
    """``PartitionQuad``: strips parallel to side 0, or a terminal fan where two sides add none."""

    def edge_vert(edge: int, index: int) -> int:
        return offsets[edge] + (index if forward[edge] else -index)

    corner = -1
    last = 3
    max_edge = -1
    for i in range(4):
        if corner == -1 and added[i] == 0 and added[last] == 0:
            corner = i
        if added[i] > 0:
            max_edge = i if max_edge == -1 else -2
        last = i
    if corner >= 0:  # terminate
        if max_edge >= 0:
            edge = [(k + max_edge) % 4 for k in range(4)]
            middle = added[max_edge] // 2
            tris.append((corners[edge[2]], corners[edge[3]], edge_vert(max_edge, middle)))
            prev = corners[edge[0]]
            for i in range(middle + 1):
                nxt = edge_vert(max_edge, i)
                tris.append((corners[edge[3]], prev, nxt))
                prev = nxt
            prev = corners[edge[1]]
            for i in range(added[max_edge] - 1, middle - 1, -1):
                nxt = edge_vert(max_edge, i)
                tris.append((corners[edge[2]], nxt, prev))
                prev = nxt
        else:
            side_vert = corners[0]
            for j in (1, 2):
                side = (corner + j) % 4
                if j == 2 and added[side] > 0:
                    tris.append((corners[side], edge_vert(side, 0), side_vert))
                else:
                    side_vert = corners[side]
                for i in range(added[side]):
                    nxt = edge_vert(side, i)
                    tris.append((corners[corner], side_vert, nxt))
                    side_vert = nxt
                if j == 2 or added[side] == 0:
                    tris.append((corners[corner], side_vert, corners[(corner + j + 1) % 4]))
        return
    partitions = 1 + min(added[1], added[3])
    new_corners = [corners[1], -1, -1, corners[0]]
    new_offsets = [offsets[1], -1, edge_vert(3, added[3] + 1), offsets[0]]
    new_added = [0, -1, 0, added[0]]
    new_forward = [forward[1], True, forward[3], forward[0]]
    for i in range(1, partitions):
        corner_offset1 = (added[1] * i) // partitions
        corner_offset3 = added[3] - 1 - (added[3] * i) // partitions
        next_offset1 = edge_vert(1, corner_offset1 + 1)
        next_offset3 = edge_vert(3, corner_offset3 + 1)
        t = i / partitions
        count = int(_round_half_away(float(added[0]) * (1.0 - t) + float(added[2]) * t))
        new_corners[1] = edge_vert(1, corner_offset1)
        new_corners[2] = edge_vert(3, corner_offset3)
        new_added[0] = abs(next_offset1 - new_offsets[0]) - 1
        new_added[1] = count
        new_added[2] = abs(next_offset3 - new_offsets[2]) - 1
        new_offsets[1] = len(bary)
        new_offsets[2] = next_offset3
        for j in range(count):
            bary.append(
                _lerp4(bary[new_corners[1]], bary[new_corners[2]], (j + 1.0) / (count + 1.0))
            )
        _partition_quad(
            tris, bary, list(new_corners), list(new_offsets), list(new_added), list(new_forward)
        )
        new_corners[0] = new_corners[1]
        new_corners[3] = new_corners[2]
        new_added[3] = new_added[1]
        new_offsets[0] = next_offset1
        new_offsets[3] = new_offsets[1] + new_added[1] - 1
        new_forward[3] = False
    new_corners[1] = corners[2]
    new_corners[2] = corners[3]
    new_offsets[1] = offsets[2]
    new_added[0] = added[1] - abs(new_offsets[0] - offsets[1])
    new_added[1] = added[2]
    new_added[2] = abs(new_offsets[2] - offsets[3]) - 1
    new_offsets[2] = offsets[3]
    new_forward[1] = forward[2]
    _partition_quad(tris, bary, new_corners, new_offsets, new_added, new_forward)
