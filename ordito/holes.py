"""
Closing mesh boundary holes, and stitching two open meshes along a rim.

Every boundary of a triangle mesh is an ordered vertex loop
([`boundary_loops`][ordito.boundary.boundary_loops], the analog of ``trimesh.repair.fill_holes``'s
``nx.cycle_basis`` and ``igl::boundary_loop_all``). Each loop of ``B`` vertices is sealed with a
purely topological triangulation -- **no smoothing or refinement**:

- [`fill_fan`][ordito.holes.fill_fan] fans ``B - 2`` triangles from the loop's first vertex,
  reusing only existing vertices (``trimesh.repair.fill_holes(use_fan=True)``).
- [`fill_cone`][ordito.holes.fill_cone] inserts one centroid vertex per hole and cones ``B``
  triangles onto it (``igl::topological_hole_fill``,
  ``trimesh.repair.stitch(insert_vertices=True)``).
- [`fill_min_weight`][ordito.holes.fill_min_weight] computes the **minimum-weight triangulation**
  of each loop (the Liepa/Klincsek interval DP): the ``B - 2`` triangles over the existing loop
  vertices that minimize a geometric metric (plane-normalized circumcircle by default, with a
  min-area fallback), avoiding chords that would duplicate existing mesh edges. This is the robust,
  general-purpose filler for non-convex and non-planar holes; it adds no vertices.

Because ``boundary_loops`` orders each loop following the face-winding direction of the boundary
half-edges, a fill triangle sharing a rim edge is emitted **reversed** on that edge so its winding
is consistent with the adjacent original face. This assumes the input mesh is consistently wound;
run [`make_winding_consistent`][ordito.repair.make_winding_consistent] first on meshes with mixed
winding.

Joining **two** open meshes across one boundary loop each is the same family and lives here too:
[`stitch`][ordito.holes.stitch] and its variants, over the loop-level engines
[`stitch_loops`][ordito.holes.stitch_loops] and
[`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight]. It is the *same* minimum-weight
machinery -- the same interval DP, rim bookkeeping and metric vocabulary -- applied to a band
between two rims rather than a cap over one.

For a smooth, well-graded patch, [`fill_smooth`][ordito.holes.fill_smooth] and
[`stitch_smooth`][ordito.holes.stitch_smooth] run a three-stage pipeline on top of the min-weight
fill/stitch: the patch is refined to a target edge length with Delaunay edge flips
([`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]) and its new interior
vertices are smoothed into the surrounding surface -- a sharp-boundary umbrella solve
([`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim]) followed by a
cross-boundary least-squares solve ([`smooth_region`][ordito.smoothing.smooth_region]), with an
optional ``natural_smooth`` collar that blends the patch into the neighbouring surface.

Not every boundary wants closing. [`extend_hole`][ordito.holes.extend_hole] and
[`build_bottom`][ordito.holes.build_bottom] *extrude* a rim -- out to a plane you place, or down to
a base fitted under each rim's own lowest point -- which leaves the mesh open with a planar rim that
a min-weight fill then closes without folding; that two-step is how a scanned shell becomes a
printable solid. [`bridge_edges`][ordito.holes.bridge_edges] and
[`bridge_edges_smooth`][ordito.holes.bridge_edges_smooth] are the *local* form of stitching: they
join one boundary edge to another with a small patch or a curved strip, leaving the rest of both
boundaries open, which is what joins two tubes at a chosen seam or adds a handle where the rim
family would consume the whole loop.
[`join_closest_components`][ordito.holes.join_closest_components] is the driver over the first of
those: it settles *which* edges to bridge, welding several open shells into one connected surface
with one rim, for a filler to close afterwards.

The return shape follows from that: a filler that only triangulates existing rim vertices returns
``faces`` alone, while one that inserts a vertex -- a cone's apex, a refined patch's interior, an
extrusion's projected ring -- returns ``(vertices, faces)``.

Every filler returns a buffer **independent of** ``faces``, including on the no-op path where there
was no hole to fill, so a caller may write into the result without disturbing its input.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Literal, NamedTuple, overload

import numpy as np
import warp as wp

# ``@wp.struct`` rebinds the decorated name to a ``Struct`` *value*, so the class itself is not
# annotatable and a helper taking a bundle has to name the instance's base instead. Private on
# Warp 1.20; an upgrade that moves it fails at import rather than silently.
from warp._src.codegen import StructInstance

import ordito as od
import ordito.typing as odt
from ordito import _launch, _serial_mesh
from ordito._common import read_array, read_scalar, read_values, require_same_device, scoped_capture
from ordito.config import is_deterministic
from ordito.constants import TOLERANCE_ZERO
from ordito.kernels import array as kernel_array
from ordito.kernels import boundary as kernel_boundary
from ordito.kernels import holes as kernel_holes
from ordito.kernels.algorithms import connected_components as kernel_connected_components


class _LoopTables(NamedTuple):
    """
    The fill's device tables of a [`_PackedLoops`][ordito.holes._PackedLoops], one upload's views.

    None of them is written, so one ``wp.array`` construction carries them all: its per-call cost
    is several times a slice's.
    """

    dp_offsets: wp.array[wp.int32]
    """``(n_loops,)`` start of each loop's ``B x B`` block in the ragged DP tables."""
    triangle_offsets: wp.array[wp.int32]
    """``(n_loops,)`` start of each loop's fill triangles."""
    loop_id: wp.array[wp.int32]
    """``(total,)`` the loop each packed position belongs to."""


class _PackedLoops(NamedTuple):
    """
    Every fillable loop of one mesh in one packed buffer, plus the host metadata to index it.

    ``flat_loops`` concatenates the loop vertex indices; loop ``ell`` occupies
    ``flat_loops[offsets[ell] : offsets[ell + 1]]`` (the package's total-terminated offsets, which
    every kernel here reads a loop's extent from). The fill's own tables
    ([`_LoopTables`][ordito.holes._LoopTables]) invert that mapping (``loop_id``, so a
    ``dim=total`` kernel can find its own loop without a search), and give where each loop's
    ``B x B`` dynamic-programming block begins in the ragged tables (the exclusive scan of
    ``sizes ** 2``) and where its fill triangles begin.

    The fill's tables are uploaded by the fill itself ([`_loop_tables`][ordito.holes._loop_tables]),
    so a stage that reads only ``offsets`` (the fan, the cone, the extension) uploads nothing.
    Loops packed without device offsets (a compaction, a subset) upload them with the fill's tables
    in one buffer when packed (``tables``), since every consumer reads the offsets at once.
    """

    flat_loops: wp.array[wp.int32]
    sizes_np: np.ndarray
    """``(n_loops,)`` host ``int64`` loop sizes."""
    offsets: wp.array[wp.int32]
    """``(n_loops + 1,)`` total-terminated device offsets of the loops."""
    tables: _LoopTables | None
    """The fill's tables, where they were uploaded with ``offsets``."""
    n_loops: int
    total: int
    max_size: int
    dp_total: int


class _FilledLoops(NamedTuple):
    """What [`_fill_packed_loops`][ordito.holes._fill_packed_loops] returns."""

    faces: wp.array[wp.int32]
    """``(3 * n_out_faces,)`` the input faces with the fill triangles appended."""
    perimeters: wp.array[wp.float32] | None
    """``(n_loops,)`` each loop's perimeter, where the rim pass measured them."""
    blocked_np: np.ndarray
    """The loops an all-or-nothing traceback left whole because no triangulation covers them."""


# Loop counts up to which ``_packed_perimeters`` reads back through ``read_values``, whose scratch
# is cached per count.
_FEW_LOOPS = 4

kernel_array.declare_block_dims(kernel_holes.__name__, (kernel_boundary.LOOP_SUM_BLOCK,))


@overload
def fill_fan(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def fill_fan(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def fill_fan(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Fill every boundary hole with a triangle fan from each loop's first vertex.

    A boundary loop of ``B`` vertices is sealed with ``B - 2`` triangles all sharing the loop's
    first vertex, reusing only existing vertices (``trimesh.repair.fill_holes(use_fan=True)``).
    The fill is topological: a fan is only geometrically ideal for convex holes. The vertex
    buffer is unchanged.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    preserve_largest_hole
        When ``True``, leave the single largest boundary loop (greatest perimeter) open and fill
        only the rest. This turns a mesh with a known disk-like topology into a single-boundary
        disk, which is the input a robust UV parametrization expects.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the boundary walk reads rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat face buffer of the original faces followed by the new fill
        triangles, on ``faces.device``. A watertight or empty mesh — or, with
        ``preserve_largest_hole``, a mesh whose only hole is the largest — is returned unchanged (a
        copy).
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the fill triangles have none (``-1``).

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    See Also
    --------
    [`fill_cone`][ordito.holes.fill_cone]
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        Far more robust on a non-convex or non-planar hole, and it also adds no vertices.
    [`boundary_loops`][ordito.boundary.boundary_loops]
    [`make_winding_consistent`][ordito.repair.make_winding_consistent]

    Notes
    -----
    Fill winding is consistent with the adjacent faces only when the input mesh is consistently
    wound (see [`make_winding_consistent`][ordito.repair.make_winding_consistent]).

    Examples
    --------
    Deleting the five faces around one vertex of an icosphere opens a hole with a five-vertex
    rim; a fan of three triangles closes it:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    keep = wp.array((faces.numpy().reshape(-1, 3) != 0).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    print(od.validation.is_watertight(vertices, faces))  # False
    filled = od.holes.fill_fan(vertices, faces)
    print(faces.shape[0] // 3, filled.shape[0] // 3)  # 315 318
    print(od.validation.is_watertight(vertices, filled))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    device = faces.device
    n_faces = faces.size // 3
    packed = (
        _hole_loops(vertices, faces, preserve_largest_hole, mates=mates) if n_faces > 0 else None
    )
    if packed is None:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)

    flat_loops, loop_offsets = packed.flat_loops, packed.offsets
    n_loops, total = packed.n_loops, packed.total
    n_tri = total - 2 * n_loops
    if n_tri <= 0:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)
    # The fan is written straight into the tail of the returned buffer, behind a copy of ``faces``.
    filled = _launch.empty(faces.size + 3 * n_tri, dtype=wp.int32, device=device)
    _launch.copy(filled, faces, count=faces.size)
    _launch.launch(
        kernel_holes.fan_faces,
        dim=total,
        inputs=[flat_loops, loop_offsets, None, odt.as_dense(filled[faces.size :])],
        device=device,
    )
    return _faces_and_provenance(vertices, faces, filled, return_provenance)


@overload
def fill_cone(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def fill_cone(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def fill_cone(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Fill every boundary hole by coning it onto a new centroid vertex.

    A boundary loop of ``B`` vertices is sealed with ``B`` triangles fanning from one new vertex
    placed at the loop's centroid (``igl::topological_hole_fill``,
    ``trimesh.repair.stitch(insert_vertices=True)``). Unlike
    [`fill_fan`][ordito.holes.fill_fan] this appends one vertex per hole, so
    the vertex buffer grows.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    preserve_largest_hole
        When ``True``, leave the single largest boundary loop (greatest perimeter) open and fill
        only the rest. This turns a mesh with a known disk-like topology into a single-boundary
        disk, which is the input a robust UV parametrization expects.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the boundary walk reads rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` original vertices followed by one centroid per filled hole, on
        ``vertices.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` original faces followed by the new cone triangles, on
        ``faces.device``. A watertight or
        empty mesh — or, with ``preserve_largest_hole``, a mesh whose only hole is the largest —
        is returned unchanged (copies).
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every input vertex and face is its own
        source, each centroid averages its rim's vertices with equal weights, so a float field
        carried through it gets its rim's mean, and the cone triangles have no source (``-1``).

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    See Also
    --------
    [`fill_fan`][ordito.holes.fill_fan]
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        Far more robust on a non-convex or non-planar hole, and unlike this it adds no vertices.
    [`boundary_loops`][ordito.boundary.boundary_loops]
    [`make_winding_consistent`][ordito.repair.make_winding_consistent]

    Notes
    -----
    Fill winding is consistent with the adjacent faces only when the input mesh is consistently
    wound (see [`make_winding_consistent`][ordito.repair.make_winding_consistent]).

    Examples
    --------
    Deleting the five faces around one vertex of an icosphere opens a hole with a five-vertex
    rim; the cone adds one vertex at its centre and five triangles:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    keep = wp.array((faces.numpy().reshape(-1, 3) != 0).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    filled_vertices, filled_faces = od.holes.fill_cone(vertices, faces)
    print(vertices.shape, filled_vertices.shape)  # (161,) (162,)
    print(filled_faces.shape[0] // 3)  # 320
    print(od.validation.is_watertight(filled_vertices, filled_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    n_faces = faces.size // 3
    packed = (
        _hole_loops(vertices, faces, preserve_largest_hole, mates=mates) if n_faces > 0 else None
    )
    if packed is None:
        return _mesh_and_provenance(
            vertices, faces, _launch.clone(vertices), _launch.clone(faces), return_provenance
        )
    new_vertices, new_faces = _cone_packed_loops(vertices, faces, packed)
    if not return_provenance:
        return new_vertices, new_faces
    operator = _cone_operator(vertices.size, packed)
    provenance = _appended_provenance(
        vertices.size, faces.size // 3, new_faces, new_vertices.size, operator=operator
    )
    return new_vertices, new_faces, provenance


# Fill-metric name -> kernel selector (must match the METRIC_* constants in
# kernels/holes.py).
_METRIC_IDS = {
    "plane_normalized": 0,
    "min_area": 1,
    "circumscribed": 2,
    "plane": 3,
    "min_tri_angle": 4,
    "edge_length": 5,
    "universal": 6,
    "max_dihedral": 7,
    "complex_fill": 8,
}
# Metrics that accumulate with ``max`` instead of ``sum`` (kernel COMBINE_MAX == 1); default sum.
_METRIC_COMBINE = {"max_dihedral": 1}
# The metrics whose per-triangle or per-edge term can *be* ``BAD_METRIC`` -- a flipped, tilted or
# degenerate triangle, a folded dihedral -- and so the only ones whose total reaching it means a bad
# triangle was forced, which is what the ``min_area`` retry is for. The others never score a term
# as bad; their total reaches ``BAD_METRIC`` only as a genuine sum (``min_tri_angle`` charges
# ``exp(25 * sin 60)`` ~ 2.5e9 per sliver, so four slivers do it), and retrying those under
# ``min_area`` would silently answer a different question than the one asked.
_METRICS_WITH_BAD_TERMS = frozenset({"plane_normalized", "plane", "complex_fill"})


class _EdgeTable(NamedTuple):
    """
    Device rim-edge lookups for the pre-DP hole-fill stage.

    [`_rim_opposite`][ordito.holes._rim_opposite] finds, per rim edge, the opposite vertex of its
    single adjacent face (and that it has exactly one); a ``(n_vertices,)`` slot scratch supports
    the forbidden-chord mask of every loop at once
    ([`_mark_forbidden_chords`][ordito.holes._mark_forbidden_chords]). Both answers are rim-sized,
    so neither builds a table of the mesh's edges: the one sort is of the rim's own keys.
    ``n_vertices`` is given by a caller whose face indices are known to lie below it, and
    ``len(vertices)`` otherwise. ``flag`` is a zeroed one-entry view the two face passes raise when
    a corner lies outside ``[0, n_vertices)``, skipping it rather than reading out of bounds; the
    caller reads it back with its own last readback and raises (``_raise_face_range``).
    """

    vertices: wp.array[wp.vec3]
    faces: wp.array[wp.int32]
    flag: wp.array[wp.int32]
    n_vertices: int
    base: wp.uint64
    """The radix of the undirected rim keys, ``n_vertices``."""
    key_bits: int
    """The low bits the rim sort orders."""


class _RimSort(NamedTuple):
    """
    The rim sort's double-width key and slot buffers, for ``total`` rim slots.

    A producer writes each slot's key and the identity payload into the first ``total`` entries
    (``kernels/holes.write_rim_sort_entry``); the upper halves are the sort's scratch. The slots
    are the front half of ``ints``, a ``(4 * total,)`` ``RIM_NO_FACE``-filled buffer whose back half
    is [`_rim_opposite`][ordito.holes._rim_opposite]'s face table and validity, so the fill that
    table needs is this buffer's.
    """

    keys: wp.array[wp.uint64]
    """``(2 * total,)``."""
    slots: wp.array[wp.int32]
    """``(2 * total,)``, the front half of ``ints``."""
    ints: wp.array[wp.int32]


@overload
def fill_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    resolve_multiple_edges: bool = True,
    preserve_largest_hole: bool = False,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def fill_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    resolve_multiple_edges: bool = True,
    preserve_largest_hole: bool = False,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def fill_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    resolve_multiple_edges: bool = True,
    preserve_largest_hole: bool = False,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Fill every boundary hole with a minimum-weight triangulation over its existing vertices.

    The classic Liepa/Klincsek interval dynamic program: each boundary loop of ``B`` vertices is
    sealed with the ``B - 2`` triangles that minimize a geometric metric, reusing only existing
    vertices (the vertex buffer is unchanged). This is far more robust
    than [`fill_fan`][ordito.holes.fill_fan] for non-convex or non-planar holes
    and, unlike [`fill_cone`][ordito.holes.fill_cone], adds no vertices.

    The ``O(B^3)`` DP runs on device as one parallel kernel launch per triangulation span, and
    **every hole is solved in the same launches**: the per-loop ``B x B`` tables are packed into one
    ragged buffer, so the launch count is ``max(B) - 1`` for the whole mesh rather than ``B - 1``
    per hole, and the chord test, the plane normals and the min-area fallback decision are likewise
    one pass each. The traceback runs on the device too, one thread per rim, so the predecessor
    table never crosses the bus. A mesh with many small holes therefore costs about what one hole
    costs.

    Each span launch puts a **block** on every interval rather than a thread, with the block's lanes
    striding the apex loop and a two-stage tile reduction picking the winner: the interval grid is
    only ``n_loops * (max(B) - span)`` wide, so a mesh with a couple of long rims would otherwise
    have only a few hundred threads carrying the whole cubic term. The reduction reproduces the DP's
    smallest-apex tie-break exactly, which it has to, because the tie decides the triangles (see
    ``kernels/holes.py::fill_dp_span_tiled``).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    metric
        Which fill metric to minimize:

        - ``"plane_normalized"`` (default) — circumcircle-diameter times aspect ratio, penalizing
          triangles flipped or tilted more than 60 degrees off the hole plane; falls back to
          ``"min_area"`` when the best triangulation is still bad (non-planar/degenerate).
        - ``"min_area"`` — summed triangle area; never rejects a triangulation as bad, which is
          what makes it the fallback the rejecting metrics fall back *to*. That is a statement
          about the metric only: see ``resolve_multiple_edges`` for the one thing that can still
          leave an interval unfilled under it.
        - ``"circumscribed"`` — summed circumcircle diameter.
        - ``"plane"`` — circumcircle diameter with a flipped-normal penalty; falls back to
          ``"min_area"`` when every triangulation needs a flipped triangle.
        - ``"min_tri_angle"`` — maximizes the minimal triangle angle. Never falls back: a hole whose
          every triangulation has slivers keeps its best one under this metric.
        - ``"edge_length"`` — summed new-edge length.
        - ``"universal"`` — circumcircle diameter plus a dihedral-smoothing edge term; the smooth,
          general-purpose choice.
        - ``"max_dihedral"`` — minimizes the maximal dihedral angle.
        - ``"complex_fill"`` — area/aspect triangle term plus a strong dihedral edge term; falls
          back to ``"min_area"`` like ``"plane_normalized"``.

        Only the three metrics that can reject a triangle fall back; the others always return
        their own optimum.

        The dihedral (edge-based) metrics — ``universal``, ``max_dihedral``, ``complex_fill``,
        ``edge_length`` — blend into the surrounding surface via ``smooth_boundary``.
    resolve_multiple_edges
        When ``True`` (default), forbid the triangulation from creating a chord that duplicates an
        existing mesh edge, avoiding non-manifold results on pinched holes. Such a chord is
        forbidden outright rather than re-routed, and the constraint binds under **every** metric
        including the ``min_area`` fallback. An interval with no admissible apex left contributes
        no triangles and is skipped silently, so a hole whose every triangulation is blocked comes
        back still open rather than raising — pass ``False`` to trade that for a possibly
        non-manifold fill.
    preserve_largest_hole
        When ``True``, leave the single largest boundary loop (greatest perimeter) open and fill
        only the rest — the single-boundary disk a robust UV parametrization expects.
    smooth_boundary
        When ``True`` (default), the dihedral edge metrics also score the hole
        rim edges against the existing adjacent faces, so the patch blends smoothly into the surface
        instead of turning sharply at the boundary. No effect on the triangle-only metrics.
    n_vertices
        Optional exclusive bound on the vertex indices, ``vertices.size`` when ``None``. The
        passes that read ``faces`` check every index against it as they go, with no pass or
        readback of their own.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the boundary walk reads rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat face buffer of the original faces followed by the fill
        triangles, on ``faces.device``. A watertight or empty mesh — or, with
        ``preserve_largest_hole``, a mesh whose only hole is the largest — is returned unchanged (a
        copy).
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the fill triangles have none (``-1``).

    Raises
    ------
    ValueError
        If ``metric`` is not one of the supported metric names, or if a loop is filled and
        ``faces`` holds an index outside ``[0, n_vertices)``.
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    See Also
    --------
    [`fill_fan`][ordito.holes.fill_fan]
    [`fill_cone`][ordito.holes.fill_cone]
    [`boundary_loops`][ordito.boundary.boundary_loops]
    [`make_winding_consistent`][ordito.repair.make_winding_consistent]

    Notes
    -----
    Fill winding is consistent with the adjacent faces only when the input mesh is consistently
    wound (see [`make_winding_consistent`][ordito.repair.make_winding_consistent]).

    Examples
    --------
    Deleting the five faces around one vertex of an icosphere opens a hole with a five-vertex rim:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    keep = wp.array((faces.numpy().reshape(-1, 3) != 0).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    print(len(od.boundary.boundary_loops(vertices, faces)))  # 1
    filled = od.holes.fill_min_weight(vertices, faces)
    print(filled.shape[0] // 3, len(od.boundary.boundary_loops(vertices, filled)))  # 318 0
    print(od.validation.is_watertight(vertices, filled))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    _check_fill_metric(metric)
    n_faces = faces.size // 3
    loops = (
        _hole_loops(vertices, faces, preserve_largest_hole, mates=mates) if n_faces > 0 else None
    )
    if loops is None:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)
    filled = _fill_packed_loops(
        vertices,
        faces,
        loops,
        metric,
        resolve_multiple_edges,
        smooth_boundary,
        n_vertices=n_vertices,
    ).faces
    return _faces_and_provenance(vertices, faces, filled, return_provenance)


@overload
def fill_loops_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: list[wp.array[wp.int32]],
    metric: str,
    resolve_multiple_edges: bool,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def fill_loops_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: list[wp.array[wp.int32]],
    metric: str,
    resolve_multiple_edges: bool,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def fill_loops_min_weight(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: list[wp.array[wp.int32]],
    metric: str,
    resolve_multiple_edges: bool,
    smooth_boundary: bool = True,
    *,
    n_vertices: int | None = None,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Min-weight-triangulate the given boundary ``loops`` and append the fill faces.

    The loop-selecting form of [`fill_min_weight`][ordito.holes.fill_min_weight]: same engine, but
    the caller names which boundary loops to close rather than getting every one of them. Both
    wrappers hand the packed loops to one shared private engine, so the triangulation is identical
    where the loop sets are. Every loop is sealed **together** by the interval DP under ``metric``
    (with a ``min_area`` fallback where the primary metric yields a bad triangulation), reusing
    only existing vertices. Cost is set by the longest loop, not by the loop count; see
    [`fill_min_weight`][ordito.holes.fill_min_weight].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    loops
        Boundary loops to fill, as ordered vertex-index arrays (``>= 3`` vertices each), e.g. from
        [`boundary_loops`][ordito.boundary.boundary_loops].
    metric
        Fill metric name; see [`fill_min_weight`][ordito.holes.fill_min_weight].
    resolve_multiple_edges
        When ``True``, forbid chords that duplicate an existing mesh edge.
    smooth_boundary
        See [`fill_min_weight`][ordito.holes.fill_min_weight].
    n_vertices
        Optional exclusive bound on the vertex indices, ``vertices.size`` when ``None``. The
        passes that read ``faces`` check every index against it as they go, with no pass or
        readback of their own.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat face buffer of ``faces`` followed by the fill triangles for
        ``loops``, on ``faces.device``. Unchanged (a copy) when ``loops`` is empty.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the fill triangles have none (``-1``).

    Raises
    ------
    ValueError
        If ``metric`` is not one of the names
        [`fill_min_weight`][ordito.holes.fill_min_weight] lists, or if a loop is filled and
        ``faces`` holds an index outside ``[0, n_vertices)``.
    RuntimeError
        If ``vertices``, ``faces`` and ``loops`` are not all on one device.

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]

    Examples
    --------
    An icosphere with its top cut off (a 16-vertex rim) and the six faces around one vertex
    deleted (a 6-vertex rim): only the loop passed in is filled:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    rows = faces.numpy().reshape(-1, 3)
    centroid_z = vertices.numpy()[rows].mean(axis=1)[:, 2]
    keep = wp.array((centroid_z <= 0.7) & (rows != 100).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    loops = od.boundary.boundary_loops(vertices, faces)
    print([loop.size for loop in loops])  # [16, 6]
    small = [loop for loop in loops if loop.size < 10]
    filled = od.holes.fill_loops_min_weight(vertices, faces, small, "plane_normalized", True)
    print(len(od.boundary.boundary_loops(vertices, filled)))  # 1
    ```
    """
    require_same_device(vertices=vertices, faces=faces, loops=loops)
    _check_fill_metric(metric)
    if len(loops) == 0:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)
    filled = _fill_packed_loops(
        vertices,
        faces,
        _pack_loops(loops),
        metric,
        resolve_multiple_edges,
        smooth_boundary,
        n_vertices=n_vertices,
    ).faces
    return _faces_and_provenance(vertices, faces, filled, return_provenance)


def _fill_packed_loops(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: _PackedLoops,
    metric: str,
    resolve_multiple_edges: bool,
    smooth_boundary: bool,
    *,
    n_vertices: int | None = None,
    measure_perimeters: bool = False,
    all_or_nothing: bool = False,
) -> _FilledLoops:
    """
    Min-weight-triangulate every packed loop **together** and append the fill faces.

    The engine behind [`fill_loops_min_weight`][ordito.holes.fill_loops_min_weight]. Everything
    before the traceback is batched across loops — one Newell-normal and longest-edge pass, one
    chord pass over the mesh, one ragged ``dp`` / ``prev`` pair, one launch per span rather than
    per (loop, span), a device-side min-area retry mask instead of a host branch per loop, and a
    one-thread-per-loop traceback that keeps the predecessor table on the device. What is left on
    the host is two scalar reads of one small state buffer: whether any loop needs the fallback
    metric, and whether the traceback fell short of a full triangulation anywhere. ``n_vertices``
    is [`_EdgeTable`][ordito.holes._EdgeTable]'s. ``measure_perimeters`` has the rim pass also
    measure every loop's perimeter, returned as ``perimeters``, for a caller that derives a target
    from them. ``all_or_nothing`` leaves a loop no triangulation covers without any fill triangles
    and returns it in ``blocked_np``, for a caller that closes it another way.
    """
    device = faces.device
    # The retry flag, the traceback's shortfall and the face range flag, read back at two different
    # points (see ``kernels/holes.py::FILL_STATE_SLOTS``), and behind them the ragged chord mask:
    # both arrive zeroed, so they share one allocation.
    n_slots = kernel_holes.FILL_STATE_SLOTS
    total = loops.total
    n_loops = loops.n_loops
    # Every zeroed table of the call in one allocation (the state and chord mask, the positions
    # below, the ``char_area`` scales), and every uninitialized one in another (the rim sort's
    # keys, the ``dp`` / ``prev`` pair and the traceback's interval stack): each lives until the
    # traceback has run.
    zeroed, positions, rim_floats = _launch.carve_typed(
        (
            (wp.int32, n_slots + loops.dp_total),
            (wp.vec3, 2 * total + n_loops),
            (wp.float32, 2 * n_loops if measure_perimeters else n_loops),
        ),
        device,
        zeroed=True,
    )
    rim_keys, dp, prev_and_counts, stack = _launch.carve_typed(
        (
            (wp.uint64, 2 * total),
            (wp.float32, loops.dp_total),
            (wp.int32, loops.dp_total + 2 * n_loops),
            (wp.vec2i, total),
        ),
        device,
    )
    state = _launch.view(zeroed, 0, n_slots)
    forbidden = _table_view(zeroed, n_slots, n_slots + loops.dp_total)
    bad_index = kernel_holes.FILL_STATE_BAD_INDEX
    edge_table = _edge_table(
        vertices, faces, n_vertices, _launch.view(state, bad_index, bad_index + 1)
    )
    primary_id = _METRIC_IDS[metric]
    combine_id = _METRIC_COMBINE.get(metric, 0)
    min_area_id = _METRIC_IDS["min_area"]

    # The rim positions, their opposite vertices' positions and the per-loop plane normals: one
    # table, zeroed for the normals' accumulation (the rest is overwritten).
    loop_pos = _launch.view(positions, 0, total)
    # The rim sort's slots and the rim-opposite table, then the chord test's vertex-to-slot
    # scratch, which the same rim pass fills: all arrive ``-1`` (``RIM_NO_FACE``, and "no slot"),
    # so one fill covers them. Behind them the DP's per-loop active mask, which the sweeps read
    # as "not zero", so ``-1`` marks every loop active as well.
    n_slot_scratch = edge_table.n_vertices if resolve_multiple_edges else 0
    n_ints = 4 * total + n_slot_scratch
    rim_ints = _launch.full(
        n_ints + n_loops, kernel_holes.RIM_NO_FACE, dtype=wp.int32, device=device
    )
    rim_sort = _rim_sort(total, rim_keys, _table_view(rim_ints, 0, 4 * total))
    # Accumulated into, then finished in place: the finalize pass reads each loop's sum and writes
    # that loop's slot, so the plane normals overwrite the Newell sums and the ``char_area`` scales
    # overwrite the longest edges rather than taking two buffers of their own.
    # Under the deterministic setting the finalize pass re-forms the Newell sum in a fixed order
    # (``finalize_rim_metrics_ordered``) and overwrites the rim pass's: its atomics commit in
    # arrival order, and on a rim with exact metric ties the last bits of the plane pick the
    # triangulation.
    plane_normals = _launch.view(positions, 2 * total, 2 * total + n_loops)
    # The perimeters, when measured, are the zeroed tail of the ``char_area`` scales' table.
    char_areas = _launch.view(rim_floats, 0, n_loops) if measure_perimeters else rim_floats
    perimeters = _launch.view(rim_floats, n_loops, 2 * n_loops) if measure_perimeters else None
    flat_slot = _table_view(rim_ints, 4 * total, 4 * total + n_slot_scratch)
    loop_tables = _loop_tables(loops)
    _launch.launch(
        kernel_holes.loop_rim_metrics,
        dim=loops.total,
        inputs=[
            loops.flat_loops,
            loop_tables.loop_id,
            loops.offsets,
            vertices,
            edge_table.base,
            char_areas,
            plane_normals,
            loop_pos,
            rim_sort.keys,
            rim_sort.slots,
            flat_slot,
            perimeters,
        ],
        device=device,
    )
    if is_deterministic():
        _launch.launch_tiled(
            kernel_holes.finalize_rim_metrics_ordered,
            dim=loops.n_loops,
            inputs=[
                loops.flat_loops,
                loop_tables.loop_id,
                loops.offsets,
                vertices,
                char_areas,
                plane_normals,
                char_areas,
                perimeters,
            ],
            device=device,
            block_dim=kernel_boundary.LOOP_SUM_BLOCK,
        )
    else:
        _launch.launch(
            kernel_holes.finalize_rim_metrics,
            dim=loops.n_loops,
            inputs=[char_areas, plane_normals, plane_normals, char_areas],
            device=device,
        )

    if resolve_multiple_edges:
        _mark_forbidden_chords(edge_table, loops, loop_tables, flat_slot, forbidden)
    rim_opp_pos, rim_opp_valid = _rim_opposite(
        edge_table, total, rim_sort, _launch.view(positions, total, 2 * total)
    )

    # The predecessor table, then the traceback's per-loop counts and their scan: one table.
    prev = _launch.view(prev_and_counts, 0, loops.dp_total)
    active = _table_view(rim_ints, n_ints, n_ints + n_loops)
    _run_hole_dp(
        loops,
        loop_tables,
        loop_pos,
        plane_normals,
        forbidden,
        rim_opp_pos,
        rim_opp_valid,
        char_areas,
        active,
        primary_id,
        combine_id,
        smooth_boundary,
        dp,
        prev,
        _launch.view(
            state, kernel_holes.FILL_STATE_SPAN_BASE, kernel_holes.FILL_STATE_SPAN_BASE + 1
        ),
    )

    if metric in _METRICS_WITH_BAD_TERMS:
        # *Which* loops the primary metric failed on is decided on device and fed straight back in
        # as the re-run's active mask, so the fallback is one more batched pass rather than a branch
        # per loop. Loops the primary metric handled keep their ``prev`` rows. The mask overwrites
        # the all-loops one in place: the first sweep has read it by the time the flag pass runs,
        # and every slot is rewritten.
        _launch.launch(
            kernel_holes.flag_bad_triangulations,
            dim=loops.n_loops,
            inputs=[loops.offsets, loop_tables.dp_offsets, dp, active, state],
            device=device,
        )
        # ...but *whether* any loop failed is worth one host read, because a pass with an all-zero
        # mask is still a full ``max(B) - 1`` launch sweep in which every thread returns
        # immediately -- that is pure marshalling and buys nothing on its own. The flag kernel
        # raises the test itself as it writes the mask, so it is one 4-byte read rather than a
        # readback of the ``n_loops`` buffer or a reduction over it.
        #
        # Declined (2026-11-09): issuing a short retry sweep (up to 8 spans) unread, its inactive
        # loops' blocks returning at once, on CUDA. The read is short by then and the launch is
        # not: ``holes_many`` / ``holes_dense`` fill_min_weight and fill_small 1.03-1.05x, the
        # refill rows flat.
        if read_scalar(state, kernel_holes.FILL_STATE_RETRY) > 0:
            _run_hole_dp(
                loops,
                loop_tables,
                loop_pos,
                plane_normals,
                forbidden,
                rim_opp_pos,
                rim_opp_valid,
                char_areas,
                active,
                min_area_id,
                0,
                smooth_boundary,
                dp,
                prev,
                _launch.view(
                    state,
                    kernel_holes.FILL_STATE_RETRY_SPAN_BASE,
                    kernel_holes.FILL_STATE_RETRY_SPAN_BASE + 1,
                ),
                seeded=True,
            )

    counts = _launch.view(prev_and_counts, loops.dp_total, loops.dp_total + 2 * n_loops)
    filled, blocked_np = _traceback_fill_faces(
        faces, loops, loop_tables, prev, state, edge_table.n_vertices, counts, stack, all_or_nothing
    )
    return _FilledLoops(filled, perimeters, blocked_np)


def _mark_forbidden_chords(
    table: _EdgeTable,
    loops: _PackedLoops,
    loop_tables: _LoopTables,
    flat_slot: wp.array[wp.int32],
    mask: wp.array[wp.int32],
) -> None:
    """
    Mark the chords that already exist as mesh edges in ``mask``, for every loop at once.

    ``mask`` is the zeroed ``(dp_total,)`` ragged chord mask.

    ``flat_slot`` is the ``(n_vertices,)`` scratch the rim pass filled with each vertex's *flat*
    slot (``kernels/holes.record_loop_position``) rather than its position within one loop, which
    is what lets every loop's mask be marked by a single pass over the mesh edges -- the per-loop
    version ran one full ``dim = 3 * n_faces`` pass per hole, and cleared the scratch between them.
    """
    faces = table.faces
    _launch.launch(
        kernel_holes.mark_forbidden_chords,
        dim=faces.size // 3 * 3,
        inputs=[
            faces,
            flat_slot,
            loop_tables.loop_id,
            loops.offsets,
            loop_tables.dp_offsets,
            mask,
            table.flag,
        ],
        device=faces.device,
    )


def _loop_tables(loops: _PackedLoops) -> _LoopTables:
    """Return the fill's tables of ``loops``: those packed with its offsets, or uploaded now."""
    if loops.tables is not None:
        return loops.tables
    return _upload_loop_tables(loops.flat_loops.device, loops.sizes_np, loops.total, loops.offsets)[
        1
    ]


def _traceback_fill_faces(
    faces: wp.array[wp.int32],
    loops: _PackedLoops,
    loop_tables: _LoopTables,
    prev: wp.array[wp.int32],
    state: wp.array[wp.int32],
    n_vertices: int,
    counts_scratch: wp.array[wp.int32],
    stack: wp.array[wp.vec2i],
    all_or_nothing: bool,
) -> tuple[wp.array[wp.int32], np.ndarray]:
    """
    Walk every loop's DP predecessor table into fill faces, returned appended to ``faces``.

    One thread per loop, so the ``O(B)`` walk each rim needs runs where its table already is
    instead of crossing the bus: the host form read the whole ``sum(B^2)`` predecessor table back
    to reach ``sum(B)`` of its entries, then built the triangles a Python tuple at a time.

    Each loop writes into its own ``B - 2`` slots of a padded block and reports how many it
    actually used, which is fewer exactly where an interval had no legal apex. The padded block is
    the tail of the returned buffer itself, with ``faces`` copied in front of it, so when no loop
    falls short -- the usual case -- the walk has written the answer in place. The single readback
    is the total shortfall the walk accumulated into ``state``; only where it is non-zero does a
    scan place the compacted blocks and a second buffer receive them. The same read carries the
    rim-edge passes' face range flag, which raises for ``faces`` indexing outside
    ``[0, n_vertices)``. ``counts_scratch`` is ``(2 * n_loops,)``: the counts, then their scan.
    ``stack`` is the walk's ``(loops.total,)`` pending intervals: one slot per packed rim vertex,
    which is exactly enough (see ``traceback_fill_triangles``), caller-allocated because a kernel
    local cannot be sized by a runtime rim length. ``all_or_nothing`` is
    [`_fill_packed_loops`][ordito.holes._fill_packed_loops]'s; the loops it leaves whole are
    returned beside the faces (empty unless it is set).
    """
    device = loops.flat_loops.device
    blocked_np = np.empty(0, dtype=np.int64)
    triangle_sizes_np = np.maximum(loops.sizes_np - 2, 0)
    n_padded = int(triangle_sizes_np.sum())
    if n_padded == 0:
        return _launch.clone(faces), blocked_np
    n_face_indices = faces.size
    filled = _launch.empty(n_face_indices + 3 * n_padded, dtype=wp.int32, device=device)
    _launch.copy(filled, faces, count=n_face_indices)
    padded = odt.as_dense(filled[n_face_indices:]).reshape((n_padded, 3))
    triangle_offsets = loop_tables.triangle_offsets
    counts = _launch.view(counts_scratch, 0, loops.n_loops)
    # Declined (2026-11-08): a warp a loop (``_launch.walk_lanes``): the traceback is 0.18 ms of a
    # 4.8 ms call on ``rim_short``, one loop that has a warp to itself already, and 5 us on
    # ``holes_many``'s many short rims.
    _launch.launch(
        kernel_holes.traceback_fill_triangles,
        dim=loops.n_loops,
        inputs=[
            loops.flat_loops,
            loops.offsets,
            loop_tables.dp_offsets,
            triangle_offsets,
            prev,
            int(all_or_nothing),
            stack,
            counts,
            padded,
            state,
        ],
        device=device,
    )
    # The shortfall sizes the output; the face range flag beside it decides whether to raise.
    shortfall, bad_index = read_values(state, kernel_holes.FILL_STATE_SHORTFALL, 2)
    if bad_index != 0:
        _raise_face_range(faces, n_vertices, "faces")
    if shortfall == 0:
        return filled, blocked_np
    if all_or_nothing:
        # Readback: which loops the walk left whole decides the loops the caller cones, on the host.
        counts_np = read_array(counts)
        blocked_np = np.flatnonzero((counts_np == 0) & (triangle_sizes_np > 0))
    n_triangles = n_padded - shortfall
    if n_triangles == 0:
        return _launch.clone(faces), blocked_np
    packed_ends = _launch.view(counts_scratch, loops.n_loops, 2 * loops.n_loops)
    _launch.array_scan(counts, packed_ends, inclusive=True)
    compacted = _launch.empty(n_face_indices + 3 * n_triangles, dtype=wp.int32, device=device)
    _launch.copy(compacted, faces, count=n_face_indices)
    _launch.launch(
        kernel_holes.compact_fill_triangles,
        dim=(loops.n_loops, int(triangle_sizes_np.max())),
        inputs=[
            counts,
            triangle_offsets,
            packed_ends,
            padded,
            odt.as_dense(compacted[n_face_indices:]).reshape((n_triangles, 3)),
        ],
        device=device,
    )
    return compacted, blocked_np


# The grid (loops times the longest loop's slots) from which the DP's span launches cover the loops
# longest first, each only those longer than its span (``kernels/holes.ordered_loop``).
_HOLE_DP_ORDER_FROM = 1 << 15


def _run_hole_dp(
    loops: _PackedLoops,
    loop_tables: _LoopTables,
    loop_pos: wp.array[wp.vec3],
    plane_normals: wp.array[wp.vec3],
    forbidden: wp.array[wp.int32],
    rim_opp_pos: wp.array[wp.vec3],
    rim_opp_valid: wp.array[wp.int32],
    char_areas: wp.array[wp.float32],
    active: wp.array[wp.int32],
    metric_id: int,
    combine_id: int,
    smooth_boundary: bool,
    dp: wp.array[wp.float32],
    prev: wp.array[wp.int32],
    span_base: wp.array[wp.int32],
    tiled: bool | None = None,
    captured: bool | None = None,
    *,
    seeded: bool = False,
) -> None:
    """
    Fill the ragged ``dp`` / ``prev`` tables for every loop flagged in ``active``, in place.

    One launch per triangulation span **across all loops**, so the sequence is ``max(B) - 2``
    long for the whole mesh rather than ``B - 1`` per hole. That length is the floor: the spans are
    a dependency chain and each one's parallelism is its ``(n_loops, max_B - span)`` grid, which is
    what fills the device, so merging levels into one kernel trades exactly that away. Folding the
    spans into one persistent block per loop was tried and loses for that reason, and a *blocked*
    interval DP loses for it too -- tiles on one tile-diagonal are independent, but there are only
    ``B / tile`` of them, against the ``B - span`` blocks a plain span level already has. Beating
    either needs a grid-wide barrier, which Warp does not expose.

    **What the chain does not have to be is a chain of *issued* launches**, and that is what
    ``captured`` is. Every span launch differs from the next in one integer, so putting that
    integer on the device (``HoleFillTables.span_base``) makes them identical, and one group of
    ``HOLE_DP_GRAPH_SPANS`` is then recorded once and replayed to cover the sweep. Replaying costs
    a fraction of issuing, so the host stops being the critical path and the sweep falls back to
    the device time the kernels were already taking underneath it. The recorded group's grid is
    sized for the *first* group, which over-covers every later one -- correct, because a thread
    whose span has outrun its loop returns at the first guard, and nearly free, because the span
    kernel's cost is flat in the grid's unused width. The same guard absorbs the final group's
    overshoot past the last span, so no remainder group is needed.

    ``None`` asks [`hole_dp_captures`][ordito.kernels.holes.hole_dp_captures], which wants the
    sweep long enough that recording it is cheap beside it *and* light enough per span that the
    host was the critical path at all -- the second bound is why this is not simply a rim-length
    test. The CPU device has no graph to record and always takes the plain loop. ``captured``
    exists so a test can force either and compare them, and the two must agree byte for byte.

    ``seeded`` says an earlier sweep over the same tables already wrote the rim edges' base
    entries (``kernels/holes.init_dp_row``), which no sweep overwrites, so the base launch is
    skipped: the ``min_area`` retry's.

    ``dp`` / ``prev`` are filled in place. They are bound into ``HoleFillTables`` rather than
    passed per launch, because their pointers are invariant across the sweep -- see that struct's
    docstring. ``span_base`` is a zeroed one-entry view the sweep steps (a slot of the fill's state
    buffer, one per sweep), so the sweep allocates nothing of its own.

    ``tiled`` selects the per-span engine: a block per interval with its lanes striding the apex
    loop, or one thread per interval. Both produce byte-identical ``dp`` / ``prev`` on **both**
    devices, so this is a pure cost knob and ``None`` picks whichever is faster on the device at
    hand -- tiled on CUDA, where a block has lanes to spread the apex loop over; serial on CPU,
    where it has one and the two engines do the same work. ``tiled`` exists so a test can force
    either and compare them. The serial engine on the CPU device is not a launch per span but one
    launch for the base table and the whole sweep, a thread per loop
    (``kernels/holes.fill_dp_sweep``): the device runs a launch's threads in turn, so the span
    launches bought it nothing but their own cost.

    That portability rests on ``fill_dp_span_tiled`` striding by ``wp.block_dim()`` rather than by
    the ``HOLE_DP_BLOCK`` it is launched with: the two agree on CUDA, and on CPU the former reads 1,
    so the single lane covers every apex and the tile reductions after it degenerate to one-element
    tiles holding that lane's own answer. With the constant it would silently minimize over every
    32nd apex instead.
    """
    device = loops.flat_loops.device
    resolved = wp.get_device(device)
    if tiled is None:
        tiled = not resolved.is_cpu
    n_spans = loops.max_size - 2
    if captured is None:
        # Only CUDA has a graph to record; the rest of the decision is the kernel module's.
        captured = resolved.is_cuda and kernel_holes.hole_dp_captures(loops.max_size, loops.n_loops)
    # One of two lane counts, picked from the rim count *and* the longest rim -- see
    # ``kernels/holes.hole_dp_block``, whose table shows why both matter. The recorded sweep's
    # width; an issued one picks per span below.
    block = kernel_holes.hole_dp_block(loops.max_size, loops.n_loops)
    # The CPU device runs a launch's threads in turn, so one thread per loop writing its base table
    # and walking its spans does the per-span loop's work with one launch.
    swept = not tiled and resolved.is_cpu
    if not swept:
        if not seeded:
            _launch.launch(
                kernel_holes.init_dp_base,
                dim=(loops.n_loops, loops.max_size),
                inputs=[loops.offsets, loop_tables.dp_offsets, active, dp, prev],
                device=device,
            )
        if n_spans <= 0:
            # Every rim is a triangle or smaller, so the base table is already the whole answer.
            return
    # Built once, outside the loop: every field is invariant across spans, and a wp.launch argument
    # costs host time whatever it holds. Rebuilding it per span would give the saving straight back.
    tables = kernel_holes.HoleFillTables()
    tables.loop_pos = loop_pos
    tables.loop_offsets = loops.offsets
    # A wide grid's loops are ordered longest first, so that a span's launch covers only the loops
    # longer than it: a many-hole mesh is mostly short loops, whose blocks would otherwise fill
    # every launch. A narrow grid keeps its order: its launches are latency-bound, and the lookup
    # would be one more load in each block's chain.
    ordered = loops.n_loops * loops.max_size >= _HOLE_DP_ORDER_FROM
    tables.ordered = wp.int32(1 if ordered else 0)
    tables.loop_order = loops.offsets
    longer = [loops.n_loops] * (loops.max_size + 1)
    if ordered:
        by_length = np.argsort(-loops.sizes_np, kind="stable").astype(np.int32)
        tables.loop_order = _launch.array(by_length, dtype=wp.int32, device=device)
        # ``longer[span]``: the loops longer than ``span``, for every span the sweep names.
        longer = (
            loops.n_loops
            - np.searchsorted(np.sort(loops.sizes_np), np.arange(loops.max_size + 1), "right")
        ).tolist()
    tables.dp_offsets = loop_tables.dp_offsets
    tables.active = active
    tables.plane_normals = plane_normals
    tables.forbidden = forbidden
    tables.rim_opp_pos = rim_opp_pos
    tables.rim_opp_valid = rim_opp_valid
    tables.char_areas = char_areas
    # The two in-place DP tables live in the bundle too: their pointers are invariant across the
    # whole span sweep, and at about a microsecond per launch argument a long rim's hundreds of
    # launches pay milliseconds to keep them in the signature. See ``HoleFillTables``.
    tables.dp = dp
    tables.prev = prev
    # How far the replays have moved the recorded group on; the launch argument is the span the
    # first group gives it. The caller's zeroed slot, and the plain loop below is simply one group
    # covering every span at base 0, so both paths read the same convention.
    tables.span_base = span_base
    tables.metric_id = wp.int32(metric_id)
    tables.combine_id = wp.int32(combine_id)
    tables.smooth_bd = wp.int32(1 if smooth_boundary else 0)

    # An issued sweep picks each span's lanes from that span's own interval count
    # (``kernels/holes.hole_dp_span_block``), which only differs from ``block`` once some span has
    # more apexes than a narrow block has lanes. A recorded group is replayed at shifted spans, so
    # it keeps the one width.
    span_blocks = None
    if tiled and not captured and loops.max_size - 2 > kernel_holes.HOLE_DP_BLOCK:
        # Each span's intervals over all loops, ``sum(max(B - span, 0))``: how many blocks that
        # span's launch has work for. The loops longer than each span, and the sum of their lengths.
        spans = np.arange(loops.max_size + 1)
        sorted_np = np.sort(loops.sizes_np)
        first_longer = np.searchsorted(sorted_np, spans, "right")
        longer_sums = np.append(np.cumsum(sorted_np[::-1])[::-1], 0)[first_longer]
        span_intervals = longer_sums - spans * (sorted_np.size - first_longer)
        span_blocks = [kernel_holes.hole_dp_span_block(intervals) for intervals in span_intervals]

    def issue(offset: int, width: int) -> None:
        inputs = [tables, wp.int32(offset)]
        # The loops longer than the span ``offset`` names, which a later replay's spans only cut.
        dim = (max(longer[offset], 1), width)
        if tiled:
            _launch.launch_tiled(
                kernel_holes.fill_dp_span_tiled,
                dim=dim,
                inputs=inputs,
                block_dim=block if span_blocks is None else span_blocks[offset],
                device=device,
            )
        else:
            _launch.launch(kernel_holes.fill_dp_span, dim=dim, inputs=inputs, device=device)

    if swept:
        _launch.launch(
            kernel_holes.fill_dp_sweep, dim=loops.n_loops, inputs=[tables], device=device
        )
        return
    if not captured:
        for span in range(2, loops.max_size):
            issue(span, loops.max_size - span)
        return
    group = kernel_holes.HOLE_DP_GRAPH_SPANS
    with scoped_capture(resolved) as capture:
        for offset in range(group):
            # Sized for the first group, which is the widest any later one needs.
            issue(offset + 2, max(n_spans - offset, 1))
        _launch.launch(
            kernel_holes.advance_span_base,
            dim=1,
            inputs=[wp.int32(group), tables.span_base],
            device=device,
        )
    graph = capture.graph
    assert graph is not None
    for _ in range((n_spans + group - 1) // group):
        wp.capture_launch(graph)


def _pack_loops(loops: list[wp.array[wp.int32]]) -> _PackedLoops:
    """Concatenate a caller's per-loop arrays into the packed form the fill engine consumes."""
    # ``copy=False``: every kernel below takes ``flat_loops`` as an input and none writes it.
    flat_loops, offsets = od.array.pack_1d_arrays(loops, copy=False)
    sizes_np = np.asarray([loop.size for loop in loops], dtype=np.int64)
    return _packed_loops(flat_loops, sizes_np, offsets)


@overload
def fill_small(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_perimeter: float | None = None,
    *,
    max_edges: int | None = None,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def fill_small(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_perimeter: float | None = None,
    *,
    max_edges: int | None = None,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def fill_small(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_perimeter: float | None = None,
    *,
    max_edges: int | None = None,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Fill only the *small* boundary loops, sized either by perimeter or by boundary-edge count.

    Intended open boundaries (large loops) are left untouched; spurious small holes are sealed by
    the shared min-weight interval DP
    ([`fill_loops_min_weight`][ordito.holes.fill_loops_min_weight]). Used by
    [`ordito.reconstruction.triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud]
    to seal small gaps left by sparse or non-uniform point-cloud sampling.

    Exactly one of the two thresholds is given, and they are genuinely different questions rather
    than two spellings of one:

    - ``max_perimeter`` is a **length**, so it is scale-dependent and sampling-independent -- the
      right threshold when "small" means *small on the object*.
    - ``max_edges`` is a **count**, so it is scale-independent and sampling-dependent -- the right
      threshold when "small" means *few triangles to patch*, which is what bounds the ``O(B^3)``
      interval DP behind the fill.

    Neither converts into the other without knowing the rim's sampling, and the reference
    implementations split the same way: two of the three take a boundary-edge count and only one
    takes a length. On a mesh whose rims are sampled unevenly the two thresholds select **opposite**
    loops -- ``tests/test_holes.py`` builds exactly that case, a 16-vertex rim of perimeter 2.41
    beside a 5-vertex rim of perimeter 3.16.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    max_perimeter
        Only boundary loops with perimeter at most this value are filled. Positional for backward
        compatibility. Mutually exclusive with ``max_edges``.
    max_edges
        Only boundary loops with at most this many boundary edges are filled -- **inclusive**, so a
        24-edge rim is filled at ``max_edges=24`` and left open at 23. A closed loop has as many
        edges as vertices, so this is also its vertex count. Mutually exclusive with
        ``max_perimeter``.
    n_vertices
        Optional exclusive bound on the vertex indices, ``vertices.size`` when ``None``. The
        passes that read ``faces`` check every index against it as they go, with no pass or
        readback of their own.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the boundary walk reads rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` flat face buffer of ``faces`` followed by the fill triangles for the
        small loops, on ``faces.device``. A copy of ``faces`` when no boundary loop meets the
        threshold.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the fill triangles have none (``-1``).

    Raises
    ------
    ValueError
        If neither ``max_perimeter`` nor ``max_edges`` is given, or if both are; or if a loop is
        filled and ``faces`` holds an index outside ``[0, n_vertices)``.
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    Notes
    -----
    ``max_edges`` costs nothing to evaluate: the loop sizes are already host-side metadata of the
    packed loops, so that branch skips the segmented perimeter launch and its readback entirely.

    The inclusive bound is stated because it is easy to get wrong from the outside -- one reference
    whose parameter this matches documents itself as "less than" and is measurably "at most".

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]
    [`fill_loops_min_weight`][ordito.holes.fill_loops_min_weight]
    [`fillable_loop_mask`][ordito.holes.fillable_loop_mask]
        Which loops the DP can fill at all, a separate question from which are small.

    Examples
    --------
    An icosphere with its top cut off (a 16-vertex rim) and the six faces around one vertex
    deleted (a 6-vertex rim): either bound fills the small hole and leaves the large one open:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    rows = faces.numpy().reshape(-1, 3)
    centroid_z = vertices.numpy()[rows].mean(axis=1)[:, 2]
    keep = wp.array((centroid_z <= 0.7) & (rows != 100).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    loops = od.boundary.boundary_loops(vertices, faces)
    print([loop.size for loop in loops])  # [16, 6]
    print(od.boundary.loop_perimeters(vertices, loops).numpy().round(2))  # [4.78 1.79]
    filled = od.holes.fill_small(vertices, faces, max_perimeter=2.0)
    print(len(od.boundary.boundary_loops(vertices, filled)))  # 1
    filled = od.holes.fill_small(vertices, faces, max_edges=6)
    print(len(od.boundary.boundary_loops(vertices, filled)))  # 1
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    if (max_perimeter is None) == (max_edges is None):
        raise ValueError("pass exactly one of max_perimeter or max_edges")

    filled = _fill_small(
        vertices, faces, max_perimeter, max_edges, mates=mates, n_vertices=n_vertices
    )
    filled = _launch.clone(faces) if filled is faces else filled
    return _faces_and_provenance(vertices, faces, filled, return_provenance)


def _fill_small(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    max_perimeter: float | None,
    max_edges: int | None = None,
    *,
    mates: wp.array[wp.int32] | None = None,
    n_vertices: int | None = None,
    metric: str = "plane_normalized",
    pinches: Literal["split", "gap"] = "split",
    all_or_nothing: bool = False,
) -> wp.array[wp.int32]:
    """
    [`fill_small`][ordito.holes.fill_small]'s answer, ``faces`` itself where nothing is filled.

    For a caller that owns ``faces`` and so needs no copy of them. ``mates`` are ``faces``'
    halfedge mates when the caller holds them (a ``-2`` code need not name the lowest halfedge),
    which the boundary walk then reads rather than pairing the halfedges again. ``n_vertices`` is
    as in [`fill_small`][ordito.holes.fill_small]. Exactly one threshold, unchecked.
    ``pinches`` is [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]';
    ``all_or_nothing`` leaves a hole no triangulation closes whole rather than part-filled.
    """
    packed = _hole_loops(vertices, faces, pinches=pinches, mates=mates)
    if packed is None:
        return faces

    if max_edges is not None:
        small_np = packed.sizes_np <= max_edges
    else:
        # One segmented-sum launch measures every rim, so the selection costs a single readback
        # rather than a copy of the whole vertex buffer plus one of each loop.
        small_np = _packed_perimeters(packed, vertices) <= max_perimeter
    if not small_np.any():
        return faces
    if not small_np.all():
        packed = _compact_packed_loops(packed.flat_loops, packed.sizes_np, small_np)
    return _fill_packed_loops(
        vertices,
        faces,
        packed,
        metric,
        True,
        True,
        n_vertices=n_vertices,
        all_or_nothing=all_or_nothing,
    ).faces


@overload
def fill_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    preserve_largest_hole: bool = False,
    resolve_multiple_edges: bool = True,
    smooth_boundary: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def fill_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    preserve_largest_hole: bool = False,
    resolve_multiple_edges: bool = True,
    smooth_boundary: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def fill_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    preserve_largest_hole: bool = False,
    resolve_multiple_edges: bool = True,
    smooth_boundary: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
@overload
def fill_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    preserve_largest_hole: bool = False,
    resolve_multiple_edges: bool = True,
    smooth_boundary: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
def fill_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    preserve_largest_hole: bool = False,
    resolve_multiple_edges: bool = True,
    smooth_boundary: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: bool = False,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Fill every boundary hole with a smooth, refined patch.

    Runs the full three-stage pipeline: a minimum-weight triangulation seals each hole over its
    existing rim vertices ([`fill_min_weight`][ordito.holes.fill_min_weight]),
    the patch is then subdivided to ``max_edge`` with Delaunay edge flips
    ([`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]), and finally the new
    interior patch vertices are smoothed into the surrounding surface
    ([`smooth_region_fixed_rim`][ordito.smoothing.smooth_region_fixed_rim]
    then [`smooth_region`][ordito.smoothing.smooth_region]). Unlike the purely
    topological fillers, this produces a well-graded, curvature-continuous patch.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    metric
        Minimum-weight fill metric; see
        [`fill_min_weight`][ordito.holes.fill_min_weight].
    triangulate_only
        When ``True``, only fill (no subdivision or smoothing) — equivalent to
        [`fill_min_weight`][ordito.holes.fill_min_weight], except for the cone a blocked hole
        receives (see ``Notes``).
    max_edge
        Target maximum patch edge length. ``None`` (default) derives it from the mean rim edge
        length of the holes being filled; a sequential budget target has no parallel analogue.
    max_edge_splits
        Soft cap on the number of edge splits during subdivision.
    max_angle_change_after_flip
        Dihedral-angle-change gate for the Delaunay flip pass (default 30°).
    smooth_curvature
        When ``True`` (default), smooth the new patch vertices after subdivision.
    natural_smooth
        When ``True``, additionally grow a collar around the patch and smooth it so the patch
        blends into the surrounding surface.
    edge_weights
        Laplacian edge weights for the cross-boundary smooth solve: ``"cotan"`` (default) or
        ``"unit"``.
    preserve_largest_hole
        When ``True``, leave the single largest boundary loop open.
    resolve_multiple_edges
        When ``True`` (default), forbid fill chords that duplicate existing mesh edges.
    smooth_boundary
        When ``True`` (default), also run the cross-boundary smooth solve so the patch is C¹ across
        its rim. Also tunes the fill metric's rim edge terms.
    refine
        Which subdivision criterion the refinement stage uses. ``"max_edge"`` (default) bisects
        patch edges longer than ``max_edge``; ``"density"`` splits patch triangles at their centroid
        while their sampling is coarser than the surrounding mesh's, which is Liepa's criterion and
        what the reference hole fillers do. The two differ only on a **graded** neighbourhood, where
        a single target length cannot be right at both ends of the grading: ``"density"`` keeps the
        patch triangle size closer to the local surrounding scale there than a single ``max_edge``
        target can. ``max_edge`` and ``max_edge_splits`` are ignored under ``"density"``.
    method
        ``"parallel"`` (default) fills, refines and smooths every hole together, in batches of
        conflict-free splits on the device; it is the default because it returns in a small
        fraction of the serial path's time. ``"meshlib"`` reproduces that library's hole patching
        exactly, for a caller whose answer must equal it: one hole at a time in the order of their
        lowest rim edge, each triangulated by its sub-sampled interval DP, then split longest edge
        first from one priority queue (ties to the higher edge id in its numbering of the mesh),
        each split followed by Delaunay flips around the new vertex, then smoothed. It runs on the
        host, one split after another, so its cost grows with the splits; ``max_edge_splits`` is a
        budget per hole, and it takes only ``refine="max_edge"``.
    return_patch
        When ``True``, also return a length-``n_out_faces`` ``wp.bool`` mask of the patch faces.
    n_vertices
        Optional exclusive bound on the vertex indices, ``vertices.size`` when ``None``. The
        passes that read ``faces`` check every index against it as they go, with no pass or
        readback of their own.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), which
        the boundary walk reads rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` original vertices followed by the inserted patch vertices, on
        ``vertices.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` original faces followed by the patch faces. Under
        ``method="meshlib"`` a split of a rim edge also cuts the face outside it: that face keeps
        its place as one half and the other half is appended.
    patch_mask : wp.array[wp.bool]
        ``(n_out_faces,)`` mask of the patch faces in ``new_faces``; only when ``return_patch`` is
        ``True``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every input vertex and face is its own
        source and a coned hole's centroid averages its rim. A patch vertex the refinement
        inserts interpolates the vertices of the edge or face it split, which the smoothing then
        moves without changing where it came from, so a carried float field is that
        interpolation rather than the smoothed position. The patch faces have no source
        (``-1``); a face cut from an input face has that face's.

    Raises
    ------
    ValueError
        If ``metric``, ``edge_weights``, ``refine`` or ``method`` is unknown, if ``method`` is
        ``"meshlib"`` with ``refine="density"``, or if ``faces`` holds an index outside
        ``[0, n_vertices)`` and a loop is filled (whatever is filled, under ``"meshlib"``).
        Under ``"meshlib"``, also if a face cannot be linked into an oriented manifold half-edge
        structure (an edge in three or more faces, or a vertex whose faces form separate fans).
    RuntimeError
        If ``vertices``, ``faces`` and ``mates`` are not all on one device.

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]
    [`stitch_smooth`][ordito.holes.stitch_smooth]
    [`subdivide_region_to_size`][ordito.remesh.subdivide_region_to_size]

    Notes
    -----
    The three stages are: minimum-weight fill, refine the patch to the target edge length, then
    smooth its new interior vertices into the surrounding surface.

    A hole that no triangulation over its rim can close -- under ``resolve_multiple_edges``, one
    whose every triangulation repeats an existing edge -- is coned onto a new vertex at its rim's
    centroid instead, as in [`fill_cone`][ordito.holes.fill_cone], so every hole is closed; the
    cone is then refined and smoothed like any other patch.

    Winding is consistent with the surrounding faces only for a consistently wound input.

    Examples
    --------
    An icosphere with its top cut off (a 16-vertex rim) and the six faces around one vertex
    deleted (a 6-vertex rim): both are patched, and the patches gain interior vertices:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    rows = faces.numpy().reshape(-1, 3)
    centroid_z = vertices.numpy()[rows].mean(axis=1)[:, 2]
    keep = wp.array((centroid_z <= 0.7) & (rows != 100).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    loops = od.boundary.boundary_loops(vertices, faces)
    print([loop.size for loop in loops])  # [16, 6]
    filled_vertices, filled_faces = od.holes.fill_smooth(vertices, faces)
    print(vertices.shape, filled_vertices.shape)  # (146,) (198,)
    print(od.validation.is_watertight(filled_vertices, filled_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mates=mates)
    _check_fill_metric(metric)
    if edge_weights not in ("cotan", "unit"):
        raise ValueError(f"edge_weights must be 'cotan' or 'unit', got {edge_weights!r}")
    _check_refine(refine)
    _check_method(method, "parallel", refine)
    if method == "meshlib":
        vertices_np, faces_np = _serial_inputs(vertices, faces, n_vertices)
        result = _serial_mesh.fill_holes(
            vertices_np,
            faces_np,
            metric=metric,
            triangulate_only=triangulate_only,
            max_edge=max_edge,
            max_splits=max_edge_splits,
            max_angle=max_angle_change_after_flip,
            smooth_curvature=smooth_curvature,
            natural=natural_smooth,
            cotan=edge_weights == "cotan",
            avoid_existing=resolve_multiple_edges,
            smooth_rim=smooth_boundary,
            preserve_largest=preserve_largest_hole,
            track=return_provenance,
            device=faces.device,
        )
        return _serial_result(
            result, faces.device, vertices.size, faces_np.shape[0], return_patch, return_provenance
        )

    device = faces.device
    n_faces = faces.size // 3
    packed = (
        _hole_loops(vertices, faces, preserve_largest_hole, mates=mates) if n_faces > 0 else None
    )
    if packed is None:
        empty = _patch_mask(faces.size // 3, faces.size // 3, device)
        unchanged = (
            od.interpolation.Provenance.identity(vertices.size, n_faces, device)
            if return_provenance
            else None
        )
        return _patched_result(
            _launch.clone(vertices), _launch.clone(faces), empty, return_patch, unchanged
        )

    n_faces_before = n_faces
    n_vertices_before = vertices.size
    filled_loops = _fill_packed_loops(
        vertices,
        faces,
        packed,
        metric,
        resolve_multiple_edges,
        smooth_boundary,
        n_vertices=n_vertices,
        measure_perimeters=max_edge is None and not triangulate_only,
        all_or_nothing=True,
    )
    faces_filled = filled_loops.faces
    vertices_filled = vertices
    blocked = None
    if filled_loops.blocked_np.size > 0:
        # The loops the fill left whole, in that order, packed into loops of their own.
        starts_np = np.concatenate([[0], np.cumsum(packed.sizes_np)[:-1]]).astype(np.int64)
        positions_np = np.concatenate(
            [
                np.arange(int(starts_np[ell]), int(starts_np[ell] + packed.sizes_np[ell]))
                for ell in filled_loops.blocked_np
            ]
        )
        positions = _launch.array(positions_np.astype(np.int32), dtype=wp.int32, device=device)
        blocked = _packed_loops(
            od.array.gather(packed.flat_loops, positions), packed.sizes_np[filled_loops.blocked_np]
        )
        vertices_filled, faces_filled = _cone_packed_loops(vertices, faces_filled, blocked)
    n_faces_after = faces_filled.size // 3
    patch_mask = _patch_mask(n_faces_before, n_faces_after, device)
    filled = None
    if return_provenance:
        filled = _appended_provenance(
            n_vertices_before,
            n_faces_before,
            faces_filled,
            vertices_filled.size,
            operator=None if blocked is None else _cone_operator(n_vertices_before, blocked),
        )

    if triangulate_only:
        return _patched_result(
            _launch.clone(vertices_filled), faces_filled, patch_mask, return_patch, filled
        )

    target_edge = max_edge
    if target_edge is None:
        target_edge = _mean_rim_edge_length(vertices, packed, filled_loops.perimeters)
    return _refined_result(
        vertices_filled,
        faces_filled,
        n_vertices_before,
        patch_mask,
        (
            target_edge,
            max_edge_splits,
            max_angle_change_after_flip,
            smooth_curvature,
            smooth_boundary,
            natural_smooth,
            edge_weights,
        ),
        refine,
        return_patch,
        filled,
    )


def _cone_packed_loops(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], packed: _PackedLoops
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """Cone every packed loop onto a new centroid vertex, appended behind ``vertices``."""
    device = faces.device
    n_vertices = vertices.size
    # The centroids and the cone triangles are written straight into the tails of the returned
    # buffers, behind copies of ``vertices`` and ``faces``.
    new_vertices = _launch.empty(n_vertices + packed.n_loops, dtype=wp.vec3, device=device)
    new_faces = _launch.empty(faces.size + 3 * packed.total, dtype=wp.int32, device=device)
    if n_vertices > 0:
        _launch.copy(new_vertices, vertices, count=n_vertices)
    _launch.copy(new_faces, faces, count=faces.size)
    centroids = odt.as_dense(new_vertices[n_vertices:])
    # A long loop's centroid is summed a block a loop on CUDA; the CPU runs the threads in turn.
    blocked = (
        wp.get_device(device).is_cuda and packed.max_size > kernel_holes.CONE_THREAD_CENTROID_MAX
    )
    if blocked:
        _launch.launch_tiled(
            kernel_holes.cone_centroids,
            dim=[packed.n_loops],
            inputs=[vertices, packed.flat_loops, packed.offsets, centroids],
            device=device,
        )
    _launch.launch(
        kernel_holes.cone_fill,
        dim=packed.total,
        inputs=[
            vertices,
            packed.flat_loops,
            packed.offsets,
            None,
            wp.int32(n_vertices),
            not blocked,
            centroids,
            odt.as_dense(new_faces[faces.size :]),
        ],
        device=device,
    )
    return new_vertices, new_faces


@overload
def refill_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    smooth_curvature: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def refill_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    smooth_curvature: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def refill_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    smooth_curvature: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
@overload
def refill_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    smooth_curvature: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
def refill_region(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    metric: str = "plane_normalized",
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    smooth_curvature: bool = True,
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: bool = False,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Replace a face region with a fresh patch: delete it, then fill the hole nicely.

    [`fill_smooth`][ordito.holes.fill_smooth] applied to a region rather than to the mesh's own
    holes -- the operation for *rebuilding* a piece of surface that is wrong rather than missing: a
    self-intersecting band, a noisy patch, a set of faces a user painted. The region is removed, the
    rims that opens are triangulated by the same minimum-weight DP, and the patch is refined and
    smoothed to match its surroundings.

    Only the rims the deletion **opened** are filled. An input that already had a boundary keeps it,
    which is what makes this usable on an open mesh at all --
    [`ordito.selection.delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]
    is where that distinction is drawn.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    face_mask
        ``(n_faces,)`` mask, ``True`` for each face to **replace**.
    metric
        Minimum-weight fill metric, as in [`fill_min_weight`][ordito.holes.fill_min_weight].
    triangulate_only
        Stop after the minimum-weight triangulation, skipping the refinement and smoothing. The
        patch is then ``n - 2`` triangles per rim of ``n`` vertices and adds no new vertices.
    max_edge
        Target edge length for the refinement. ``None`` uses the mean rim edge length, so the
        patch arrives at roughly the surrounding mesh's resolution; under ``method="meshlib"`` it
        is 1.5 times each rim's own mean edge length, as that library's patching takes it.
    smooth_curvature
        Minimize curvature rather than area when smoothing the patch, as in
        [`fill_smooth`][ordito.holes.fill_smooth].
    refine
        Subdivision criterion for the refinement stage; see
        [`fill_smooth`][ordito.holes.fill_smooth].
    method
        ``"parallel"`` (default) deletes the region and patches every rim it opened together on
        the device, as [`fill_smooth`][ordito.holes.fill_smooth] does, and is the default for the
        same reason: it is far faster. ``"meshlib"`` reproduces that library's region patching
        exactly: the region's boundary loops in its edge order, cut at repeated vertices, each
        filled from its first edge by that library's hole patching (see
        [`fill_smooth`][ordito.holes.fill_smooth]), with smoothing across the rim, on the host. It
        takes only ``refine="max_edge"``.
    return_patch
        Also return the per-face mask of the new patch, for a caller that wants to keep working on
        it.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` vertices of the rebuilt mesh.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` faces of the rebuilt mesh. When the mask selects nothing, or
        selects faces whose removal opens no new rim, the surviving mesh is returned with an
        all-``False`` patch.
    patch_mask : wp.array[wp.bool]
        ``(n_out_faces,)`` mask of the patch faces; only when ``return_patch`` is ``True``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each surviving vertex and face names the
        input one it is. A patch vertex the refinement inserts interpolates the vertices of the
        edge or face it split, which the smoothing then moves without changing where it came
        from, so a carried float field is that interpolation rather than the smoothed position.
        The patch faces have no source (``-1``).

    Raises
    ------
    ValueError
        If ``metric``, ``refine`` or ``method`` is not one of the supported names, if ``method``
        is ``"meshlib"`` with ``refine="density"``, or if ``face_mask`` does not have one entry per
        face; under ``"meshlib"``, also if ``faces`` holds an index outside
        ``[0, n_vertices)`` or a face cannot be linked into an oriented manifold half-edge
        structure.
    RuntimeError
        If ``vertices``, ``faces`` and ``face_mask`` are not all on one device.

    See Also
    --------
    [`fill_smooth`][ordito.holes.fill_smooth]
        The same pipeline over the mesh's existing holes, when nothing needs deleting first.
    [`ordito.selection.delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]
        The first half, when the rims are wanted rather than filled.
    [`ordito.repair.remove_folded_faces`][ordito.repair.remove_folded_faces]
        One of several ways to produce the mask this takes.

    Examples
    --------
    Rebuilding the top of an icosphere: the region is deleted and refilled with a patch at the
    surrounding resolution:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    centroid_z = vertices.numpy()[faces.numpy().reshape(-1, 3)].mean(axis=1)[:, 2]
    region = wp.array(centroid_z > 0.7, dtype=wp.bool)
    print(int(region.numpy().sum()))  # 44
    new_vertices, new_faces, patch = od.holes.refill_region(
        vertices, faces, region, return_patch=True
    )
    print(new_faces.shape[0] // 3, int(patch.numpy().sum()))  # 380 96
    print(od.validation.is_watertight(new_vertices, new_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, face_mask=face_mask)
    _check_fill_metric(metric)
    _check_refine(refine)
    _check_method(method, "parallel", refine)
    if method == "meshlib":
        n_faces = faces.size // 3
        if face_mask.size != n_faces:
            raise ValueError(
                f"face_mask must have one entry per face, got {face_mask.size} for {n_faces}"
            )
        vertices_np, faces_np = _serial_inputs(vertices, faces)
        # The region joins the faces on the host, where the serial pipeline runs.
        region_np = read_array(face_mask).astype(bool)
        result = _serial_mesh.refill(
            vertices_np,
            faces_np,
            region_np,
            metric=metric,
            triangulate_only=triangulate_only,
            max_edge=max_edge,
            smooth_curvature=smooth_curvature,
            track=return_provenance,
            device=faces.device,
        )
        return _serial_result(
            result, faces.device, vertices.size, n_faces, return_patch, return_provenance
        )

    deleted = None
    if return_provenance:
        kept_vertices, kept_faces, new_loops, deleted = od.selection.delete_region_keep_boundary(
            vertices, faces, face_mask, return_provenance=True
        )
    else:
        kept_vertices, kept_faces, new_loops = od.selection.delete_region_keep_boundary(
            vertices, faces, face_mask
        )
    device = faces.device
    n_kept_faces = kept_faces.size // 3
    if not new_loops:
        empty = _patch_mask(n_kept_faces, n_kept_faces, device)
        return _patched_result(kept_vertices, kept_faces, empty, return_patch, deleted)

    packed = _pack_loops(new_loops)
    # The kept faces come out of the deletion's compaction, so every index is below the kept
    # vertex count by construction and the fill needs no reduction to bound them.
    filled_loops = _fill_packed_loops(
        kept_vertices,
        kept_faces,
        packed,
        metric,
        True,
        True,
        n_vertices=kept_vertices.size,
        measure_perimeters=max_edge is None and not triangulate_only,
    )
    faces_filled = filled_loops.faces
    patch_mask = _patch_mask(n_kept_faces, faces_filled.size // 3, device)
    filled = None
    if deleted is not None:
        filled = deleted.then(
            _appended_provenance(kept_vertices.size, n_kept_faces, faces_filled, kept_vertices.size)
        )
    if triangulate_only:
        return _patched_result(kept_vertices, faces_filled, patch_mask, return_patch, filled)

    target_edge = max_edge
    if target_edge is None:
        target_edge = _mean_rim_edge_length(kept_vertices, packed, filled_loops.perimeters)
    return _refined_result(
        kept_vertices,
        faces_filled,
        kept_vertices.size,
        patch_mask,
        (target_edge, 1000, math.radians(30.0), smooth_curvature, True, False, "cotan"),
        refine,
        return_patch,
        filled,
    )


@overload
def extend_hole(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    plane_normal: wp.vec3,
    plane_origin: wp.vec3,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def extend_hole(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    plane_normal: wp.vec3,
    plane_origin: wp.vec3,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def extend_hole(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    plane_normal: wp.vec3,
    plane_origin: wp.vec3,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extend every boundary rim out to a plane, adding the ruled surface between them.

    Each rim vertex is projected orthogonally onto the plane, and the rim is bridged to that ring of
    projections with two triangles per rim edge. The result is open again -- the new rim lies
    *in* the plane -- which is what makes this the step before a flat cap rather than a cap itself:
    the extended rim is planar, so
    [`fill_min_weight`][ordito.holes.fill_min_weight] closes it with a triangulation that has no
    reason to fold.

    The typical use is turning a scanned shell into a solid: extend its rims to a base plane, then
    fill. Doing that in one step with a min-weight fill instead gives a curved cap over the original
    rim, which is a different shape and usually not the wanted one.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    plane_normal
        The plane's normal. Need not be unit length in principle, but **is assumed to be** -- the
        projection scales with it otherwise. Normalize it.
    plane_origin
        A point on the target plane.
    loops
        Rims to extend. ``None`` extends every one, via
        [`boundary_loops`][ordito.boundary.boundary_loops]; pass a subset to extend only those.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` input positions, unchanged and in order, with one projected vertex
        appended per rim vertex.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` input faces with the bridge triangles appended -- two per rim edge.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every input vertex and face is its own
        source, each projected vertex copies the rim vertex it was projected from (a field is
        copied, not interpolated, so carried positions stay on the rim), and the bridge triangles
        have no source (``-1``).

    Raises
    ------
    TypeError
        If any loop is not a rank-1 ``wp.int32`` array.
    RuntimeError
        If ``vertices``, ``faces`` and ``loops`` are not all on one device.

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        Closes the planar rim this leaves.
    [`build_bottom`][ordito.holes.build_bottom]
        The same extension with the plane fitted to each rim, instead of placed by the caller.
    [`stitch_loops`][ordito.holes.stitch_loops]
        Bridges two rims that both already exist, where this generates the second one.
    [`boundary_loops`][ordito.boundary.boundary_loops]

    Notes
    -----
    !!! note "The rim may cross the plane"
        Nothing here checks which side of the plane a rim vertex is on. A rim straddling it gets an
        extension that folds through the plane, which is geometrically what "project each vertex"
        means and is almost never wanted -- place the plane clear of the rim, and check with
        [`bounds.aabb`][ordito.bounds.aabb] if the input is not yours.

    Examples
    --------
    A spherical cap whose rim sits at ``z = 0.5``, extended down to the ``z = 0`` plane and then
    closed flat:

    ```python
    import math

    import warp as wp

    import ordito as od

    vertices, faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    extended_vertices, extended_faces = od.holes.extend_hole(
        vertices, faces, wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, 0.0)
    )
    print(vertices.shape, extended_vertices.shape)  # (61,) (85,)
    lower, upper = od.bounds.aabb(extended_vertices)
    print(f"{lower[2]:.3f}")  # 0.000
    closed = od.holes.fill_min_weight(extended_vertices, extended_faces)
    print(od.validation.is_watertight(extended_vertices, closed))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, loops=loops)
    packed = _packed_rims(vertices, faces, loops)
    if packed is None:
        return _mesh_and_provenance(
            vertices, faces, _launch.clone(vertices), _launch.clone(faces), return_provenance
        )
    new_vertices, new_faces = _extend_packed_rims(
        vertices, faces, packed, plane_normal, origin=plane_origin
    )
    return _mesh_and_provenance(
        vertices, faces, new_vertices, new_faces, return_provenance, packed.flat_loops
    )


@overload
def build_bottom(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    direction: wp.vec3,
    hole_extension: float = 0.0,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def build_bottom(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    direction: wp.vec3,
    hole_extension: float = 0.0,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def build_bottom(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    direction: wp.vec3,
    hole_extension: float = 0.0,
    loops: Sequence[wp.array[wp.int32]] | None = None,
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extend every boundary rim down to a flat base placed under its own lowest vertex.

    This is [`extend_hole`][ordito.holes.extend_hole] with the plane chosen for you: for each rim
    separately, the plane with normal ``direction`` through that rim's most extreme vertex in the
    ``-direction`` sense, pushed a further ``hole_extension`` past it. So the base sits flush with
    the lowest point of the rim and nothing folds -- which is what makes this the safe form when the
    rim is not level and a hand-placed plane would cut through it.

    Each rim gets its **own** plane. A mesh with two rims at different heights therefore gets two
    bases, not one shared one; pass a single-element ``loops`` to bottom just one of them.

    The result is still open -- the base is a rim in the plane, not a cap. Follow with
    [`fill_min_weight`][ordito.holes.fill_min_weight] to close it.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    direction
        The "up" direction the base is placed against: the plane's normal, and the rim is extended
        towards ``-direction``. Assumed unit length -- ``hole_extension`` is measured in its units
        and the projection scales with it otherwise.
    hole_extension
        Extra distance past the extreme vertex, along ``-direction``. ``0.0`` puts the base exactly
        through the lowest rim vertex, which leaves that vertex unmoved.
    loops
        Rims to extend. ``None`` extends every one, via
        [`boundary_loops`][ordito.boundary.boundary_loops].
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` input positions, unchanged and in order, with one projected vertex
        appended per rim vertex.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` input faces with the bridge triangles appended -- two per rim edge.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every input vertex and face is its own
        source, each projected vertex copies the rim vertex it was projected from (a field is
        copied, not interpolated, so carried positions stay on the rim), and the bridge triangles
        have no source (``-1``).

    Raises
    ------
    TypeError
        If any loop is not a rank-1 ``wp.int32`` array.
    RuntimeError
        If ``vertices``, ``faces`` and ``loops`` are not all on one device.

    See Also
    --------
    [`extend_hole`][ordito.holes.extend_hole]
        The general form, where the plane is yours to place.
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        Closes the flat rim this leaves.

    Examples
    --------
    A spherical cap whose rim sits at ``z = 0.5``, extended to a base half a unit below it:

    ```python
    import math

    import warp as wp

    import ordito as od

    vertices, faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    based_vertices, based_faces = od.holes.build_bottom(
        vertices, faces, wp.vec3(0.0, 0.0, 1.0), hole_extension=0.5
    )
    lower, upper = od.bounds.aabb(based_vertices)
    print(based_vertices.shape, f"{lower[2]:.3f}")  # (85,) 0.000
    ```
    """
    require_same_device(vertices=vertices, faces=faces, loops=loops)
    device = faces.device
    packed = _packed_rims(vertices, faces, loops)
    if packed is None:
        return _mesh_and_provenance(
            vertices, faces, _launch.clone(vertices), _launch.clone(faces), return_provenance
        )

    extremes = _launch.full(packed.n_loops, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_holes.loop_extreme_projection,
        dim=packed.total,
        inputs=[vertices, packed.flat_loops, None, packed.offsets, direction, extremes],
        device=device,
    )
    # Each rim's plane origin is formed from its extreme as the extension reads it.
    new_vertices, new_faces = _extend_packed_rims(
        vertices, faces, packed, direction, extremes=extremes, extension=hole_extension
    )
    return _mesh_and_provenance(
        vertices, faces, new_vertices, new_faces, return_provenance, packed.flat_loops
    )


def _packed_rims(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: Sequence[wp.array[wp.int32]] | None,
) -> _PackedLoops | None:
    """
    Pack the rims to extend, or ``None`` when there is nothing to extend.

    The packed form is ``_PackedLoops`` -- the same one the fill engine consumes -- rather than a
    second bookkeeping type of its own. The extension kernels read only its ``flat_loops`` and
    ``offsets``, finding each slot's loop by a search of the offsets, so its device tables are
    never uploaded here.

    A rim set that is present but entirely empty is "nothing to extend" and answers ``None``, which
    is why this does not simply return
    [`_packed_loop_argument`][ordito.holes._packed_loop_argument]'s result: that helper keeps an
    empty loop, since a per-loop answer still owes it an entry.
    """
    rims = _packed_loop_argument(vertices, faces, loops)
    return None if rims is None or rims.total == 0 else rims


def _extend_packed_rims(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    rims: _PackedLoops,
    plane_normal: wp.vec3,
    *,
    origin: wp.vec3 | None = None,
    extremes: wp.array[wp.float32] | None = None,
    extension: float = 0.0,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Project every packed rim vertex onto its loop's plane and bridge the two rings.

    Every loop's plane passes through ``origin``, or -- given ``extremes`` instead -- loop
    ``loop``'s through ``plane_normal * (extremes[loop] - extension)``. Each rim slot finds its
    loop from the offsets (``kernels/array.loop_owner``), so no per-slot table is uploaded.
    """
    device = faces.device
    total = rims.total
    n_vertices = vertices.size
    n_faces = faces.size // 3
    extended_vertices = _launch.empty(n_vertices + total, dtype=wp.vec3, device=device)
    extended_faces = _launch.empty(3 * (n_faces + 2 * total), dtype=wp.int32, device=device)
    _launch.copy(extended_vertices[:n_vertices], vertices)
    _launch.copy(extended_faces[: 3 * n_faces], faces)
    _launch.launch(
        kernel_holes.extend_rim_to_ring,
        dim=total,
        inputs=[
            vertices,
            rims.flat_loops,
            None,
            rims.offsets,
            plane_normal,
            wp.vec3() if origin is None else origin,
            extremes,
            wp.float32(extension),
            wp.int32(n_vertices),
            extended_vertices[n_vertices:],
            odt.as_dense(extended_faces[3 * n_faces :]).reshape((2 * total, 3)),
        ],
        device=device,
    )
    return extended_vertices, extended_faces


def fillable_loop_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: Sequence[wp.array[wp.int32]] | None = None,
) -> wp.array[wp.bool]:
    """
    Which boundary loops a min-weight fill can close without producing an invalid mesh.

    [`fill_min_weight`][ordito.holes.fill_min_weight] triangulates a rim over its **own** vertices,
    which fails in two combinatorial ways that have nothing to do with the metric. This names them
    per loop, so the policy is the caller's rather than a flag's:

    * **A repeated vertex.** A rim that visits one vertex twice is pinched there, and any
      triangulation
      of it folds through that pinch. A vertex shared by two *different* rims is the same pinch
      spread across two loops, and disqualifies both.
    * **A chord.** Two loop vertices that are *not* neighbours along the rim but are already joined
      by
      a mesh edge. The fill may propose that pair as a fill edge, and the mesh already has one, so
      that edge ends up with three faces. This is what
      ``fill_min_weight(resolve_multiple_edges=True)`` repairs *after* the fact, and a ``True`` here
      is exactly the case where that repair has nothing to do.

    !!! note "Conservative on the chord"
        The chord test is **sufficient, not necessary**: a chord-free loop cannot produce a
        duplicated edge whatever the dynamic program chooses, but a loop *with* a chord may still
        fill cleanly if the program happens to avoid it. A four-vertex rim with one diagonal already
        present is the smallest example -- there are two triangulations and only one collides. So
        read ``False`` as "check the result", not as "cannot be filled".

        Whether a loop is the "outer" one is deliberately absent: which boundary of an open surface
        is outer is a property of an embedding, not of the mesh. The practical form of that
        question, *which rim is the big one*, is answered by
        ``fill_min_weight(preserve_largest_hole=True)`` and by
        [`loop_perimeters`][ordito.boundary.loop_perimeters].

    !!! warning "A known gap: a seam *and* a pinch at the same vertex"
        The repeated-vertex check catches a pinch because
        [`boundary_loops`][ordito.boundary.boundary_loops]'s underlying walk represents it as a
        loop that visits one vertex twice. But when that vertex also sits on a non-orientable seam,
        the walk has no 2-regular path to fall back on and instead silently *drops* one of the
        vertex's two outgoing boundary edges -- so the loop this function sees is simply **shorter**
        than the true rim, with no repeated vertex to flag. Such a loop can pass this mask as
        fillable while not actually closing along real mesh edges. Closing the gap needs
        [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets] itself to
        detect and report the dropped edge.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    loops
        The boundary loops to test. When ``None`` they are computed with
        [`boundary_loops`][ordito.boundary.boundary_loops]; pass them when you already have them,
        since the returned mask is indexed by their order and a caller almost always needs both. A
        loop naming a vertex outside ``vertices`` answers ``False``: it cannot be triangulated over
        mesh vertices, and the two vertex-indexed tables below have no entry for it.

    Returns
    -------
    wp.array[wp.bool]
        ``(n_loops,)`` one entry per loop, ``True`` where the loop is simple, shares no vertex with
        another loop, and is chord-free, on ``faces.device``. ``True`` is a guarantee; ``False`` is
        a warning, per the note above.

    Raises
    ------
    TypeError
        If any loop is not a rank-1 ``wp.int32`` array.
    RuntimeError
        If ``vertices``, ``faces`` and ``loops`` are not all on one device.

    See Also
    --------
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        The fill this predicts the safety of.
    [`boundary_loops`][ordito.boundary.boundary_loops]
        Produces the loops, in the order this mask indexes.
    [`loop_perimeters`][ordito.boundary.loop_perimeters]
        Ranks the same loops by size, which is the other question a caller asks about a rim.

    Examples
    --------
    Deleting the five faces around one vertex of an icosphere opens a hole with a five-vertex
    rim, which the fill can close:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    keep = wp.array((faces.numpy().reshape(-1, 3) != 0).all(axis=1), dtype=wp.bool)
    vertices, faces = od.selection.submesh_from_face_mask(vertices, faces, keep)
    print(od.holes.fillable_loop_mask(vertices, faces).numpy().tolist())  # [True]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, loops=loops)
    device = faces.device
    packed = _packed_loop_argument(vertices, faces, loops)
    if packed is None:
        return _launch.empty(0, dtype=wp.bool, device=device)

    # ``vertices`` is the domain, so its length is the bound ``index_bound`` would go to the
    # device to re-derive. An unreferenced vertex only widens the two tables below, which are
    # indexed by vertex id.
    n_vertices = vertices.size
    fillable = _launch.full(packed.n_loops, value=True, dtype=wp.bool, device=device)
    if packed.total > 0:
        # A vertex on two different rims is a pinch *between* loops, and a vertex a single rim
        # visits twice is a pinch *within* one: filling either leaves that vertex non-manifold,
        # and a clean loop sharing a pinched vertex is exactly as unfillable as the pinched one.
        # Both read off the same per-vertex slot count, and the pass that applies it also fills the
        # vertex-indexed tables the chord test reads, with every unpinched vertex.
        counts = _launch.zeros(n_vertices, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_holes.count_loop_vertices,
            dim=packed.total,
            inputs=[
                packed.flat_loops,
                None,
                packed.offsets,
                wp.int32(n_vertices),
                counts,
                fillable,
            ],
            device=device,
        )
        # Each vertex's ``(loop, position along it)``, uninitialized: an entry is written exactly
        # where the count is 1, and the chord test reads the count first.
        loop_slots = _launch.empty(n_vertices, dtype=wp.vec2i, device=device)
        _launch.launch(
            kernel_holes.scatter_fillable_loop_slots,
            dim=packed.total,
            inputs=[packed.flat_loops, None, packed.offsets, counts],
            outputs=[fillable, loop_slots],
            device=device,
        )
        # Over the faces' corners, not the unique edges: the test is order-free and idempotent, so
        # the sort that deduplicates the edges buys nothing (``clear_loops_with_chords``).
        _launch.launch(
            kernel_holes.clear_loops_with_chords,
            dim=faces.size // 3,
            inputs=[faces, counts, loop_slots, packed.offsets, fillable],
            device=device,
        )
    return fillable


@overload
def stitch(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def stitch(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def stitch(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Stitch two single-boundary open meshes into one watertight mesh.

    Extracts the single boundary loop of each mesh
    ([`boundary_loops`][ordito.boundary.boundary_loops]) and joins them with
    [`stitch_loops`][ordito.holes.stitch_loops]. Each mesh must have
    exactly one boundary loop -- a restriction of this entry point, not of the seam construction;
    use ``stitch_loops`` directly to join specific loops of multi-boundary meshes. **No
    smoothing** is applied.

    Parameters
    ----------
    vertices_a, vertices_b
        ``(n_vertices,)`` vertex positions of each mesh.
    faces_a, faces_b
        ``(3 * n_faces,)`` flat triangle index buffers of each mesh.
    mates_a, mates_b
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of each mesh's faces
        when the caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]),
        which the boundary walks read rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` concatenated vertices (larger-boundary mesh first), on
        ``faces_a.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` concatenated, reindexed faces followed by the bridge triangles, on
        ``faces_a.device``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its input is the two meshes concatenated, A's
        vertices and faces first (as [`combine.concatenate`][ordito.combine.concatenate] joins
        them) whichever mesh the output puts first: every input vertex and face is its own source,
        and the bridge triangles have none (``-1``).

    Raises
    ------
    ValueError
        If either mesh does not have exactly one boundary loop of at least 3 vertices.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``vertices_b``, ``faces_b``, ``mates_a`` and ``mates_b`` are
        not all on one device.

    See Also
    --------
    [`stitch_loops`][ordito.holes.stitch_loops]
    [`stitch_min_weight`][ordito.holes.stitch_min_weight]
    [`boundary_loops`][ordito.boundary.boundary_loops]

    Examples
    --------
    Two spherical caps facing away from each other, their rims a unit apart, joined into one
    closed body:

    ```python
    import math

    import warp as wp

    import ordito as od

    top_vertices, top_faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    bottom_vertices = wp.array(top_vertices.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3)
    bottom_faces = od.repair.reverse_winding(top_faces)
    vertices, faces = od.holes.stitch(top_vertices, top_faces, bottom_vertices, bottom_faces)
    print(vertices.shape, faces.shape[0] // 3)  # (122,) 240
    print(od.validation.is_watertight(vertices, faces))  # True
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        mates_a=mates_a,
        mates_b=mates_b,
    )
    loop_a, loop_b = _single_boundary_loops(
        vertices_a, faces_a, vertices_b, faces_b, caller="stitch", mates_a=mates_a, mates_b=mates_b
    )
    if return_provenance:
        return stitch_loops(
            vertices_a, faces_a, loop_a, vertices_b, faces_b, loop_b, return_provenance=True
        )
    return stitch_loops(vertices_a, faces_a, loop_a, vertices_b, faces_b, loop_b)


@overload
def stitch_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def stitch_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def stitch_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Stitch two single-boundary open meshes with a minimum-weight band.

    Like [`stitch`][ordito.holes.stitch] but joins the two rims with the metric-minimizing band
    of [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight]
    instead of the greedy correspondence. Each mesh must have exactly one boundary loop.

    Parameters
    ----------
    vertices_a, vertices_b
        ``(n_vertices,)`` vertex positions of each mesh.
    faces_a, faces_b
        ``(3 * n_faces,)`` flat triangle index buffers of each mesh.
    metric
        Stitch metric; see
        [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight].
    up_dir
        Up direction for the ``"vertical"`` metric.
    n_vertices_a, n_vertices_b
        Optional exclusive bounds on each mesh's vertex indices, ``vertices_a.size`` and
        ``vertices_b.size`` when ``None``. The passes that read each mesh's faces check every index
        against its bound as they go, with no pass or readback of their own.
    mates_a, mates_b
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of each mesh's faces
        when the caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]),
        which the boundary walks read rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` concatenated vertices, on ``faces_a.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` concatenated, reindexed faces followed by the band triangles.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its input is the two meshes concatenated, A's
        vertices and faces first (as [`combine.concatenate`][ordito.combine.concatenate] joins
        them): every input vertex and face is its own source, and the band triangles have none
        (``-1``).

    Raises
    ------
    ValueError
        If either mesh does not have exactly one boundary loop of at least 3 vertices, or ``metric``
        is unknown, or if a mesh's faces hold an index outside ``[0, n_vertices)`` for its bound.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``vertices_b``, ``faces_b``, ``mates_a`` and ``mates_b`` are
        not all on one device.

    See Also
    --------
    [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight]
    [`stitch`][ordito.holes.stitch]

    Notes
    -----
    The band is the minimum-weight two-loop stitch; see
    [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight] for the metrics.

    Examples
    --------
    Two spherical caps facing away from each other, their rims a unit apart, joined into one
    closed body:

    ```python
    import math

    import warp as wp

    import ordito as od

    top_vertices, top_faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    bottom_vertices = wp.array(top_vertices.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3)
    bottom_faces = od.repair.reverse_winding(top_faces)
    vertices, faces = od.holes.stitch_min_weight(
        top_vertices, top_faces, bottom_vertices, bottom_faces
    )
    print(vertices.shape, faces.shape[0] // 3)  # (122,) 240
    print(od.validation.is_watertight(vertices, faces))  # True
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        mates_a=mates_a,
        mates_b=mates_b,
    )
    loop_a, loop_b = _single_boundary_loops(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        caller="stitch_min_weight",
        mates_a=mates_a,
        mates_b=mates_b,
    )
    new_vertices, new_faces = stitch_loops_min_weight(
        vertices_a,
        faces_a,
        loop_a,
        vertices_b,
        faces_b,
        loop_b,
        metric,
        up_dir,
        n_vertices_a=n_vertices_a,
        n_vertices_b=n_vertices_b,
    )
    return _stitched_result(
        vertices_a, faces_a, vertices_b, faces_b, new_vertices, new_faces, return_provenance
    )


@overload
def stitch_smooth(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def stitch_smooth(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]: ...
@overload
def stitch_smooth(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[False] = False,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
@overload
def stitch_smooth(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: Literal[True],
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance
]: ...
def stitch_smooth(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    triangulate_only: bool = False,
    max_edge: float | None = None,
    max_edge_splits: int = 1000,
    max_angle_change_after_flip: float = math.radians(30.0),
    smooth_curvature: bool = True,
    natural_smooth: bool = False,
    edge_weights: str = "cotan",
    refine: Literal["max_edge", "density"] = "max_edge",
    method: Literal["parallel", "meshlib"] = "parallel",
    return_patch: bool = False,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Stitch two open meshes with a smooth, refined band.

    Like [`stitch_min_weight`][ordito.holes.stitch_min_weight] but the connecting band is then
    subdivided and smoothed by the same finisher as
    [`fill_smooth`][ordito.holes.fill_smooth]. Each mesh must have exactly one
    boundary loop. The cross-boundary smooth solve is always applied.

    Parameters
    ----------
    vertices_a, vertices_b
        ``(n_vertices,)`` vertex positions of each mesh.
    faces_a, faces_b
        ``(3 * n_faces,)`` flat triangle index buffers of each mesh.
    metric
        Stitch metric; see
        [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight].
    up_dir
        Up direction for the ``"vertical"`` stitch metric.
    triangulate_only
        See [`fill_smooth`][ordito.holes.fill_smooth].
    max_edge
        See [`fill_smooth`][ordito.holes.fill_smooth].
    max_edge_splits
        See [`fill_smooth`][ordito.holes.fill_smooth].
    max_angle_change_after_flip
        See [`fill_smooth`][ordito.holes.fill_smooth].
    smooth_curvature
        See [`fill_smooth`][ordito.holes.fill_smooth].
    natural_smooth
        See [`fill_smooth`][ordito.holes.fill_smooth].
    edge_weights
        See [`fill_smooth`][ordito.holes.fill_smooth].
    refine
        See [`fill_smooth`][ordito.holes.fill_smooth].
    method
        ``"parallel"`` (default) refines and smooths the band on the device, as
        [`fill_smooth`][ordito.holes.fill_smooth] does, and is the default for the same reason:
        it is far faster. ``"meshlib"`` reproduces that library's band stitching exactly: the band
        starts at the rims' closest vertex pair and is chosen by a best-first search over pairs of
        rim positions, then refined and smoothed as that library's hole patching does (see
        [`fill_smooth`][ordito.holes.fill_smooth]), on the host. It takes only
        ``refine="max_edge"``.
    return_patch
        See [`fill_smooth`][ordito.holes.fill_smooth].
    n_vertices_a, n_vertices_b
        Optional exclusive bounds on each mesh's vertex indices, ``vertices_a.size`` and
        ``vertices_b.size`` when ``None``. The passes that read each mesh's faces check every index
        against its bound as they go, with no pass or readback of their own.
    mates_a, mates_b
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of each mesh's faces
        when the caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]),
        which the boundary walks read rather than pairing the halfedges again. Trusted, not checked.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` concatenated vertices followed by any inserted band vertices, on
        ``faces_a.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` concatenated, reindexed faces followed by the band faces; under
        ``method="meshlib"`` a split of a rim edge also cuts the face outside it, whose second
        half is appended.
    patch_mask : wp.array[wp.bool]
        ``(n_out_faces,)`` mask of the band faces; only when ``return_patch`` is ``True``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its input is the two meshes concatenated, A's
        vertices and faces first (as [`combine.concatenate`][ordito.combine.concatenate] joins
        them). Every input vertex and face is its own source. A band vertex the refinement
        inserts interpolates the vertices of the edge or face it split, which the smoothing then
        moves without changing where it came from, so a carried float field is that
        interpolation rather than the smoothed position. The band faces have no source (``-1``);
        a face cut from an input face has that face's.

    Raises
    ------
    ValueError
        If either mesh lacks exactly one boundary loop, or ``metric`` / ``edge_weights`` /
        ``refine`` / ``method`` is unknown, if ``method`` is ``"meshlib"`` with
        ``refine="density"``, or if a mesh's faces hold an index outside ``[0, n_vertices)``
        for its bound; under ``"meshlib"``, also if a face cannot be linked into an oriented
        manifold half-edge structure.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``vertices_b``, ``faces_b``, ``mates_a`` and ``mates_b`` are
        not all on one device.

    See Also
    --------
    [`stitch_min_weight`][ordito.holes.stitch_min_weight]
    [`fill_smooth`][ordito.holes.fill_smooth]

    Notes
    -----
    The three stages are: minimum-weight stitch, refine the band to the target edge length, then
    smooth its new interior vertices into both surrounding surfaces.

    The default target is the rims' mean edge length. On a rim whose edges are all one length that
    target equals every rim edge up to rounding, so whether those edges split is decided by the
    last bit of the mean, which the summation order (and so the device and the
    [`is_deterministic`][ordito.config.is_deterministic] setting) can change. Pass ``max_edge``
    for such input.

    Examples
    --------
    Two spherical caps facing away from each other, their rims a unit apart, joined into one
    closed body; the band gains vertices and bulges to continue both caps. ``max_edge`` is given
    because these rims are regular: by default every rim edge would sit exactly on the split
    threshold (see Notes):

    ```python
    import math

    import warp as wp

    import ordito as od

    top_vertices, top_faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    bottom_vertices = wp.array(top_vertices.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3)
    bottom_faces = od.repair.reverse_winding(top_faces)
    vertices, faces = od.holes.stitch_smooth(
        top_vertices, top_faces, bottom_vertices, bottom_faces, max_edge=0.25
    )
    print(vertices.shape)  # (650,)
    print(od.validation.is_watertight(vertices, faces))  # True
    print(f"{od.measures.volume(vertices, faces):.2f}")  # 4.53
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        mates_a=mates_a,
        mates_b=mates_b,
    )
    _check_stitch_metric(metric)
    if edge_weights not in ("cotan", "unit"):
        raise ValueError(f"edge_weights must be 'cotan' or 'unit', got {edge_weights!r}")
    _check_refine(refine)
    _check_method(method, "parallel", refine)

    loop_a, loop_b = _single_boundary_loops(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        caller="stitch_smooth",
        mates_a=mates_a,
        mates_b=mates_b,
    )
    if method == "meshlib":
        va_np, fa_np = _serial_inputs(vertices_a, faces_a, n_vertices_a)
        vb_np, fb_np = _serial_inputs(vertices_b, faces_b, n_vertices_b)
        n_a = va_np.shape[0]
        result = _serial_mesh.stitch(
            np.concatenate((va_np, vb_np)),
            np.concatenate((fa_np, fb_np + n_a)),
            n_a,
            metric=metric,
            up=up_dir,
            triangulate_only=triangulate_only,
            max_edge=max_edge,
            max_splits=max_edge_splits,
            max_angle=max_angle_change_after_flip,
            smooth_curvature=smooth_curvature,
            natural=natural_smooth,
            cotan=edge_weights == "cotan",
            track=return_provenance,
            device=faces_a.device,
        )
        return _serial_result(
            result,
            faces_a.device,
            n_a + vb_np.shape[0],
            fa_np.shape[0] + fb_np.shape[0],
            return_patch,
            return_provenance,
        )

    device = faces_a.device
    n_faces_before = (faces_a.size + faces_b.size) // 3
    n_vertices_before = vertices_a.size + vertices_b.size
    combined_vertices, combined_faces = stitch_loops_min_weight(
        vertices_a,
        faces_a,
        loop_a,
        vertices_b,
        faces_b,
        loop_b,
        metric,
        up_dir,
        n_vertices_a=n_vertices_a,
        n_vertices_b=n_vertices_b,
    )
    n_faces_after = combined_faces.size // 3
    patch_mask = _patch_mask(n_faces_before, n_faces_after, device)
    stitched = None
    if return_provenance:
        stitched = _appended_provenance(
            n_vertices_before, n_faces_before, combined_faces, n_vertices_before
        )

    if triangulate_only:
        return _patched_result(
            combined_vertices, combined_faces, patch_mask, return_patch, stitched
        )

    target_edge = max_edge
    if target_edge is None:
        # Both rims in the combined numbering and their offsets, packed into one buffer by one
        # launch: loop A as given, loop B shifted past A's vertices.
        n_a, n_b = loop_a.size, loop_b.size
        n_ab = n_a + n_b
        rims = _launch.empty(n_ab + 3, dtype=wp.int32, device=device)
        flat_rims = _launch.view(rims, 0, n_ab)
        rim_offsets = _launch.view(rims, n_ab, n_ab + 3)
        _launch.launch(
            kernel_holes.combined_rim_loops,
            dim=n_ab,
            inputs=[loop_a, loop_b, wp.int32(vertices_a.size)],
            outputs=[flat_rims, rim_offsets],
            device=device,
        )
        target_edge = _mean_rim_edge_length(
            combined_vertices,
            _packed_loops(flat_rims, np.array([n_a, n_b], dtype=np.int64), rim_offsets),
        )
    return _refined_result(
        combined_vertices,
        combined_faces,
        n_vertices_before,
        patch_mask,
        (
            target_edge,
            max_edge_splits,
            max_angle_change_after_flip,
            smooth_curvature,
            True,  # the reference pipeline forces the cross-boundary smooth here
            natural_smooth,
            edge_weights,
        ),
        refine,
        return_patch,
        stitched,
    )


def _refined_result(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_vertices_before: int,
    patch_mask: wp.array[wp.bool],
    settings: tuple[float, int, float, bool, bool, bool, str],
    refine: Literal["max_edge", "density"],
    return_patch: bool,
    patched: od.interpolation.Provenance | None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """
    Refine and smooth a patched mesh: the shared tail of the three ``*_smooth`` / refill paths.

    ``settings`` is ``refine_and_smooth_region``'s positional run from ``max_edge`` to
    ``edge_weights``; ``patched`` is the provenance of the patch, ``None`` when none is asked for,
    which the refinement's is chained onto.
    """
    if patched is None:
        new_vertices, new_faces, out_patch = od.smoothing.refine_and_smooth_region(
            vertices, faces, n_vertices_before, patch_mask, *settings, refine=refine
        )
        return _patched_result(new_vertices, new_faces, out_patch, return_patch, None)
    new_vertices, new_faces, out_patch, refined = od.smoothing.refine_and_smooth_region(
        vertices,
        faces,
        n_vertices_before,
        patch_mask,
        *settings,
        refine=refine,
        return_provenance=True,
    )
    return _patched_result(new_vertices, new_faces, out_patch, return_patch, patched.then(refined))


def _patched_result(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    patch_mask: wp.array[wp.bool],
    return_patch: bool,
    provenance: od.interpolation.Provenance | None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """Assemble a patching call's returns: the mask if asked, then the provenance if any."""
    if provenance is None:
        return (vertices, faces, patch_mask) if return_patch else (vertices, faces)
    if return_patch:
        return vertices, faces, patch_mask, provenance
    return vertices, faces, provenance


def _check_fill_metric(metric: str) -> None:
    """
    Reject an unknown fill metric, for the four entry points that take one.

    The four reach the engine (``_fill_packed_loops``) by different routes and three of them have
    paths that never reach it at all -- an empty mesh, a mesh with no hole, an empty loop list --
    so the check belongs at each boundary rather than at the table lookup. One spelling in one
    place because the message names the admissible set and has to stay derived from
    ``_METRIC_IDS``; ``fill_loops_min_weight`` went without it and surfaced a bare ``KeyError``.

    Raises
    ------
    ValueError
        If ``metric`` is not a key of ``_METRIC_IDS``.
    """
    if metric not in _METRIC_IDS:
        raise ValueError(f"metric must be one of {sorted(_METRIC_IDS)}, got {metric!r}")


def _check_stitch_metric(metric: str) -> None:
    """
    Reject an unknown stitch metric, for the two entry points that take one.

    The band metrics are a different menu from the fill metrics, so this is a separate table and a
    separate check; see ``_check_fill_metric`` for why the check sits at the boundary.

    Raises
    ------
    ValueError
        If ``metric`` is not a key of ``_STITCH_METRIC_IDS``.
    """
    if metric not in _STITCH_METRIC_IDS:
        raise ValueError(f"metric must be one of {sorted(_STITCH_METRIC_IDS)}, got {metric!r}")


def _check_refine(refine: str) -> None:
    """
    Reject an unknown subdivision criterion, for the three ``*_smooth`` / ``refill`` entry points.

    [`smoothing.refine_and_smooth_region`][ordito.smoothing.refine_and_smooth_region] raises on
    the same names, but each of these functions has paths that never reach it -- an empty mesh,
    ``triangulate_only``, a face mask selecting nothing -- so without this the documented
    ``Raises`` would hold on one path and not another, and a typo'd criterion would be silently
    accepted on the cheap ones.

    Raises
    ------
    ValueError
        If ``refine`` is neither ``"max_edge"`` nor ``"density"``.
    """
    if refine not in ("max_edge", "density"):
        raise ValueError(f"unknown refine {refine!r}, expected 'max_edge' or 'density'")


def _check_method(method: str, default: str, refine: str = "max_edge") -> None:
    """
    Reject an unknown ``method``, and a ``refine`` the serial pipeline does not have.

    Raises
    ------
    ValueError
        If ``method`` is neither ``default`` nor ``"meshlib"``, or if it is ``"meshlib"`` with
        ``refine="density"``: that pipeline refines by edge length alone.
    """
    if method not in (default, "meshlib"):
        raise ValueError(f"method must be {default!r} or 'meshlib', got {method!r}")
    if method == "meshlib" and refine != "max_edge":
        raise ValueError(f"method='meshlib' refines by edge length only, got refine={refine!r}")


def _serial_inputs(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], n_vertices: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Read a mesh back for the serial pipeline of ``method="meshlib"``.

    Raises
    ------
    ValueError
        If ``faces`` holds an index outside ``[0, n_vertices)``.
    """
    # The serial pipeline runs on the host: its every step is a dependent walk over a half-edge
    # structure that the next split or flip rewrites.
    vertices_np = read_array(vertices).reshape(-1, 3).astype(np.float32)
    faces_np = read_array(faces).reshape(-1, 3).astype(np.int32)
    bound = vertices_np.shape[0] if n_vertices is None else n_vertices
    if faces_np.size and (int(faces_np.min()) < 0 or int(faces_np.max()) >= bound):
        raise ValueError(f"faces holds an index outside [0, {bound})")
    return vertices_np, faces_np


def _serial_result(
    result: _serial_mesh.Result,
    device: wp.DeviceLike,
    n_vertices: int,
    n_faces: int,
    return_patch: bool,
    return_provenance: bool,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance]
):
    """Upload a serial pipeline's result and assemble the patching call's returns."""
    vertices, faces, patch, provenance = _serial_arrays(
        result, device, n_vertices, n_faces, return_provenance
    )
    return _patched_result(vertices, faces, patch, return_patch, provenance)


def _serial_arrays(
    result: _serial_mesh.Result,
    device: wp.DeviceLike,
    n_vertices: int,
    n_faces: int,
    return_provenance: bool,
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.bool], od.interpolation.Provenance | None
]:
    """Upload a serial pipeline's mesh and patch, with its provenance when asked for."""
    vertices = wp.array(result.vertices, dtype=wp.vec3, device=device)
    faces = wp.array(result.faces.reshape(-1), dtype=wp.int32, device=device)
    patch = wp.array(result.patch, dtype=wp.bool, device=device)
    provenance = None
    if return_provenance:
        assert result.sources is not None
        assert result.weights is not None
        assert result.face_source is not None
        provenance = od.interpolation.Provenance.from_rows(
            odt.as_array2d(wp.array(result.sources, dtype=wp.int32, device=device), wp.int32),
            odt.as_array2d(wp.array(result.weights, dtype=wp.float32, device=device), wp.float32),
            wp.array(result.face_source, dtype=wp.int32, device=device),
            n_vertices,
            n_faces,
        )
    return vertices, faces, patch, provenance


def _single_boundary_loops(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    caller: str,
    mates_a: wp.array[wp.int32] | None = None,
    mates_b: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Return the one boundary loop of each mesh, or raise naming ``caller``.

    The shared precondition of the whole ``stitch*`` family: each mesh must have exactly one hole
    to zip to the other's. Loops shorter than three vertices are degenerate rather than holes and
    are dropped before counting, so a mesh carrying one is rejected on its real loop count.
    ``mates_a`` / ``mates_b`` are each mesh's halfedge mates when the caller holds them.
    """
    loops_a = [
        loop
        for loop in od.boundary.boundary_loops(vertices_a, faces_a, mates=mates_a)
        if loop.size >= 3
    ]
    loops_b = [
        loop
        for loop in od.boundary.boundary_loops(vertices_b, faces_b, mates=mates_b)
        if loop.size >= 3
    ]
    if len(loops_a) != 1 or len(loops_b) != 1:
        raise ValueError(
            f"{caller} requires each mesh to have exactly one boundary loop (>= 3 vertices); "
            f"got {len(loops_a)} and {len(loops_b)}"
        )
    return loops_a[0], loops_b[0]


@overload
def stitch_loops(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def stitch_loops(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def stitch_loops(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Join two meshes by triangulating the band between one boundary loop on each.

    The two rims are zippered into a watertight seam by a greedy, order-preserving correspondence
    -- the gap-bridging problem Barequet and Sharir (1995) pose, solved here by the standard
    minimal-perimeter heuristic: every A-edge is matched to the B vertex minimizing the
    added-triangle perimeter, the association is rotated so its shortest pair comes first, and a
    longest-increasing-subsequence correction forces the matching to be monotone
    (non-self-intersecting). **No smoothing or refinement** is applied — the seam reuses
    only the two loops' existing vertices, adding ``len(loop_a) + len(loop_b)`` bridge triangles.

    The larger loop is treated as A (the meshes are swapped internally when
    ``len(loop_a) < len(loop_b)``), so the output is invariant to argument order **except when the
    two loops are the same length**: the swap is on a strict inequality, so equal-length rims keep
    the caller's order, and A and B are not interchangeable — A's edges are matched to B's
    vertices, not the reverse — so two equal-length rims can produce a different seam either way
    round. Both loops must
    wind following the face orientation, as returned by
    [`boundary_loops`][ordito.boundary.boundary_loops]; the two boundaries are assumed to wind in
    opposite directions (as two open meshes facing each other do), so loop A is reversed to align
    them.

    Parameters
    ----------
    vertices_a, vertices_b
        ``(n_vertices,)`` vertex positions of each mesh.
    faces_a, faces_b
        ``(3 * n_faces,)`` flat triangle index buffers of each mesh.
    loop_a, loop_b
        ``(k_a,)`` and ``(k_b,)`` ordered vertex-index loops (``>= 3`` vertices each) around the
        boundary to join on each mesh, indexing ``vertices_a`` / ``vertices_b`` respectively.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` concatenation of ``vertices_a`` then ``vertices_b`` (larger loop
        first), on the device of the **larger** loop's mesh — which is the caller's ``faces_a``
        unless the swap above fired.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` original faces (B reindexed by ``len(vertices_a)``) followed by the
        bridge triangles, on that same device.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its input is the caller's two meshes
        concatenated, A's vertices and faces first (as
        [`combine.concatenate`][ordito.combine.concatenate] joins them) whichever mesh the swap
        put first: every input vertex and face is its own source, and the bridge triangles have
        none (``-1``).

    Raises
    ------
    ValueError
        If either loop has fewer than 3 vertices.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``loop_a``, ``vertices_b``, ``faces_b`` and ``loop_b`` are
        not all on one device.

    See Also
    --------
    [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight]
        The more robust choice, and the one to reach for when seam quality matters: it minimizes a
        triangulation metric over the whole rim pair instead of correcting a greedy correspondence.
    [`stitch`][ordito.holes.stitch]
    [`boundary_loops`][ordito.boundary.boundary_loops]
    [`concatenate`][ordito.combine.concatenate]

    Notes
    -----
    The correspondence and its monotonicity correction are inherently sequential and run on the
    host over the length-``len(loop_a)`` association array; the O(N·M) perimeter matrix, the
    reductions, and the triangle emission run in Warp kernels, and the perimeter matrix itself is
    never copied off the device.

    **This is the fast one, and that is the reason to keep it.** It is metric-free and makes one
    O(N·M) pass, where
    [`stitch_loops_min_weight`][ordito.holes.stitch_loops_min_weight] has to fill the same size
    table under a dependency that makes it ``N + M`` sequential steps. The DP is never the cheaper
    option -- prefer it for the seam it produces, not for speed.

    Examples
    --------
    Two spherical caps facing away from each other, their rims a unit apart, joined into one
    closed body, naming the two rims:

    ```python
    import math

    import warp as wp

    import ordito as od

    top_vertices, top_faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    bottom_vertices = wp.array(top_vertices.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3)
    bottom_faces = od.repair.reverse_winding(top_faces)
    loop_top = od.boundary.boundary_loops(top_vertices, top_faces)[0]
    loop_bottom = od.boundary.boundary_loops(bottom_vertices, bottom_faces)[0]
    vertices, faces = od.holes.stitch_loops(
        top_vertices, top_faces, loop_top, bottom_vertices, bottom_faces, loop_bottom
    )
    print(loop_top.shape, faces.shape[0] // 3)  # (24,) 240
    print(od.validation.is_watertight(vertices, faces))  # True
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        loop_a=loop_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        loop_b=loop_b,
    )
    n = loop_a.size
    m = loop_b.size
    # The input index of the output's first vertex and face: B's leads once the meshes swap.
    rotations = (0, 0)
    if n < m:
        rotations = (vertices_a.size, faces_a.size // 3)
        vertices_a, vertices_b = vertices_b, vertices_a
        faces_a, faces_b = faces_b, faces_a
        loop_a, loop_b = loop_b, loop_a
        n, m = m, n
    # Read *after* the swap: every allocation and launch below is on the A mesh's device, and the
    # swap is what decides which of the caller's two meshes that is.
    device = faces_a.device
    if m < 3:
        raise ValueError(f"each boundary loop must have at least 3 vertices, got {n} and {m}")
    n_vertices_a = vertices_a.size

    # Rim positions, loop A reversed so both rims wind the same way. Everything below reads loop A
    # reversed (``kernels/holes.rim_vertex``): neither the reversed nor the rolled loops are
    # written. Both rims are views of one allocation.
    positions = _launch.empty(n + m, dtype=wp.vec3, device=device)
    a_pos = _launch.view(positions, 0, n)
    b_pos = _launch.view(positions, n, n + m)
    _launch.launch(
        kernel_holes.stitch_rim_positions,
        dim=n + m,
        inputs=[vertices_a, loop_a, vertices_b, loop_b, wp.int32(0), wp.int32(0)],
        outputs=[a_pos, b_pos, None, None],
        device=device,
    )

    # Each A edge's best B vertex by the perimeter |a_i - b_j| + |a_{i+1} - b_j|, and the global
    # minimum's ``(shift_a, shift_b)``, side by side in one buffer: ``[col_0 .. col_{n-1}, shift_a,
    # shift_b]``, so the host reads the whole answer back once.
    col_and_shift = _launch.empty(n + 2, dtype=wp.int32, device=device)
    col_min = odt.as_dense(col_and_shift[:n])
    val_min = _launch.empty(n, dtype=wp.float32, device=device)
    _launch.launch_tiled(
        kernel_holes.row_argmin,
        dim=[n],
        inputs=[a_pos, b_pos, wp.int32(n), wp.int32(m), kernel_holes.LOOP_PAIR_PERIMETER],
        outputs=[col_min, val_min],
        block_dim=kernel_holes.ROW_ARGMIN_BLOCK,
        device=device,
    )
    _launch.launch(
        kernel_holes.global_argmin,
        dim=1,
        inputs=[col_min, val_min, wp.int32(n), col_and_shift[n:]],
        device=device,
    )
    col_and_shift_np = read_array(col_and_shift)
    shift_a = int(col_and_shift_np[n])
    shift_b = int(col_and_shift_np[n + 1])
    # Each edge's B vertex after rolling both loops so the global-min pair is first
    # (``argmin(roll(roll(perimeters, -shift_a, 0), -shift_b, 1), axis=1)``): the host holds the
    # columns already, so the roll is a host permutation rather than a launch.
    edge = (np.roll(col_and_shift_np[:n], -shift_a) - shift_b) % m

    row_roll = shift_a
    col_roll = shift_b

    # Wraparound-group fix: if the lowest-index group is split across the ends of ``edge``, roll
    # A so the group is contiguous. This has to run *before* the monotonicity pass below, which
    # reads ``edge`` as a linear sequence and would otherwise see one group as two.
    if edge[-1] == edge[0]:
        trailing = int(np.argmin(np.flip(edge) == edge[0]))
        if trailing > 0:
            edge = np.roll(edge, trailing)
            row_roll = (shift_a - trailing) % n

    # Monotonicity correction: re-pick the B vertex of every edge outside the longest
    # non-decreasing subsequence within the bracket of its stable neighbours, so the matching is
    # order-preserving. The sentinel value ``m`` closes the last bracket.
    edge_ext = np.append(edge, np.int32(m)).astype(np.int32)
    if np.all(np.diff(edge) >= 0):
        out_edge = _launch.array(edge_ext, dtype=wp.int32, device=device)
    else:
        unsorted_indices = _non_increasing_indices(edge_ext)
        stable_indices = np.delete(np.arange(edge_ext.size), unsorted_indices)
        next_indices = stable_indices[np.searchsorted(stable_indices, unsorted_indices)]
        # The edge map and the correction's two index lists, uploaded as one buffer.
        k = unsorted_indices.size
        upload = _launch.array(
            np.concatenate([edge_ext, unsorted_indices, next_indices]).astype(np.int32),
            dtype=wp.int32,
            device=device,
        )
        out_edge = odt.as_dense(upload[: n + 1])
        _launch.launch(
            kernel_holes.resolve_corrections,
            dim=1,
            inputs=[
                a_pos,
                b_pos,
                odt.as_dense(upload[n + 1 : n + 1 + k]),
                odt.as_dense(upload[n + 1 + k :]),
                wp.int32(k),
                wp.int32(row_roll),
                wp.int32(col_roll),
                wp.int32(n),
                wp.int32(m),
                out_edge,
            ],
            device=device,
        )

    # The band, referencing the concatenated vertex buffer (A first, then B offset), written
    # straight into the tail of the combined face buffer.
    combined_vertices, combined_faces, bridge = _stitched_mesh(
        vertices_a, faces_a, vertices_b, faces_b, n + m
    )
    _launch.launch(
        kernel_holes.bridge_faces,
        dim=n + m,
        inputs=[
            loop_a,
            loop_b,
            out_edge,
            wp.int32(row_roll),
            wp.int32(col_roll),
            wp.int32(n_vertices_a),
        ],
        outputs=[bridge],
        device=device,
    )
    return _stitched_result(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        combined_vertices,
        combined_faces,
        return_provenance,
        rotations,
    )


def _stitched_mesh(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    n_band_faces: int,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Concatenate two meshes with room for a band of ``n_band_faces`` faces after them.

    Returns the combined vertices (A's, then B's), the combined face buffer (A's faces, B's offset
    by A's vertex count, then the band) and a ``(3 * n_band_faces,)`` view of its unwritten band
    tail, which the caller fills. The same buffers as
    [`combine.concatenate`][ordito.combine.concatenate] followed by
    [`array.concatenate`][ordito.array.concatenate] with the band, each allocated once at its
    final size.
    """
    device = faces_a.device
    n_vertices_a = vertices_a.size
    n_vertices_b = vertices_b.size
    vertices = _launch.empty(n_vertices_a + n_vertices_b, dtype=wp.vec3, device=device)
    if n_vertices_a > 0:
        _launch.copy(vertices, vertices_a, count=n_vertices_a)
    if n_vertices_b > 0:
        _launch.copy(vertices, vertices_b, dest_offset=n_vertices_a, count=n_vertices_b)
    size_a = faces_a.size
    size_b = faces_b.size
    faces = _launch.empty(size_a + size_b + 3 * n_band_faces, dtype=wp.int32, device=device)
    if size_a > 0:
        _launch.copy(faces, faces_a, count=size_a)
    if size_b > 0:
        _launch.map(
            wp.add,
            faces_b,
            wp.int32(n_vertices_a),
            out=odt.as_dense(faces[size_a : size_a + size_b]),
        )
    # Warp raises on a zero-length slice, and a traceback that reached no cell has no band.
    band = (
        odt.as_dense(faces[size_a + size_b :])
        if n_band_faces > 0
        else _launch.empty(0, dtype=wp.int32, device=device)
    )
    return vertices, faces, band


def _non_increasing_indices(numbers: np.ndarray) -> np.ndarray:
    """
    Return the entry indices **not** in the longest non-decreasing subsequence of ``numbers``.

    Repeated integers are perturbed by adding ``linspace(0, 1, count, endpoint=False)`` within
    each equal-value group, so a run of equal values is treated as (weakly) increasing and kept.
    The equal-value grouping is done in NumPy rather than through ``trimesh.grouping.group``, so
    that nothing here puts ``trimesh`` on the shipped package's dependency list.
    """
    different = numbers.astype(np.float64)
    order = np.argsort(numbers, kind="stable")
    sorted_values = numbers[order]
    cut = np.flatnonzero(np.diff(sorted_values)) + 1
    for group in np.split(order, cut):
        different[group] += np.linspace(0.0, 1.0, num=len(group), endpoint=False)
    # The longest strictly increasing subsequence, by patience sorting (O(N log N)): ties would
    # break it, which the perturbation rules out.
    previous = np.zeros_like(different, dtype=np.int64)
    tails = -np.ones(different.size + 1, dtype=np.int64)
    size = 0
    for i, x in enumerate(different):
        subseq_size = int(np.searchsorted(different[tails[1 : size + 1]], x))
        previous[i] = tails[subseq_size]
        tails[subseq_size + 1] = i
        size = max(subseq_size + 1, size)
    subsequence = np.empty(size, different.dtype)
    k = tails[size]
    for i in range(size - 1, -1, -1):
        subsequence[i] = different[k]
        k = previous[k]
    absence_mask = np.isin(different, subsequence, assume_unique=True, invert=True)
    return np.flatnonzero(absence_mask)


# Stitch-metric name -> kernel selector (must match the METRIC_*_STITCH constants in
# kernels/holes.py).
_STITCH_METRIC_IDS = {"complex_stitch": 0, "edge_length_stitch": 1, "vertical": 2}


@overload
def stitch_loops_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def stitch_loops_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def stitch_loops_min_weight(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    loop_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    loop_b: wp.array[wp.int32],
    metric: str = "complex_stitch",
    up_dir: tuple[float, float, float] | None = None,
    *,
    n_vertices_a: int | None = None,
    n_vertices_b: int | None = None,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Join two meshes with a **minimum-weight** cylindrical band between one boundary loop on each.

    The two rims are aligned at their closest vertex pair and zippered by the band of
    ``len(loop_a) + len(loop_b)`` triangles that minimizes a stitch metric, found by a grid dynamic
    program over the two loops (``dp[i, j]`` = best band consuming ``i`` A-edges and ``j`` B-edges,
    each cell reading only the two before it, so the grid is filled one anti-diagonal at a time).
    Reuses only the loops' existing vertices. The metric-free greedy
    [`stitch_loops`][ordito.holes.stitch_loops] remains available.

    Parameters
    ----------
    vertices_a, vertices_b
        ``(n_vertices,)`` vertex positions of each mesh.
    faces_a, faces_b
        ``(3 * n_faces,)`` flat triangle index buffers of each mesh.
    loop_a, loop_b
        ``(k_a,)`` and ``(k_b,)`` ordered vertex-index loops (``>= 3`` vertices each) around the
        boundary to join on each.
    metric
        Stitch metric to minimize:

        - ``"complex_stitch"`` (default) — triangle aspect ratio plus a dihedral-smoothness edge
          term between adjacent band triangles and the surface.
        - ``"edge_length_stitch"`` — summed connection-edge length.
        - ``"vertical"`` — penalizes band area and normal deviation from ``up_dir``; pass
          ``up_dir``.
    up_dir
        Up direction for the ``"vertical"`` metric (defaults to ``(0, 0, 1)``); ignored otherwise.
    n_vertices_a, n_vertices_b
        Optional exclusive bounds on each mesh's vertex indices, ``vertices_a.size`` and
        ``vertices_b.size`` when ``None``. The passes that read each mesh's faces check every index
        against its bound as they go, with no pass or readback of their own.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` concatenation of ``vertices_a`` then ``vertices_b``, on
        ``faces_a.device``.
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` original faces (B reindexed by ``len(vertices_a)``) followed by the
        band triangles.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``. Its input is the two meshes concatenated, A's
        vertices and faces first (as [`combine.concatenate`][ordito.combine.concatenate] joins
        them): every input vertex and face is its own source, and the band triangles have none
        (``-1``).

    Raises
    ------
    ValueError
        If either loop has fewer than 3 vertices, or ``metric`` is unknown, or if a mesh's faces
        hold an index outside ``[0, n_vertices)`` for its bound.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``loop_a``, ``vertices_b``, ``faces_b`` and ``loop_b`` are
        not all on one device.

    See Also
    --------
    [`stitch_loops`][ordito.holes.stitch_loops]
    [`stitch_min_weight`][ordito.holes.stitch_min_weight]

    Examples
    --------
    Two spherical caps facing away from each other, their rims a unit apart, joined into one
    closed body, naming the two rims:

    ```python
    import math

    import warp as wp

    import ordito as od

    top_vertices, top_faces = od.creation.sphere_cap(angle=math.pi / 3, subdivisions=2)
    bottom_vertices = wp.array(top_vertices.numpy() * [1.0, 1.0, -1.0], dtype=wp.vec3)
    bottom_faces = od.repair.reverse_winding(top_faces)
    loop_top = od.boundary.boundary_loops(top_vertices, top_faces)[0]
    loop_bottom = od.boundary.boundary_loops(bottom_vertices, bottom_faces)[0]
    vertices, faces = od.holes.stitch_loops_min_weight(
        top_vertices, top_faces, loop_top, bottom_vertices, bottom_faces, loop_bottom
    )
    print(faces.shape[0] // 3)  # 240
    print(od.validation.is_watertight(vertices, faces))  # True
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        loop_a=loop_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        loop_b=loop_b,
    )
    _check_stitch_metric(metric)
    n_a = loop_a.size
    n_b = loop_b.size
    if n_a < 3 or n_b < 3:
        raise ValueError(f"each boundary loop must have at least 3 vertices, got {n_a} and {n_b}")

    device = faces_a.device
    metric_id = _STITCH_METRIC_IDS[metric]
    offset = vertices_a.size
    n_ab = n_a + n_b
    # Every rim-sized buffer below is a view of one allocation per dtype. The ``int32`` one holds
    # ``[start_a, start_b, face range flag, band triangle count]``, the rolled loops A and B, the
    # closest columns, each rim's rim-opposite scratch and the band DP's stripe ticket and progress,
    # and arrives ``RIM_NO_FACE``-filled (``-1``), which the scratch and the DP's slots need and the
    # rest overwrite; the closest-pair launch clears the flag both rim-opposite probes may raise.
    n_dp_slots = 1 + _stitch_stripe_count(n_a)
    ints = _launch.full(
        4 + 2 * n_ab + n_a + 4 * n_ab + n_dp_slots,
        kernel_holes.RIM_NO_FACE,
        dtype=wp.int32,
        device=device,
    )
    pair_and_count = _launch.view(ints, 0, 4)
    flag = _launch.view(pair_and_count, 2, 3)
    table_a = _edge_table(vertices_a, faces_a, n_vertices_a, flag)
    table_b = _edge_table(vertices_b, faces_b, n_vertices_b, flag)
    la_wp = _launch.view(ints, 4, 4 + n_a)
    lb_wp = _launch.view(ints, 4 + n_a, 4 + n_ab)
    col_min = _launch.view(ints, 4 + n_ab, 4 + n_ab + n_a)
    scratch = 4 + n_ab + n_a
    # The rims' positions, which the rolled positions then overwrite (nothing reads the first once
    # the closest pair is found), and the rim-opposite positions.
    positions = _launch.empty(2 * n_ab, dtype=wp.vec3, device=device)
    a_pos = _launch.view(positions, 0, n_a)
    b_pos = _launch.view(positions, n_a, n_ab)

    # Reverse loop A so the two rims wind oppositely (facing), then align both at the closest pair.
    # Everything runs on the device, the band's traceback included, so the one thing read back is
    # the band's triangle count: the closest pair is read where it was written, by the launch that
    # rolls both rims to it.
    _launch.launch(
        kernel_holes.stitch_rim_positions,
        dim=n_ab,
        inputs=[vertices_a, loop_a, vertices_b, loop_b, wp.int32(0), wp.int32(0)],
        outputs=[a_pos, b_pos, None, None],
        device=device,
    )
    # The closest vertex pair ``(i, j)`` between the two rims, the band start, into the first two
    # slots of ``pair_and_count``, the third cleared (``kernels/holes.global_argmin``): each rim-A
    # vertex's nearest rim-B vertex into ``col_min``, then the argmin over those -- the same
    # ``row_argmin`` / ``global_argmin`` reduction the greedy zippering uses, at the squared
    # distance rather than the perimeter. Ties resolve to the smallest ``i`` then smallest ``j``,
    # matching ``numpy.argmin`` on the flattened squared-distance matrix, which is never built.
    # ``kernels/holes.join_round`` answers the same question in one kernel, over labelled rim rows
    # of a shared vertex buffer rather than two position arrays.
    val_min = _launch.empty(n_a, dtype=wp.float32, device=device)
    _launch.launch_tiled(
        kernel_holes.row_argmin,
        dim=[n_a],
        inputs=[a_pos, b_pos, wp.int32(n_a), wp.int32(n_b), kernel_holes.LOOP_PAIR_SQ_DISTANCE],
        outputs=[col_min, val_min],
        block_dim=kernel_holes.ROW_ARGMIN_BLOCK,
        device=device,
    )
    _launch.launch(
        kernel_holes.global_argmin,
        dim=1,
        inputs=[col_min, val_min, wp.int32(n_a), _launch.view(pair_and_count, 0, 3)],
        device=device,
    )
    # The rolled rims: their positions, their vertex ids (the traceback's loops) and each rim's
    # edge keys for its rim-opposite probe, written by the pass that already holds both ends.
    keys = _launch.empty(2 * n_ab, dtype=wp.uint64, device=device)
    sort_a = _rim_sort(
        n_a, _launch.view(keys, 0, 2 * n_a), _launch.view(ints, scratch, scratch + 4 * n_a)
    )
    sort_b = _rim_sort(
        n_b,
        _launch.view(keys, 2 * n_a, 2 * n_ab),
        _launch.view(ints, scratch + 4 * n_a, scratch + 4 * n_ab),
    )
    _launch.launch(
        kernel_holes.stitch_rolled_rims,
        dim=n_ab,
        inputs=[vertices_a, loop_a, vertices_b, loop_b, pair_and_count, table_a.base, table_b.base],
        outputs=[a_pos, b_pos, la_wp, lb_wp, sort_a.keys, sort_a.slots, sort_b.keys, sort_b.slots],
        device=device,
    )
    a_opp, a_opp_valid = _rim_opposite(
        table_a, n_a, sort_a, _launch.view(positions, n_ab, n_ab + n_a)
    )
    b_opp, b_opp_valid = _rim_opposite(
        table_b, n_b, sort_b, _launch.view(positions, n_ab + n_a, 2 * n_ab)
    )
    up = wp.vec3(*(up_dir if up_dir is not None else (0.0, 0.0, 1.0)))

    dp = odt.empty_2d((n_a + 1, n_b + 1), wp.float32, device=device)
    came = odt.empty_2d((n_a + 1, n_b + 1), wp.int32, device=device)
    # Built once, outside the loop: the ten values below are the same on every one of the
    # ``n_a + n_b`` launches, and a wp.launch argument costs host time linearly on both devices, so
    # bundling them once here rather than passing all ten on every launch is a real saving.
    tables = kernel_holes.StitchTables()
    tables.a_pos = a_pos
    tables.b_pos = b_pos
    tables.a_opp = a_opp
    tables.a_opp_valid = a_opp_valid
    tables.b_opp = b_opp
    tables.b_opp_valid = b_opp_valid
    tables.up = up
    tables.metric_id = wp.int32(metric_id)
    tables.n_a = wp.int32(n_a)
    tables.n_b = wp.int32(n_b)
    dp_slots = scratch + 4 * n_ab
    _run_stitch_dp(tables, n_a, n_b, dp, came, _launch.view(ints, dp_slots, dp_slots + n_dp_slots))

    # Every path from the far corner to the seed is ``n_a + n_b`` steps, so the band is written at
    # that size straight into the tail of the combined buffer, and the count read back is short
    # only where the walk met a cell with no predecessor.
    n_steps = n_a + n_b
    combined_vertices, combined_faces, band_faces = _stitched_mesh(
        vertices_a, faces_a, vertices_b, faces_b, n_steps
    )
    _launch.launch(
        kernel_holes.trace_stitch_band,
        dim=1,
        inputs=[came, la_wp, lb_wp, wp.int32(offset)],
        outputs=[band_faces, _launch.view(pair_and_count, 3, 4)],
        device=device,
    )
    # The band size, with the face range flag beside it deciding whether to raise.
    bad_index, n_band = read_values(pair_and_count, 2, 2)
    if bad_index != 0:
        _raise_face_range(faces_a, table_a.n_vertices, "faces_a")
        _raise_face_range(faces_b, table_b.n_vertices, "faces_b")
    if n_band != n_steps:
        # A short band is the buffer's prefix, a contiguous view: nothing is copied.
        combined_faces = odt.as_dense(
            combined_faces[: combined_faces.size - 3 * (n_steps - n_band)]
        )
    return _stitched_result(
        vertices_a,
        faces_a,
        vertices_b,
        faces_b,
        combined_vertices,
        combined_faces,
        return_provenance,
    )


def _edge_table(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_vertices: int | None,
    flag: wp.array[wp.int32],
) -> _EdgeTable:
    """Build a rim-edge lookup over ``faces``, whose indices lie below ``n_vertices``."""
    # Any bound above every index orders the rim keys alike, so the choice changes no answer; the
    # range check is the face passes' own (``kernels/holes.corner_in_range``).
    if n_vertices is None:
        n_vertices = vertices.size
    # Every key packs two indices below ``n_vertices``, so it is below ``n_vertices ** 2`` and the
    # sort orders only that many low bits.
    key_bits = max(1, (n_vertices * n_vertices - 1).bit_length())
    return _EdgeTable(vertices, faces, flag, n_vertices, wp.uint64(n_vertices), key_bits)


def _rim_sort(total: int, keys: wp.array[wp.uint64], ints: wp.array[wp.int32]) -> _RimSort:
    """Lay the rim sort out in ``keys`` (``(2 * total,)``) and ``ints`` (``(4 * total,)``)."""
    return _RimSort(keys, _table_view(ints, 0, 2 * total), ints)


def _rim_opposite(
    table: _EdgeTable, total: int, sort: _RimSort, positions: wp.array[wp.vec3]
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Opposite-vertex position + validity per rim edge, for every loop in one pass.

    ``sort`` holds the ``total`` rim edges' undirected keys under ``table.base`` and the identity
    slots, written by the caller's own pass over the rim (``write_rim_sort_entry``: the fill's
    ``loop_rim_metrics``, the stitch's ``stitch_rolled_rims``). Sorted in place. ``positions`` is a
    ``(total,)`` view of a caller's buffer for the positions; the validity is the back quarter of
    ``sort.ints``.
    """
    device = table.faces.device
    keys, order, ints = sort
    if total > 0:
        _launch.radix_sort_pairs(keys, order, count=total, end_bit=table.key_bits)
    sorted_keys = odt.as_dense(keys[:total])
    slots = odt.as_dense(order[:total])
    third = _table_view(ints, 2 * total, 3 * total)
    _launch.launch(
        kernel_holes.probe_rim_edges,
        dim=table.faces.size // 3,
        inputs=[table.faces, sorted_keys, slots, table.base, third, table.flag],
        device=device,
    )
    valid = _table_view(ints, 3 * total, 4 * total)
    _launch.launch(
        kernel_holes.rim_opposite_positions,
        dim=total,
        inputs=[table.vertices, third, positions, valid],
        device=device,
    )
    return positions, valid


def _stitched_result(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    new_vertices: wp.array[wp.vec3],
    new_faces: wp.array[wp.int32],
    return_provenance: bool,
    rotations: tuple[int, int] = (0, 0),
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Return a stitch's mesh, with its provenance over A and B concatenated if asked.

    ``rotations`` is ``_appended_provenance``'s: the caller's input index of the output's first
    vertex and face, nonzero where the stitch put B's mesh first.
    """
    if not return_provenance:
        return new_vertices, new_faces
    n_vertices = vertices_a.size + vertices_b.size
    provenance = _appended_provenance(
        n_vertices, (faces_a.size + faces_b.size) // 3, new_faces, n_vertices, rotations=rotations
    )
    return new_vertices, new_faces, provenance


def _raise_face_range(faces: wp.array[wp.int32], n_vertices: int, name: str) -> None:
    """
    Raise for a face buffer the rim-edge passes flagged, naming its index range.

    The passes (``kernels/holes.corner_in_range``) say that some corner lies outside
    ``[0, n_vertices)``; this measures the faces, on the error path only, and raises when they do
    -- returning when they do not, so a caller holding two face buffers asks of each in turn.
    """
    # The bounds name the offending range in the message.
    lowest, highest = od.reduce.minmax(faces)
    if lowest < 0 or highest >= n_vertices:
        raise ValueError(
            f"{name} must index vertices in [0, {n_vertices}), got min={lowest} max={highest}"
        )


def _run_stitch_dp(
    tables: StructInstance,
    n_a: int,
    n_b: int,
    dp: odt.Array2dFloat32,
    came: odt.Array2dInt32,
    slots: wp.array[wp.int32],
    tiled: bool | None = None,
) -> None:
    """
    Fill the ``(n_a + 1) x (n_b + 1)`` band tables in place, from cell ``(0, 0)``.

    A cell reads only the cells above and to the left of it, so the grid needs ``n_a + n_b``
    sequential steps whichever way it is cut. The schedule chooses where those steps' barriers come
    from, and it is a pure cost knob -- every schedule computes the same cells with the same
    ``kernels/holes.stitch_cell_cost``, so ``dp`` and ``came`` come out byte-identical.

    * ``None`` (the default) takes the fastest on the device at hand. On CUDA that is one launch of
      row stripes (``kernels/holes.stitch_dp_stripes``), each warp following the stripe above as
      it posts its progress; ``slots`` is its ``(1 + _stitch_stripe_count(n_a),)`` ``-1``-filled
      ticket and progress. The CPU device runs a launch's threads in turn, so it takes one thread
      walking the grid in row-major order (``kernels/holes.stitch_dp_sweep``).
    * ``False`` walks one anti-diagonal per launch on CUDA: ``n_a + n_b`` of them, each a barrier.
      This is the reference schedule the others have to agree with. On the CPU device it is the
      row-major walk.
    * ``True`` gives one **block** a ``tile x tile`` square and launches one tile-diagonal at a
      time, so all but ``2 * ceil(n / tile)`` of the barriers become block-local.
    """
    device = wp.get_device(dp.device)
    is_cpu = device.is_cpu
    if tiled is None and not is_cpu and kernel_holes.STITCH_DP_TILE == kernel_holes.WARP_LANES:
        n_stripes = _stitch_stripe_count(n_a)
        _launch.launch_tiled(
            kernel_holes.stitch_dp_stripes,
            dim=n_stripes,
            inputs=[
                tables,
                _launch.view(slots, 0, 1),
                _launch.view(slots, 1, 1 + n_stripes),
                dp,
                came,
            ],
            block_dim=kernel_holes.WARP_LANES,
            device=device,
        )
        return
    # The other schedules start from every cell unreached and the seed.
    _launch.launch(
        kernel_holes.seed_stitch_tables, dim=(n_a + 1, n_b + 1), inputs=[dp, came], device=device
    )
    if tiled is None:
        tiled = not is_cpu
    if not tiled and is_cpu:
        _launch.launch(
            kernel_holes.stitch_dp_sweep, dim=1, inputs=[tables, dp, came], device=device
        )
        return
    if not tiled:
        for diag in range(1, n_a + n_b + 1):
            _launch.launch(
                kernel_holes.stitch_dp_diag,
                dim=min(diag, n_a) - max(0, diag - n_b) + 1,
                inputs=[tables, wp.int32(diag), dp, came],
                device=device,
            )
        return
    tile = kernel_holes.STITCH_DP_TILE
    rows = -(-(n_a + 1) // tile)
    cols = -(-(n_b + 1) // tile)
    for block_diag in range(rows + cols - 1):
        bi_lo = max(0, block_diag - cols + 1)
        bi_hi = min(block_diag, rows - 1)
        _launch.launch_tiled(
            kernel_holes.stitch_dp_tile,
            dim=bi_hi - bi_lo + 1,
            inputs=[tables, wp.int32(block_diag), wp.int32(bi_lo), wp.int32(tile), dp, came],
            block_dim=tile,
            device=device,
        )


def _stitch_stripe_count(n_a: int) -> int:
    """Return how many ``WARP_LANES``-row stripes cover the band grid's ``n_a + 1`` rows."""
    return -(-(n_a + 1) // kernel_holes.WARP_LANES)


@overload
def bridge_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    validate: bool = True,
    *,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def bridge_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    validate: bool = True,
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def bridge_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    validate: bool = True,
    *,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Join two boundary edges with a two-triangle patch, leaving the rest of both rims open.

    Where [`stitch_loops`][ordito.holes.stitch_loops] consumes two *complete* rims, this is the
    local operation underneath it: pick one edge on each side and close only that gap. Two open
    rims become one, so a bridge is how a tube is joined to another tube at a chosen seam, how a
    partially torn boundary is tacked back together, and -- when both edges lie on the *same* rim --
    how a handle is added, since bridging one loop to itself splits it into two.

    The patch is the quadrilateral ``(a1, a0, b1, b0)`` split along the ``a0 - b0`` diagonal, so it
    adds **two triangles and no vertices**. When the two edges already share a vertex -- they are
    consecutive along one rim -- that quadrilateral is a triangle and only **one** is added.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Only read to validate the two edges; the patch
        itself is purely topological, and nothing moves.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    edge_a
        A boundary edge as ``(v0, v1)``, **directed the way its face winds it** -- a row of
        [`oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges].
    edge_b
        The second boundary edge, in the same direction convention.
    validate
        Check that both edges are boundary edges of ``faces`` and that the patch would not
        duplicate an existing edge. Costs one pass over the faces and one readback, and builds no
        edge table; pass ``False`` when the edges came from
        [`oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges] and the pairing is
        known good.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_faces + 3,)`` or ``(3 * n_faces + 6,)`` input faces with the patch appended, on
        ``faces.device``. The appended block is the tail -- ``3`` entries longer than the input for
        the shared-vertex case, ``6`` otherwise -- so its size is what says which case was taken.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the patch triangles have none (``-1``).

    Raises
    ------
    ValueError
        If the two edges are the same edge, if ``validate`` is set and either is not a boundary
        edge of ``faces``, or if ``validate`` is set and the patch would create a second edge
        between a pair of vertices that already share one (which would leave the mesh
        non-manifold).
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`bridge_edges_smooth`][ordito.holes.bridge_edges_smooth]
        The multi-segment form, which curves the patch and adds vertices.
    [`join_closest_components`][ordito.holes.join_closest_components]
        The driver over this, when the pair to bridge is not the caller's to name.
    [`stitch_loops`][ordito.holes.stitch_loops]
        Joins two rims completely, where this joins one edge of each.
    [`oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges]
        Produces the edges this takes, already in the right direction.

    Examples
    --------
    Two parallel ``3 x 3`` grids a unit apart, facing away from each other, so each has its own rim.
    Bridging edge ``(0, 1)`` of the lower grid to the edge ``(10, 9)`` above it merges the two
    rims into one:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    grid_vertices, grid_faces = od.creation.grid(count=(3, 3))
    lower = grid_vertices.numpy()
    vertices = wp.array(np.vstack([lower, lower + [0.0, 0.0, 1.0]]), dtype=wp.vec3)
    faces = wp.array(
        np.concatenate([od.repair.reverse_winding(grid_faces).numpy(), grid_faces.numpy() + 9]),
        dtype=wp.int32,
    )
    print(len(od.boundary.boundary_loops(vertices, faces)))  # 2
    bridged = od.holes.bridge_edges(vertices, faces, (0, 1), (10, 9))
    print(bridged.numpy()[-6:].tolist())  # [1, 0, 10, 0, 9, 10]
    print(len(od.boundary.boundary_loops(vertices, bridged)))  # 1
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    edge_a = (int(edge_a[0]), int(edge_a[1]))
    edge_b = (int(edge_b[0]), int(edge_b[1]))
    _require_distinct_edges(edge_a, edge_b)
    if validate:
        joined = _bridge_joined_pairs(edge_a, edge_b)
        census, _ = _bridge_census(faces, [edge_a, edge_b, *joined])
        _require_rim_edges(edge_a, edge_b, census)
        _require_new_chords(edge_a, edge_b, joined, census[2:])
    bridged = _append_bridge_patch(faces, edge_a, edge_b)
    return _faces_and_provenance(vertices, faces, bridged, return_provenance)


def _append_bridge_patch(
    faces: wp.array[wp.int32], edge_a: tuple[int, int], edge_b: tuple[int, int]
) -> wp.array[wp.int32]:
    """Append the flat patch's one or two triangles to ``faces``."""
    triangles = _bridge_triangles(edge_a, edge_b)
    return _append_host_faces(faces, np.asarray(triangles, dtype=np.int32).reshape(-1))


def _append_host_faces(faces: wp.array[wp.int32], tail_np: np.ndarray) -> wp.array[wp.int32]:
    """
    Return ``faces`` followed by the host index buffer ``tail_np``, uploaded into place.

    One allocation at the final size, the device copy of ``faces`` and the upload of the tail
    straight into it, where uploading the tail first and concatenating staged it in a buffer of
    its own.
    """
    appended = _launch.empty(faces.size + tail_np.size, dtype=wp.int32, device=faces.device)
    _launch.copy(appended, faces, count=faces.size)
    if tail_np.size > 0:
        appended[faces.size :].assign(tail_np.astype(np.int32, copy=False))
    return appended


def _bridge_joined_pairs(edge_a: tuple[int, int], edge_b: tuple[int, int]) -> list[tuple[int, int]]:
    """List the pairs of *existing* vertices the flat patch joins: its two sides and diagonal."""
    a0, a1 = edge_a
    b0, b1 = edge_b
    incident = {(min(a0, a1), max(a0, a1)), (min(b0, b1), max(b0, b1))}
    pairs = []
    for triangle in _bridge_triangles(edge_a, edge_b):
        for k in range(3):
            u, v = triangle[k], triangle[(k + 1) % 3]
            key = (min(u, v), max(u, v))
            if key not in incident and key not in pairs:
                pairs.append(key)
    return pairs


@overload
def bridge_edges_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    sampling_step: float,
    validate: bool = True,
    *,
    method: Literal["hermite", "meshlib"] = "hermite",
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def bridge_edges_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    sampling_step: float,
    validate: bool = True,
    *,
    method: Literal["hermite", "meshlib"] = "hermite",
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def bridge_edges_smooth(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    sampling_step: float,
    validate: bool = True,
    *,
    method: Literal["hermite", "meshlib"] = "hermite",
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Join two boundary edges with a curved strip that leaves both surfaces smoothly.

    [`bridge_edges`][ordito.holes.bridge_edges] spans the gap with a flat patch, which creases
    against both surfaces as soon as the two edges are more than a triangle apart. This spans it
    with a strip of quadrilaterals instead, following the cubic through the two edge midpoints
    whose end tangents lie **in** the two incident triangles -- so the strip leaves each surface in
    the direction that surface was already going, and the crease is spread over the whole strip
    rather than concentrated at its two ends.

    The strip is subdivided until its segments are no longer than ``sampling_step``, and its width
    tapers linearly from the length of ``edge_a`` to that of ``edge_b``. Its two boundary chains
    start at the two ends of ``edge_a`` and finish at the two ends of ``edge_b``, so the existing
    four vertices are reused and only the interior ones are new. As in the flat form, two edges
    that already share a vertex give a fan from that vertex rather than a strip.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` triangle index buffer.
    edge_a
        A boundary edge as ``(v0, v1)``, directed the way its face winds it.
    edge_b
        The second boundary edge, in the same direction convention.
    sampling_step
        Target segment length along the strip. Smaller means more segments and a smoother patch;
        a step at or above the span gives the single segment
        [`bridge_edges`][ordito.holes.bridge_edges] would have produced, on the curve rather than
        on the chord.
    validate
        Check that both edges are boundary edges of ``faces`` and that the patch would not
        duplicate an existing edge, as in [`bridge_edges`][ordito.holes.bridge_edges].
    method
        ``"hermite"`` (default) samples one cubic Hermite segment in closed form on the device,
        reading back only the six positions it needs, where the other method reads the whole mesh
        back. ``"meshlib"`` reproduces that library's smooth bridge exactly: a quadrangle between
        the two edges split along a least-squares fair spline through the four control points,
        refitted three times to its resampled polyline, with the strip's width tapering between
        the two edge lengths.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    vertices : wp.array[wp.vec3]
        ``(n_out_vertices,)`` input positions, unchanged and in order, with the strip's interior
        vertices appended.
    faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` input faces with the strip's triangles appended.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every input vertex and face is its own
        source; the strip's vertices, placed on the curve rather than between input vertices, and
        its triangles have none (``-1``).

    Raises
    ------
    ValueError
        If ``sampling_step`` is not positive, if ``method`` is unknown, if either edge is not a
        directed edge of ``faces`` (checked whatever ``validate`` says, since the strip needs both
        incident faces), or for any of the reasons [`bridge_edges`][ordito.holes.bridge_edges]
        raises. Under ``"meshlib"``, also if the bridge would duplicate an existing edge, or if a
        face cannot be linked into an oriented manifold half-edge structure.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`bridge_edges`][ordito.holes.bridge_edges]
        The single-quadrilateral form, which adds no vertices.
    [`fill_smooth`][ordito.holes.fill_smooth]
        The same idea for a whole rim: a patch refined and faired rather than merely spanned.

    Notes
    -----
    !!! note "The curve is a cubic, not an optimum"
        The strip follows one cubic Hermite segment fitted to the two edge midpoints and the two
        incident-face tangents. Nothing minimizes its bending energy or checks it for
        self-intersection, so a step far smaller than the span across two nearly opposed edges can
        fold; run [`fix_self_intersections`][ordito.repair.fix_self_intersections] if the input
        pairing is not yours to choose.

    !!! note "Two opposed edges give a half-twisted strip, not an error"
        The strip's width direction interpolates from ``edge_a``'s to ``edge_b``'s. When the two
        run opposite ways the interpolation passes through a half turn whose axis is arbitrary, and
        the strip twists through it at one sample rather than curving smoothly. Reversing one of
        the two edges is what removes the twist.

    Examples
    --------
    Two parallel ``3 x 3`` grids a unit apart, facing away from each other, so each has its own rim.
    The strip between edge ``(0, 1)`` and the edge ``(10, 9)`` above it gets new vertices every
    quarter unit:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    grid_vertices, grid_faces = od.creation.grid(count=(3, 3))
    lower = grid_vertices.numpy()
    vertices = wp.array(np.vstack([lower, lower + [0.0, 0.0, 1.0]]), dtype=wp.vec3)
    faces = wp.array(
        np.concatenate([od.repair.reverse_winding(grid_faces).numpy(), grid_faces.numpy() + 9]),
        dtype=wp.int32,
    )
    new_vertices, new_faces = od.holes.bridge_edges_smooth(vertices, faces, (0, 1), (10, 9), 0.25)
    print(vertices.shape, new_vertices.shape)  # (18,) (26,)
    print(len(od.boundary.boundary_loops(new_vertices, new_faces)))  # 1
    print(od.validation.is_winding_consistent(new_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if sampling_step <= 0.0:
        raise ValueError(f"sampling_step must be positive, got {sampling_step}")
    if method not in ("hermite", "meshlib"):
        raise ValueError(f"method must be 'hermite' or 'meshlib', got {method!r}")
    device = faces.device
    a0, a1 = int(edge_a[0]), int(edge_a[1])
    b0, b1 = int(edge_b[0]), int(edge_b[1])
    _require_distinct_edges((a0, a1), (b0, b1))
    if method == "meshlib":
        vertices_np, faces_np = _serial_inputs(vertices, faces)
        result = _serial_mesh.bridge(
            vertices_np, faces_np, (a0, a1), (b0, b1), sampling_step, track=return_provenance
        )
        if result.faces.shape[0] == faces_np.shape[0]:
            raise ValueError(
                "both edges must be boundary edges of faces, and the bridge may not duplicate an "
                "existing edge"
            )
        out_vertices, out_faces, _, provenance = _serial_arrays(
            result, device, vertices.size, faces_np.shape[0], return_provenance
        )
        if provenance is None:
            return out_vertices, out_faces
        return out_vertices, out_faces, provenance
    # One scan of the faces answers the whole validation, finds each edge's opposite corner and
    # gathers the six positions the spline needs, all in one readback: a strip with interior
    # samples joins nothing but its own new vertices, so only the one-segment case -- the flat
    # patch -- reads the chord half, which is asked for up front so that case needs no second
    # scan. The host never reads back a buffer that scales with the mesh.
    joined = _bridge_joined_pairs((a0, a1), (b0, b1)) if validate else []
    census, positions_np = _bridge_census(faces, [(a0, a1), (b0, b1), *joined], vertices)
    if validate:
        _require_rim_edges((a0, a1), (b0, b1), census)
    opposite_a, opposite_b = int(census[0, 2]) - 1, int(census[1, 2]) - 1
    if opposite_a < 0 or opposite_b < 0:
        raise ValueError("both edges must be directed edges of faces, wound as their face winds")
    corners = np.array([a0, a1, b0, b1, opposite_a, opposite_b], dtype=np.int32)

    n_vertices = vertices.size
    interior_np, strip_np = _bridge_strip(positions_np, corners, n_vertices, sampling_step)
    if interior_np.shape[0] == 0:
        # One segment: the strip *is* the flat patch, which adds edges between existing vertices,
        # so the chord half of the check applies to it as it does in ``bridge_edges``.
        if validate:
            _require_new_chords((a0, a1), (b0, b1), joined, census[2:])
        patched = _append_bridge_patch(faces, (a0, a1), (b0, b1))
        return _mesh_and_provenance(
            vertices, faces, _launch.clone(vertices), patched, return_provenance
        )

    bridged_vertices = _launch.empty(
        n_vertices + interior_np.shape[0], dtype=wp.vec3, device=device
    )
    _launch.copy(bridged_vertices[:n_vertices], vertices)
    bridged_vertices[n_vertices:].assign(interior_np.astype(np.float32))
    bridged_faces = _append_host_faces(faces, strip_np.reshape(-1))
    return _mesh_and_provenance(vertices, faces, bridged_vertices, bridged_faces, return_provenance)


def _bridge_strip(
    positions_np: np.ndarray, corners: np.ndarray, n_vertices: int, sampling_step: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample the bridge cubic and build the strip: interior positions, and the triangle rows.

    Host-side NumPy over six positions and a handful of samples -- the strip never scales with the
    mesh, so a kernel here would buy a launch and no parallelism.

    **Slerping the width direction instead of normalizing a lerp was measured and declined.** The
    two spellings trace the same great-circle arc at different speeds, so adopting slerp would move
    every sample of every call; what it buys, against the angle between the two edges' width
    directions, is nothing where callers actually are and a real improvement only in a band nothing
    reaches:

    | angle apart | ``max|lerp - slerp|``, as a fraction of the width | worst swing, lerp -> slerp |
    |---|---|---|
    | 5 deg | 0.00 % | 0.4 -> 0.4 deg |
    | 30 deg | 0.11 % | 2.6 -> 2.5 deg |
    | 65 deg (the benchmarked hemisphere pair) | 1.12 % | 10.5 -> 9.3 deg |
    | 90 deg | 3.55 % | 9.5 -> 7.5 deg |
    | 170 deg | 40.8 % | 62.3 -> 14.2 deg |
    | 179 deg | 58.8 % | 87.0 -> 14.9 deg |

    So it perturbs the one pair the suite times by about a percent of the width for no gain, and
    only pays past ~150 degrees -- where the docstring of the public entry point already tells the
    caller to reverse one of the two edges instead. **And it does not fix the case that raised the
    question**: at exactly 180 degrees ``sin(omega)`` is zero, slerp is ``0 / 0``, and the twist
    axis is as arbitrary as it is here, so the degenerate branch below is needed either way.
    """
    a0, a1, b0, b1 = (int(corners[k]) for k in range(4))
    pa0, pa1, pb0, pb1, pta, ptb = positions_np

    center_a, center_b = 0.5 * (pa0 + pa1), 0.5 * (pb0 + pb1)
    # The tangent lies in the incident triangle's plane, runs across its edge and points into it, so
    # the spline's end control points sit inside the two surfaces and the curve leaves them
    # tangentially rather than at an angle.
    tangent_a = _unit(np.cross(_unit(np.cross(pa1 - pa0, pta - pa0)), _unit(pa1 - pa0)))
    tangent_b = _unit(np.cross(_unit(np.cross(pb1 - pb0, ptb - pb0)), _unit(pb1 - pb0)))
    # The cubic leaves A along -tangent_a and arrives at B along +tangent_b, so it continues each
    # surface rather than turning off it, and both velocities are scaled by the span -- a cubic
    # whose end velocities do not grow with the gap it crosses is a chord with a kink at each end.
    span = float(np.linalg.norm(center_b - center_a))
    velocity_0 = -span * tangent_a
    velocity_1 = span * tangent_b

    def hermite(u: np.ndarray) -> np.ndarray:
        column = u[:, None]
        squared, cubed = column * column, column * column * column
        return (
            (2.0 * cubed - 3.0 * squared + 1.0) * center_a
            + (cubed - 2.0 * squared + column) * velocity_0
            + (-2.0 * cubed + 3.0 * squared) * center_b
            + (cubed - squared) * velocity_1
        )

    dense = hermite(np.linspace(0.0, 1.0, 64))
    arc_length = float(np.linalg.norm(np.diff(dense, axis=0), axis=1).sum())
    n_segments = max(1, math.ceil(arc_length / sampling_step))
    if n_segments == 1:
        rows = [t for t in ((a1, a0, b0), (a0, b1, b0)) if len(set(t)) == 3]
        return np.zeros((0, 3), dtype=np.float64), np.asarray(rows, dtype=np.int32).reshape(-1, 3)

    # The strip's two chains run a1 -> b0 and a0 -> b1, which are the quadrilateral's own two sides.
    # Their width tapers from one edge's length to the other's, so both ends land on the existing
    # four vertices exactly and only the interior samples are new.
    width_dir_a, width_dir_b = _unit(pa0 - pa1), _unit(pb1 - pb0)
    length_a = float(np.linalg.norm(pa1 - pa0))
    length_b = float(np.linalg.norm(pb1 - pb0))
    parameters = np.linspace(0.0, 1.0, n_segments + 1)
    samples = hermite(parameters)
    directions = (1.0 - parameters)[:, None] * width_dir_a + parameters[:, None] * width_dir_b
    # The blend collapses to zero where the two width directions are anti-parallel: the strip has
    # to make a half turn there and every half turn is as good as another, so the normalized lerp
    # has a jump discontinuity rather than a value at that sample. Take the limit from the A side.
    # Without the guard this divides by zero and returns NaN positions -- and a *nearly* opposed
    # pair is worse still, dividing by round-off to give a finite but arbitrary direction, which is
    # why the floor is a tolerance and not an equality test. Both operands are unit vectors, so the
    # norm is in ``[0, 1]`` and an absolute floor is the scale-free test here.
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    fallback = width_dir_a if float(np.linalg.norm(width_dir_a)) > 0.0 else width_dir_b
    collapsed = norms[:, 0] < TOLERANCE_ZERO
    directions[collapsed] = fallback
    norms[collapsed] = max(float(np.linalg.norm(fallback)), TOLERANCE_ZERO)
    directions /= norms
    half_width = (0.5 * ((1.0 - parameters) * length_a + parameters * length_b))[:, None]
    minus_np = samples - half_width * directions
    plus_np = samples + half_width * directions

    # A shared vertex collapses that side of the strip onto the vertex itself, turning the strip
    # into a fan -- the multi-segment form of the flat patch's one-triangle case.
    interior: list[np.ndarray] = []
    minus_ids, plus_ids = [a1], [a0]
    for i in range(1, n_segments):
        for shared, ring, ids in ((a1 == b0, minus_np, minus_ids), (a0 == b1, plus_np, plus_ids)):
            if shared:
                ids.append(ids[0])
            else:
                ids.append(n_vertices + len(interior))
                interior.append(ring[i])
    minus_ids.append(b0)
    plus_ids.append(b1)

    rows = []
    for i in range(n_segments):
        for triangle in (
            (minus_ids[i], plus_ids[i], minus_ids[i + 1]),
            (plus_ids[i], plus_ids[i + 1], minus_ids[i + 1]),
        ):
            if len(set(triangle)) == 3:
                rows.append(triangle)
    return (
        np.asarray(interior, dtype=np.float64).reshape(-1, 3),
        np.asarray(rows, dtype=np.int32).reshape(-1, 3),
    )


def _unit(vector: np.ndarray) -> np.ndarray:
    """Normalize, leaving a zero vector alone."""
    norm = float(np.linalg.norm(vector))
    return vector if norm == 0.0 else vector / norm


@overload
def join_closest_components(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    max_distance: float | None = None,
    max_joins: int | None = None,
    return_provenance: Literal[False] = False,
) -> wp.array[wp.int32]: ...
@overload
def join_closest_components(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    max_distance: float | None = None,
    max_joins: int | None = None,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.int32], od.interpolation.Provenance]: ...
def join_closest_components(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    max_distance: float | None = None,
    max_joins: int | None = None,
    return_provenance: bool = False,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """
    Bridge the closest pairs of *open* components until the mesh is connected.

    The driver over [`bridge_edges`][ordito.holes.bridge_edges], and the step that turns a repair
    pipeline's output into a **single** solid rather than several. Where ``bridge_edges`` joins two
    edges the caller names and [`stitch_loops`][ordito.holes.stitch_loops] consumes two complete
    rims, this answers *"these are several open shells; make them one"* -- which no other entry
    point here does, because the question it has to settle first is *which* pieces to join.

    A component here is a set of faces connected through shared **vertices**, so two pieces that
    touch at a single vertex (a bowtie) are already one component and are not bridged.

    The rule is greedy nearest-link agglomeration, i.e. Kruskal over the components with the
    distance between their boundary vertices as the edge weight: take the globally closest pair of
    boundary vertices belonging to different components, bridge it, and repeat while a cross-
    component pair remains. Each join adds exactly **two triangles and no vertices** -- the two rims
    it touches become one open rim, left for a filler to close -- so the result grows by
    ``2 * (k - 1)`` faces for ``k`` open components.

    Ties are broken by the lower boundary-vertex index, so the answer does not depend on thread
    order.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions. Nothing moves and nothing is added, so this is only
        read.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    max_distance
        Refuse a join whose two boundary vertices are further apart than this. ``None`` (default)
        joins unconditionally, which is what the reference implementations do -- and which on a mesh
        holding genuinely separate objects welds them together, so pass a bound when the input might
        not be one broken surface.
    max_joins
        Stop after this many bridges. ``None`` (default) continues until one component remains or no
        admissible pair is left.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the result.

    Returns
    -------
    new_faces : wp.array[wp.int32]
        ``(3 * n_out_faces,)`` input face buffer with the bridge triangles appended, on
        ``faces.device``. A copy of ``faces`` when there is nothing to join -- fewer than two
        components, or no component with a boundary.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: every vertex and every input face is its own
        source, and the bridge triangles have none (``-1``).

    Raises
    ------
    ValueError
        If ``max_joins`` is negative.
    RuntimeError
        If ``vertices`` and ``faces`` are not all on one device.

    See Also
    --------
    [`bridge_edges`][ordito.holes.bridge_edges]
        The primitive this drives, and where the two-triangle patch is defined.
    [`stitch_loops`][ordito.holes.stitch_loops]
        Close two rims *completely* rather than tacking them together at one seam.
    [`fill_min_weight`][ordito.holes.fill_min_weight]
        What to run afterwards: the merged rim is left open on purpose.
    [`repair.remove_small_components`][ordito.repair.remove_small_components]
        The other answer to a multi-component mesh -- throw the extra pieces away instead.

    Notes
    -----
    The ``k - 1`` joins are sequential, one device launch each with nothing read back between
    them. The component labelling and the boundary edges are computed once; each join then edits
    them as its patch dictates -- the two bridged rim edges close, the patch's two chords open, the
    two components merge -- which is exactly what recomputing them from the grown face buffer would
    give, so each round costs one pass over the boundary vertices rather than over the mesh.

    A component with no boundary -- a closed shell -- has nothing to bridge to and is left alone, so
    an input of closed shells comes back unchanged rather than raising.

    Examples
    --------
    Two parallel ``3 x 3`` grids a unit apart, facing away from each other, so each has its own rim;
    one bridge welds them into a single component:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    grid_vertices, grid_faces = od.creation.grid(count=(3, 3))
    lower = grid_vertices.numpy()
    vertices = wp.array(np.vstack([lower, lower + [0.0, 0.0, 1.0]]), dtype=wp.vec3)
    faces = wp.array(
        np.concatenate([od.repair.reverse_winding(grid_faces).numpy(), grid_faces.numpy() + 9]),
        dtype=wp.int32,
    )
    labels = od.adjacency.face_connected_component_labels(faces)
    print(np.unique(labels.numpy()).size)  # 2
    joined = od.holes.join_closest_components(vertices, faces)
    labels = od.adjacency.face_connected_component_labels(joined)
    print(np.unique(labels.numpy()).size, joined.shape[0] // 3)  # 1 18
    ```
    """
    require_same_device(vertices=vertices, faces=faces)
    if max_joins is not None and max_joins < 0:
        raise ValueError(f"max_joins must be non-negative, got {max_joins}")
    max_distance_sq = wp.float32(float("inf") if max_distance is None else float(max_distance) ** 2)

    rim = _join_rim(vertices, faces, max_joins)
    if rim is None or rim.rounds == 0:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)
    rounds = rim.rounds
    if wp.get_device(faces.device).is_cpu:
        # The CPU device runs every round in one launch, which stops itself at the first round
        # with no admissible pair.
        _join_rounds(rim, max_distance_sq, rounds)
    else:
        for done in range(1, rounds + 1):
            _join_rounds(rim, max_distance_sq)
            # Only a distance bound can stop the joins before the components run out: then look
            # at the device's verdict after rounds 1, 2, 4, ..., so a stop wastes at most as many
            # rounds as it ran.
            if (
                max_distance is not None
                and done < rounds
                and done & (done - 1) == 0
                and _join_done(rim)
            ):
                break

    # The patch triangles, appended in join order: one read of how many there are.
    n_patch = _join_patch_size(rim)
    if n_patch == 0:
        return _faces_and_provenance(vertices, faces, _launch.clone(faces), return_provenance)
    joined = _launch.empty(faces.size + n_patch, dtype=wp.int32, device=faces.device)
    _launch.copy(joined, faces, count=faces.size)
    _launch.copy(joined, rim.patch, dest_offset=faces.size, count=n_patch)
    return _faces_and_provenance(vertices, faces, joined, return_provenance)


# ``pack_nearest_key`` is non-negative for any real candidate, so the largest ``int64`` is a seed no
# pair can reach -- which is what makes "no admissible pair" a value rather than a second flag.
_NEAREST_KEY_SEED = (1 << 63) - 1


class _JoinRim(NamedTuple):
    """
    ``join_closest_components``' boundary and component labels, kept current across its joins.

    A join appends a two-triangle patch and changes nothing else, so instead of regrouping the
    whole face buffer each round -- labelling its components, sorting every halfedge for the
    oriented boundary -- this edits the boundary table the way the patch edits the boundary: the
    two bridged rim edges become interior, the patch's diagonal is interior, and its two chords are
    new boundary edges wound as the patch winds them. Every boundary vertex stays one (the chords'
    tails are the bridged edges' tails), and the two components the patch touches merge. The table
    is kept in ascending undirected key, which packs ``(min, max)`` with the larger index as the
    high digit, ties in halfedge order: the rows ``boundary.oriented_boundary_edges`` emits, in
    halfedge order, sorted once on the host where they are read anyway. The edits find rows by that
    key, and the pairing breaks ties by row, so it sees exactly the rows, the row order and the
    label equalities a regroup would give.

    That holds while the boundary is edge-manifold around the joins: the components are labelled by
    vertex connectivity, so a chord between two of them cannot already be an edge, and a bridged
    edge occurred once, so the patch's edges are all that change in the count of each key.

    The table, the labels and the patch live on the device and each round is one launch of
    ``kernels/holes.join_round``, which pairs and bridges with nothing crossing to the host (on the
    CPU device every round is one launch, ``join_rounds``); the rim is read once, to rank its
    labels, and the patch size once at the end. The fields are views of one uploaded buffer, in its
    order: both halves of the rim table, the component of each original label, each vertex's
    original label, the round state, each row's partner and the patch.
    """

    vertices: wp.array[wp.vec3]
    radix: wp.int64
    n_rows: int
    rounds: int
    """
    The most joins there can be: each merges at least two of the rim's components, so
    ``n_labels - 1`` exhaust them, and ``max_joins`` caps it. A round after the last join returns
    at once on the device.
    """
    rows: wp.array[wp.int32]
    """``(2, n_rows, 3)`` both halves of the rim table: each row's two ends and its component."""
    component: wp.array[wp.int32]
    vertex_label: wp.array[wp.int32]
    state: wp.array[wp.int32]
    partner: wp.array[wp.int32]
    patch: wp.array[wp.int32]
    best: wp.array[wp.int64]


def _join_rim(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], max_joins: int | None = None
) -> _JoinRim | None:
    """Build the rim of ``faces``, or return ``None`` when it has no boundary."""
    device = faces.device
    # The rim rows come in halfedge order and are put in key order with the host read below.
    boundary = od.boundary.oriented_boundary_edges(vertices, faces)
    n_rows = int(boundary.shape[0])
    if n_rows == 0:
        return None
    # Components by *vertex* connectivity, each face joining its three corners: two face components
    # that share a vertex (a bowtie) are one component, and every vertex has exactly one label. A
    # rim vertex of one component is then joined by an edge to no vertex of another, so no bridge
    # chord can repeat an edge and no patch can repeat a face; face labels gave the shared vertex
    # to one side and let a bridge reverse an input face across it.
    # The faces' own edges are hooked as the threads form them, with no edge table; the forest and
    # the labels its flatten writes share one allocation.
    n_vertices = vertices.size
    parents, vertex_labels = _launch.carve(wp.int32, [n_vertices, n_vertices], device)
    _launch.launch(kernel_array.ARANGE[wp.int32], dim=n_vertices, inputs=[parents], device=device)
    n_faces = faces.size // 3
    _launch.launch(
        kernel_connected_components.ecl_init_parent_faces,
        dim=n_faces,
        inputs=[faces, parents],
        device=device,
    )
    if n_vertices >= kernel_connected_components.ECL_COMPRESS_FROM:
        _launch.launch(
            kernel_connected_components.ecl_compress,
            dim=n_vertices,
            inputs=[parents],
            device=device,
        )
    _launch.launch(
        kernel_connected_components.ecl_hook_faces,
        dim=n_faces,
        inputs=[faces, parents],
        device=device,
    )
    _launch.launch(
        kernel_connected_components.ecl_flatten,
        dim=n_vertices,
        inputs=[parents, vertex_labels, None],
        device=device,
    )
    table = odt.empty_2d((n_rows, 3), wp.int32, device=device)
    _launch.launch(
        kernel_holes.rim_rows_and_tail_labels,
        dim=n_rows,
        inputs=[boundary, vertex_labels, table],
        device=device,
    )
    # The one host read of the rim: its rows and each row's tail component, to rank the labels.
    # Only rim vertices are ever looked up (every one is some row's tail), so the compact names are
    # ranked over the rim alone; ranking keeps their order, and only equality and the merge's
    # minimum read them.
    table_np = read_array(table)
    # The rows in ascending undirected key (``kernels/holes.rim_edge_key``), ties kept in halfedge
    # order, the order the round kernels' searches and tie-break read.
    low = np.minimum(table_np[:, 0], table_np[:, 1]).astype(np.int64)
    high = np.maximum(table_np[:, 0], table_np[:, 1]).astype(np.int64)
    table_np = table_np[np.argsort(high * max(int(vertices.size), 1) + low, kind="stable")]
    names, row_labels = np.unique(table_np[:, 2], return_inverse=True)
    n_labels = int(names.size)
    rounds = n_labels - 1 if max_joins is None else min(n_labels - 1, max_joins)
    # One upload: the rows with their compact labels, the second (written) half of the table, the
    # identity component map, each rim vertex's label, the round state, and room for the partners
    # and the patch (at most two triangles a join), which need no values.
    state = np.zeros(kernel_holes.JOIN_STATE_SIZE, dtype=np.int32)
    state[kernel_holes.JOIN_COUNT] = n_rows
    vertex_compact = np.full(vertices.size, -1, dtype=np.int32)
    vertex_compact[table_np[:, 0]] = row_labels.reshape(-1)
    host = np.concatenate(
        [table_np[:, :2], row_labels.reshape(-1, 1).astype(np.int32)], axis=1
    ).reshape(-1)
    upload = np.concatenate(
        [
            host,
            np.zeros(3 * n_rows, dtype=np.int32),
            np.arange(n_labels, dtype=np.int32),
            vertex_compact,
            state,
            np.zeros(n_rows + 6 * max(rounds, 1), dtype=np.int32),
        ]
    )
    table_wp = _launch.array(upload, dtype=wp.int32, device=device)
    bounds = np.cumsum(
        [0, 6 * n_rows, n_labels, vertices.size, kernel_holes.JOIN_STATE_SIZE, n_rows]
    ).tolist()
    component, vertex_label, state_wp, partner = (
        odt.as_dense(table_wp[start:stop]) for start, stop in pairwise(bounds[1:])
    )
    return _JoinRim(
        vertices,
        wp.int64(max(int(vertices.size), 1)),
        n_rows,
        rounds,
        odt.as_dense(table_wp[: bounds[1]]).reshape((2, n_rows, 3)),
        component,
        vertex_label,
        state_wp,
        partner,
        odt.as_dense(table_wp[bounds[-1] :]),
        _launch.full(1, _NEAREST_KEY_SEED, dtype=wp.int64, device=vertices.device),
    )


def _join_rounds(
    rim: _JoinRim, max_distance_sq: wp.float32, rounds: int = 1, *, serial: bool | None = None
) -> None:
    """
    Run ``rounds`` rounds: each bridges the closest cross-component pair, if one is admissible.

    ``serial`` runs them in one launch of one block (``kernels/holes.join_rounds``), else one
    launch a round with a block a row (``join_round``); the two edit alike. ``None`` takes the one
    launch on the CPU device, whose blocks run in turn, and a launch a round elsewhere.
    """
    device = rim.vertices.device
    if serial is None:
        serial = wp.get_device(device).is_cpu
    seed = wp.int64(_NEAREST_KEY_SEED)
    tables = [rim.state, rim.best, rim.partner, rim.patch]
    if serial:
        _launch.launch_tiled(
            kernel_holes.join_rounds,
            dim=[1],
            inputs=[
                rim.vertices,
                rim.rows,
                rim.component,
                rim.vertex_label,
                max_distance_sq,
                rim.radix,
                seed,
                wp.int32(rounds),
                *tables,
            ],
            block_dim=kernel_holes.CLOSEST_PAIR_BLOCK,
            device=device,
        )
        return
    for _ in range(rounds):
        _launch.launch_tiled(
            kernel_holes.join_round,
            dim=[rim.n_rows],
            inputs=[
                rim.vertices,
                rim.rows,
                rim.component,
                rim.vertex_label,
                max_distance_sq,
                rim.radix,
                seed,
                *tables,
            ],
            block_dim=kernel_holes.CLOSEST_PAIR_BLOCK,
            device=device,
        )


def _join_done(rim: _JoinRim) -> bool:
    """Whether a round has found no admissible pair (a readback)."""
    return bool(read_scalar(rim.state, kernel_holes.JOIN_DONE))


def _join_patch_size(rim: _JoinRim) -> int:
    """Return the patch entries written so far (a readback)."""
    return int(read_scalar(rim.state, kernel_holes.JOIN_PATCH))


def _require_distinct_edges(edge_a: tuple[int, int], edge_b: tuple[int, int]) -> None:
    """Reject a bridge from an edge to itself, the one check ``validate=False`` keeps."""
    if tuple(edge_a) == tuple(edge_b):
        raise ValueError("edge_a and edge_b must be different edges")


def _bridge_census(
    faces: wp.array[wp.int32],
    pairs: Sequence[tuple[int, int]],
    vertices: wp.array[wp.vec3] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``kernels/holes.bridge_edge_census`` over a handful of vertex pairs, read back as ``(q, 3)``.

    One launch over the faces and one readback of the ``3 q`` counts, where the rim table and the
    mesh's edge table this answers for are each a pass that scales with the mesh. With
    ``vertices`` the same readback carries the ``(6, 3)`` ``float64`` positions of the
    first two pairs' endpoints and of their faces' third corners (``bridge_edges_smooth``'s
    spline); otherwise the second array is empty.
    """
    device = faces.device
    n_pairs = len(pairs)
    n_rows = n_pairs + (0 if vertices is None else 6)
    census = _launch.zeros((n_rows, 3), dtype=wp.int32, device=device)
    n_faces = faces.size // 3
    if n_faces > 0:
        queries = _launch.array(np.asarray(pairs, dtype=np.int32), dtype=wp.int32, device=device)
        _launch.launch(
            kernel_holes.bridge_edge_census,
            dim=(n_faces, n_pairs),
            inputs=[faces, queries, vertices, census],
            device=device,
        )
    # The counts decide the validation; the position rows are ``float32`` bits.
    census_np = read_array(census)
    positions_np = census_np[n_pairs:].view(np.float32).astype(np.float64)
    return census_np[:n_pairs], positions_np


def _require_rim_edges(
    edge_a: tuple[int, int], edge_b: tuple[int, int], census: np.ndarray
) -> None:
    """
    Reject a bridge edge that is not on the boundary wound as its face winds it.

    ``census`` is ``_bridge_census``' rows for ``edge_a`` and ``edge_b`` first. A row of
    [`oriented_boundary_edges`][ordito.boundary.oriented_boundary_edges] is a face edge whose
    undirected key occurs once, so on the rim both of its counts are exactly one.
    """
    for row, (name, edge) in enumerate((("edge_a", edge_a), ("edge_b", edge_b))):
        if int(census[row, 0]) != 1 or int(census[row, 1]) != 1:
            raise ValueError(
                f"{name}={edge} is not a boundary edge of faces, wound as its face winds it"
            )


def _require_new_chords(
    edge_a: tuple[int, int],
    edge_b: tuple[int, int],
    joined: Sequence[tuple[int, int]],
    census: np.ndarray,
) -> None:
    """
    Reject a flat patch whose new edges duplicate an existing one.

    ``joined`` is what the patch adds *between vertices that already exist*, and ``census`` its
    ``_bridge_census`` rows. The lookup is over the mesh's own edges rather than the rim's, since a
    chord across a thin neck is usually an interior edge.
    """
    for (u, v), row in zip(joined, census, strict=True):
        if int(row[0]) > 0:
            raise ValueError(
                f"bridging {tuple(edge_a)} to {tuple(edge_b)} would add a second edge between "
                f"{u} and {v}, leaving the mesh non-manifold; pick a different pair"
            )


def _bridge_triangles(
    edge_a: tuple[int, int], edge_b: tuple[int, int]
) -> list[tuple[int, int, int]]:
    """Build the one or two triangles of the flat patch, wound against both edges' own faces."""
    a0, a1 = edge_a
    b0, b1 = edge_b
    # The quadrilateral runs (a1, a0, b1, b0): each edge is traversed backwards from the way its own
    # face winds it, which is what makes the patch's outward side agree with the mesh's. It is split
    # along the a0-b0 diagonal, so a shared endpoint *on that diagonal* is the one case the split
    # cannot express: at a0 == b0 both halves fold onto a line and the patch comes out empty, and at
    # a1 == b1 the two halves are the same triangle wound opposite ways. Both are named here, and
    # the surviving triangle is the collapsed quad's own traversal. (Sharing both endpoints means
    # the two edges are one edge, which the caller rejects before reaching this.)
    if a0 == b0:
        return [(a1, a0, b1)]
    if a1 == b1:
        return [(a1, a0, b0)]
    # A *crossed* shared endpoint (a0 == b1 or a1 == b0) collapses exactly one half, which the
    # degeneracy filter removes correctly -- the survivor is already the right triangle.
    triangles = [(a1, a0, b0), (a0, b1, b0)]
    return [t for t in triangles if len(set(t)) == 3]


# ---------------------------------------------------------------------------
# Smooth-patch pipeline: min-weight fill / stitch -> region subdivision -> region smoothing.
# ---------------------------------------------------------------------------


def _patch_mask(
    n_faces_before: int, n_faces_after: int, device: wp.DeviceLike
) -> wp.array[wp.bool]:
    """
    Boolean face mask marking the trailing ``[n_faces_before, n_faces_after)`` fill faces.

    The eight ``return (*result, mask) if return_patch else result`` lines that consume this are
    **deliberately not** folded into a helper. Each is already one line, so a
    ``_finish_patch(vertices, faces, mask, return_patch)`` call would replace one line with one
    line and add an indirection the reader has to follow to learn it is a conditional tuple.
    Merging is for identity of *meaning*; these agree because "return two arrays,
    optionally with a mask" has only one shape, which is the noise case that rule names rather than
    a duplicated decision rule.
    """
    mask = _launch.zeros(n_faces_after, dtype=wp.bool, device=device)
    # Warp rejects a zero-length slice, and the "nothing was filled" caller passes an empty range.
    if n_faces_after > n_faces_before:
        _launch.fill_(mask[n_faces_before:], True)
    return mask


def _mean_rim_edge_length(
    vertices: wp.array[wp.vec3], loops: _PackedLoops, measured: wp.array[wp.float32] | None = None
) -> float:
    """
    Mean edge length over the rims of the given loops (the derived subdivision target).

    Every rim is closed, so its edge count is its vertex count and the mean is the total perimeter
    over ``sum(sizes)`` -- which makes this one
    [`_packed_perimeters`][ordito.holes._packed_perimeters] launch plus its one readback, the same
    measurement [`fill_small`][ordito.holes.fill_small] already pays. ``measured`` is the
    perimeters a fill measured on ``vertices``, read back instead of measured again.
    """
    count = int(loops.sizes_np.sum())
    if count == 0:
        return 0.0
    return float(_packed_perimeters(loops, vertices, measured).sum()) / count


def _hole_loops(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    preserve_largest_hole: bool = False,
    *,
    pinches: Literal["split", "gap"] = "split",
    mates: wp.array[wp.int32] | None = None,
) -> _PackedLoops | None:
    """
    Pack the fillable boundary loops (>= 3 vertices) of a mesh for on-device triangulation.

    Returns ``None`` when there is no fillable boundary loop. Costs **one** host readback (the loop
    offsets, which the ragged indexing needs anyway), plus a second one only under
    ``preserve_largest_hole``. ``mates`` are ``faces``' halfedge mates when the caller holds them;
    ``pinches`` is [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]'.

    That second readback stays on the host on purpose, and not because the argmax could not run on
    the device: what the host needs is the resulting *mask*, to build the ragged gather index that
    compacts the surviving loops. Reducing on the device would still have to bring the winner back,
    so it would add a launch and remove nothing.

    When ``preserve_largest_hole`` is ``True`` the single largest loop — the one with the greatest
    perimeter arc length; the first one on a tie — is excluded, leaving it open. This is the
    standard cut for disk-topology repair and UV parametrization, where exactly one boundary must
    survive. The perimeters come from one segmented-sum launch over the packed loops rather than a
    [`polyline_length`][ordito.polyline.polyline_length] call per loop (two synchronizations
    each).
    """
    packed = _boundary_loops_packed(vertices, faces, pinches=pinches, mates=mates)
    if packed is None:
        return None

    flat_loops, sizes_np, offsets = packed
    keep_np = sizes_np >= 3
    if preserve_largest_hole and bool(keep_np.any()):
        all_loops = _packed_loops(flat_loops, sizes_np, offsets)
        perimeter_np = _packed_perimeters(all_loops, vertices)
        # Only a fillable loop can be the one preserved, matching the pre-filter order.
        candidates_np = np.flatnonzero(keep_np)
        keep_np[candidates_np[int(np.argmax(perimeter_np[candidates_np]))]] = False
    if not keep_np.any():
        return None
    if keep_np.all():
        return _packed_loops(flat_loops, sizes_np, offsets)
    return _compact_packed_loops(flat_loops, sizes_np, keep_np)


def _compact_packed_loops(
    flat_loops: wp.array[wp.int32], sizes_np: np.ndarray, keep_np: np.ndarray
) -> _PackedLoops:
    """
    Repack only the loops ``keep_np`` selects, as one gather over their slots.

    Not one copy per surviving loop, and not a split into per-loop views followed by a re-pack of
    them: both of those cost a host call per loop, where this is one upload and one gather whatever
    the loop count.
    """
    keep_index_np = np.flatnonzero(np.repeat(keep_np, sizes_np))
    keep_index_wp = _launch.array(
        keep_index_np.astype(np.int32), dtype=wp.int32, device=flat_loops.device
    )
    return _packed_loops(od.array.gather(flat_loops, keep_index_wp), sizes_np[keep_np])


def _boundary_loops_packed(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    *,
    pinches: Literal["split", "gap"] = "split",
    mates: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.int32], np.ndarray, wp.array[wp.int32]] | None:
    """
    Every boundary loop of a mesh as one packed buffer, its host sizes and its device offsets.

    ``None`` if there is none. ``mates`` are ``faces``' halfedge mates when the caller holds them;
    ``pinches`` is [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]'.

    The packed buffer is
    [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]' own, handed on
    unsplit; the sizes come from the single offsets readback the
    ragged indexing needs anyway, or with one loop from the buffer's own length.
    """
    flat_loops, offsets = od.boundary.boundary_loops_with_offsets(
        vertices, faces, pinches=pinches, mates=mates
    )
    if offsets.size == 1:
        return None
    if offsets.size == 2:
        # One loop is the whole buffer: its size is host metadata, and nothing is read back.
        return flat_loops, np.array([flat_loops.size], dtype=np.int64), offsets
    return flat_loops, np.diff(read_array(offsets).astype(np.int64)), offsets


def _packed_loop_argument(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    loops: Sequence[wp.array[wp.int32]] | None,
) -> _PackedLoops | None:
    """
    Pack a public ``loops=`` argument, or the mesh's own boundary loops when it is ``None``.

    ``None`` goes through [`_boundary_loops_packed`][ordito.holes._boundary_loops_packed] rather
    than [`boundary_loops`][ordito.boundary.boundary_loops]: the latter splits that same buffer
    into one ``wp.array`` view per loop only for this to concatenate them straight back, and both
    halves cost a host call per loop -- so the round trip scales with the *loop count*, the one
    axis a packed engine exists to make free.

    Returns ``None`` when there is no loop at all. A caller that also rejects all-empty loops
    tests ``total`` itself, since an empty loop is still an entry in a per-loop answer.
    """
    if loops is None:
        packed = _boundary_loops_packed(vertices, faces)
        return None if packed is None else _packed_loops(*packed)
    loops = list(loops)
    for loop in loops:
        odt.ensure_ndim(loop, 1, dtype=wp.int32)
    return _pack_loops(loops) if loops else None


def _faces_and_provenance(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    new_faces: wp.array[wp.int32],
    return_provenance: bool,
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], od.interpolation.Provenance]:
    """Return a filler's ``new_faces``, with the provenance of the faces it appended if asked."""
    if not return_provenance:
        return new_faces
    return new_faces, _appended_provenance(vertices.size, faces.size // 3, new_faces, vertices.size)


def _mesh_and_provenance(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    new_vertices: wp.array[wp.vec3],
    new_faces: wp.array[wp.int32],
    return_provenance: bool,
    vertex_sources: wp.array[wp.int32] | None = None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Return an extension's or a bridge's mesh, with the provenance of what it appended if asked.

    ``vertex_sources`` names the input vertex each appended vertex copies, in order (an
    extension's rim vertex); without it an appended vertex has no source.
    """
    if not return_provenance:
        return new_vertices, new_faces
    provenance = _appended_provenance(
        vertices.size, faces.size // 3, new_faces, new_vertices.size, vertex_sources=vertex_sources
    )
    return new_vertices, new_faces, provenance


def _appended_provenance(
    n_vertices: int,
    n_faces: int,
    new_faces: wp.array[wp.int32],
    n_out_vertices: int,
    *,
    vertex_sources: wp.array[wp.int32] | None = None,
    operator: odt.BsrMatrix[wp.float32] | None = None,
    rotations: tuple[int, int] = (0, 0),
) -> od.interpolation.Provenance:
    """
    Provenance of an edit that keeps its input mesh in place and appends behind it.

    Every input vertex and face is its own source; an appended face has none (a patch). An
    appended vertex copies ``vertex_sources``' entry, or has no source past it; with ``operator``,
    which then holds every row, the representatives are its own. The input is ``n_vertices``
    vertices and ``n_faces`` faces (two stitched meshes' together, A's first). ``rotations`` is
    the ``(vertex, face)`` input index of the first kept vertex and face, nonzero where the edit
    put B's mesh ahead of A's: kept element ``i`` came from ``(i + rotation) % n_kept``.
    """
    device = new_faces.device
    if operator is not None:
        vertex_index = od.interpolation.operator_representatives(operator)
    else:
        vertex_index = _kept_then_sources(
            n_vertices, n_out_vertices, vertex_sources, device, rotations[0]
        )
    face_index = _kept_then_sources(n_faces, new_faces.size // 3, None, device, rotations[1])
    return od.interpolation.Provenance(vertex_index, face_index, operator, n_vertices, n_faces)


def _kept_then_sources(
    n_kept: int,
    n_out: int,
    tail: wp.array[wp.int32] | None,
    device: wp.DeviceLike,
    rotation: int = 0,
) -> wp.array[wp.int32]:
    """``(n_out,)`` sources: the first ``n_kept`` rotated, then ``tail``, then ``-1``."""
    index = _launch.empty(n_out, dtype=wp.int32, device=device)
    if n_out > 0:
        _launch.launch(
            kernel_holes.kept_then_sources,
            dim=n_out,
            inputs=[wp.int32(n_kept), wp.int32(rotation), tail, index],
            device=device,
        )
    return index


def _cone_operator(n_vertices: int, packed: _PackedLoops) -> odt.BsrMatrix[wp.float32]:
    """``(n_vertices + n_loops, n_vertices)`` the weights ``_cone_packed_loops`` places with."""
    device = packed.flat_loops.device
    n_entries = n_vertices + packed.total
    n_rows = n_vertices + packed.n_loops
    offsets = _launch.empty(n_rows + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(n_entries, dtype=wp.int32, device=device)
    weights = _launch.empty(n_entries, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_holes.cone_operator_rows,
        dim=n_entries,
        inputs=[wp.int32(n_vertices), packed.flat_loops, None, packed.offsets],
        outputs=[offsets, columns, weights],
        device=device,
    )
    return od.array.bsr_from_csr(n_rows, n_vertices, offsets, columns, weights, nnz=n_entries)


def _packed_loops(
    flat_loops: wp.array[wp.int32], sizes_np: np.ndarray, offsets: wp.array[wp.int32] | None = None
) -> _PackedLoops:
    """
    Pack ``flat_loops`` of host ``sizes_np`` into a [`_PackedLoops`][ordito.holes._PackedLoops].

    ``offsets`` given is the device form the loops came with (the boundary walk's, or the
    packing's), so the fill's upload does not carry a second copy of it. Without it, the offsets
    are uploaded now, with the fill's tables in the same buffer.
    """
    sizes_np = sizes_np.astype(np.int64)
    total = int(sizes_np.sum())
    tables = None
    if offsets is None:
        offsets, tables = _upload_loop_tables(flat_loops.device, sizes_np, total, None)
    return _PackedLoops(
        flat_loops,
        sizes_np,
        offsets,
        tables,
        sizes_np.size,
        total,
        int(sizes_np.max()),
        int((sizes_np * sizes_np).sum()),
    )


def _upload_loop_tables(
    device: wp.DeviceLike, sizes_np: np.ndarray, total: int, offsets: wp.array[wp.int32] | None
) -> tuple[wp.array[wp.int32], _LoopTables]:
    """
    Upload the fill's device tables once, each a view into one buffer, and return the offsets.

    One upload for all of them: the per-call cost of a ``wp.array`` construction is several times a
    slice's, and none of these is written. The offsets ride along only when ``offsets`` is
    ``None``.
    """
    n = sizes_np.size
    triangle_sizes_np = np.maximum(sizes_np - 2, 0)
    parts = [
        np.concatenate([[0], np.cumsum(sizes_np * sizes_np)[:-1]]),
        np.concatenate([[0], np.cumsum(triangle_sizes_np)[:-1]]),
        np.repeat(np.arange(n, dtype=np.int64), sizes_np),
    ]
    with_offsets = offsets is None
    if with_offsets:
        starts_np = np.concatenate([[0], np.cumsum(sizes_np)[:-1]]).astype(np.int64)
        parts.insert(0, np.append(starts_np, total))
    uploaded = _launch.array(np.concatenate(parts).astype(np.int32), dtype=wp.int32, device=device)
    start = 0
    if offsets is None:
        offsets = _table_view(uploaded, 0, n + 1)
        start = n + 1
    return offsets, _LoopTables(
        _table_view(uploaded, start, start + n),
        _table_view(uploaded, start + n, start + 2 * n),
        _table_view(uploaded, start + 2 * n, start + 2 * n + total),
    )


def _packed_perimeters(
    loops: _PackedLoops, vertices: wp.array[wp.vec3], measured: wp.array[wp.float32] | None = None
) -> np.ndarray:
    """
    Measure the closed arc length of every packed loop, returning it on the host.

    ``measured`` is the perimeters a fill measured in its rim pass on ``vertices``, read back
    instead. Delegates to
    [`boundary.loop_perimeters_from_offsets`][ordito.boundary.loop_perimeters_from_offsets]
    rather than launching the segmented kernel again here: the packed layout *is* that function's
    argument list; the measure finds each position's loop from ``offsets``, so the fill's per-slot
    tables are not uploaded for it. ``validate=False``: ``offsets`` is built from ``sizes_np`` by
    the packing, not handed in from outside, so it already fits ``flat_loops`` by construction.
    """
    perimeters = measured
    if perimeters is None:
        perimeters = od.boundary.loop_perimeters_from_offsets(
            vertices, loops.flat_loops, loops.offsets, validate=False
        )
    # Readback: the callers threshold, rank or average the perimeters on the host. A few loops come
    # back through the cached scratch rather than a fresh host array.
    if loops.n_loops <= _FEW_LOOPS:
        return np.asarray(read_values(perimeters, 0, loops.n_loops), dtype=np.float32)
    return read_array(perimeters)


def _table_view(tables: wp.array[wp.int32], start: int, stop: int) -> wp.array[wp.int32]:
    """
    Dense view of ``tables[start:stop]``, or an empty buffer when the range is empty.

    Warp raises on a zero-length slice at the end of a buffer, which is where an empty ``loop_id``
    lands when every packed loop is empty.
    """
    if stop > start:
        return _launch.view(tables, start, stop)
    return _launch.empty(0, dtype=wp.int32, device=tables.device)
