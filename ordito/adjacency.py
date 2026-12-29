"""
Mesh face-adjacency graph: which faces share an edge, and what each adjacent pair looks like.

[`face_adjacency`][ordito.adjacency.face_adjacency] is the table every other function here reads:
one row per edge-adjacent face pair. The rest are per-adjacency-row quantities over that table, all
row-aligned with it, so a caller derives the pairs once and passes them in --
[`require_paired_adjacency`][ordito.adjacency.require_paired_adjacency] states the one rule those
keywords carry, and is public because the functions taking the pair span three modules.

- [`face_adjacency_unshared`][ordito.adjacency.face_adjacency_unshared] gives the two opposite
  corners of each pair, and [`face_adjacency_angles`][ordito.adjacency.face_adjacency_angles] the
  dihedral between the two faces.
- [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex] answers whether a pair is
  *convex* -- each face's third vertex on the inner side of the other's plane -- and
  [`face_adjacency_projections`][ordito.adjacency.face_adjacency_projections] returns the signed
  distances it thresholds, for callers that want the margin rather than the verdict.

[`face_connected_component_labels`][ordito.adjacency.face_connected_component_labels] is the one
whole-graph answer: face-level connected components over the same adjacency.
"""

from __future__ import annotations

from typing import Any, Literal, overload

import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    bucket_sorted_edge_keys,
    bucket_unique_edges,
    require_same_device,
    scan_count,
)
from ordito.config import is_deterministic
from ordito.constants import INDEX_RADIX_PAIR, TOLERANCE_MERGE_CONSTANT
from ordito.kernels import adjacency as kernel_adjacency
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import halfedge as kernel_halfedge
from ordito.kernels import scatter as kernel_scatter
from ordito.kernels.algorithms import connected_components as kernel_connected_components


@overload
def face_adjacency(
    faces: wp.array[wp.int32],
    *,
    return_edges: Literal[False] = False,
    n_vertices: int | None = None,
    edges_paired: bool = False,
) -> odt.Array2dInt32: ...
@overload
def face_adjacency(
    faces: wp.array[wp.int32],
    *,
    return_edges: Literal[True],
    n_vertices: int | None = None,
    edges_paired: bool = False,
) -> tuple[odt.Array2dInt32, odt.Array2dInt32]: ...
def face_adjacency(
    faces: wp.array[wp.int32],
    *,
    return_edges: bool = False,
    n_vertices: int | None = None,
    edges_paired: bool = False,
) -> odt.Array2dInt32 | tuple[odt.Array2dInt32, odt.Array2dInt32]:
    """
    Face index pairs that share an undirected mesh edge.

    Each output row lists two face indices whose triangles share an edge (vertex
    pair). On a closed manifold mesh every interior edge appears exactly twice in
    the edge list, so only edges with duplicate sorted rows are kept—boundary edges
    that appear once are omitted.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` buffer of triangle vertex indices, the same flat layout as
        [`ordito.triangles`][ordito.triangles] and
        [`faces_to_edges`][ordito.edges.faces_to_edges].
    return_edges
        If ``True``, also return the shared vertex indices for each adjacency row.
    n_vertices
        Optional vertex count, used as the row-hashing radix. It does not change the answer:
        when ``None`` a fixed radix above every ``int32`` index packs the edges instead, in the
        same order, so no reduction or host readback is needed either way. When given it must be
        greater than every index in ``faces``; see the warning on
        [`hash_indices_rows`][ordito.grouping.hash_indices_rows].
    edges_paired
        Promise that every undirected edge is shared by exactly two faces -- what
        [`is_edge_manifold`][ordito.validation.is_edge_manifold] with
        ``allow_boundary_edges=False`` establishes. The adjacency then has exactly
        ``3 * n_faces / 2`` rows and they are consecutive in the sorted edge-key order, so the
        run detection, its scan and the host read of the pair count are skipped. The answer is
        byte-identical to the default path on such a mesh. The promise is **not checked** beyond
        the face count's parity: on a mesh with a boundary or a non-manifold edge the rows are
        still valid face indices but pair faces that need not share an edge.

    Returns
    -------
    odt.Array2dInt32 or tuple of two such arrays
        ``(m, 2)`` **adjacency**, ``m`` the number of face pairs sharing an edge, on
        ``faces.device``. Row ``k`` gives face indices ``(f0, f1)`` with ``f0 <= f1`` (rows sorted
        in-place). Faces ``faces[3*f0:3*f0+3]`` and ``faces[3*f1:3*f1+3]`` share an edge.

        When ``return_edges`` is ``True``, also returns ``(m, 2)`` **adjacency_edges**
        with the sorted vertex pair for that shared edge (one row
        per adjacency pair, taken from the first matching edge row).

    Raises
    ------
    ValueError
        If ``edges_paired`` is given for an odd face count, where no pairing exists.

    Notes
    -----
    Duplicate-edge grouping uses
    [`group_int_rows`][ordito.grouping.group_int_rows] with
    ``length=2``, equivalent to [`trimesh.grouping.group_rows`][] with
    ``require_count=2``. An empty mesh yields shape ``(0, 2)``.

    See Also
    --------
    [`faces_to_edges`][ordito.edges.faces_to_edges]
    [`connected_component_labels_from_edges`][ordito.graph.connected_component_labels_from_edges]
    [`face_connected_component_labels`][ordito.adjacency.face_connected_component_labels]
    [`trimesh.graph.face_adjacency`][]

    Examples
    --------
    Two triangles sharing the edge ``(1, 2)`` give one row; on the closed cube every one of the 18
    edges joins two faces, so there are 18 rows:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    adjacency, shared_edges = od.adjacency.face_adjacency(faces, return_edges=True)
    print(adjacency.numpy().tolist(), shared_edges.numpy().tolist())  # [[0, 1]] [[1, 2]]
    vertices, faces = od.creation.box()
    print(od.adjacency.face_adjacency(faces).shape)  # (18, 2)
    ```
    """
    device = faces.device
    n_faces = faces.size // 3
    if n_faces == 0:
        empty_array = odt.empty_2d((0, 2), wp.int32, device=device)
        if return_edges:
            return empty_array, odt.empty_2d((0, 2), wp.int32, device=device)
        return empty_array

    if edges_paired and n_faces % 2 != 0:
        raise ValueError(f"edges_paired needs an even face count, got {n_faces} faces")
    # Edge ``e`` belongs to face ``e // 3``, so the owning faces need no ``edges_face`` table, no
    # gather through it, and no row sort — one kernel does the division and orders the pair. With
    # ``return_edges`` the same kernel writes each pair's shared edge too, straight off ``faces``,
    # so no edge table is built just to be gathered from. Unpaired, that kernel also compacts the
    # pairs off the sorted keys, so no intermediate group table is written.
    if edges_paired:
        # Every key then occurs exactly twice, so each run of the stable sort starts at an even
        # position and the run detection of [`group`][ordito.grouping.group] would emit sorted
        # slots ``2k, 2k + 1`` as row ``k``: the sort's permutation, read two to a row, is that
        # answer already.
        _, order, n = _sorted_face_edge_buffers(faces, n_vertices)
        n_pairs = n // 2
        edge_groups = _launch.view(order, 0, n).reshape((n_pairs, 2))
        kernel, dim, sources = kernel_adjacency.edge_pairs_to_face_pairs, n_pairs, [edge_groups]
    elif (bucketed := bucket_unique_edges(faces, n_vertices, exact=2)) is not None:
        n_pairs = bucketed.n_edges
        kernel, dim = kernel_adjacency.emit_bucketed_face_pairs, bucketed.buckets.size
        sources = [bucketed.ends, bucketed.buckets, bucketed.edges]
    else:
        order, inclusive, n_pairs = _sorted_pair_scan(faces, n_vertices)
        kernel, dim = kernel_adjacency.emit_sorted_face_pairs, inclusive.size
        sources = [inclusive, order]
    adjacency = odt.empty_2d((n_pairs, 2), wp.int32, device=device)
    adjacency_edges = odt.empty_2d((n_pairs, 2), wp.int32, device=device) if return_edges else None
    if n_pairs > 0:
        _launch.launch(
            kernel,
            dim=dim,
            inputs=[faces, None, *sources, adjacency, adjacency_edges],
            device=device,
        )
    if adjacency_edges is None:
        return odt.as_array2d(adjacency, wp.int32)
    return odt.as_array2d(adjacency, wp.int32), odt.as_array2d(adjacency_edges, wp.int32)


def require_paired_adjacency(
    face_adjacency: odt.Array2dInt32 | None, face_adjacency_edges: odt.Array2dInt32 | None
) -> None:
    """
    Raise unless a precomputed face-adjacency pair is either wholly given or wholly omitted.

    The contract behind every ``face_adjacency=`` / ``face_adjacency_edges=`` keyword in the
    package: the two tables are row-aligned halves of one answer and are useless apart, so a
    function that accepts them accepts both or neither. Public because the functions that take the
    pair live in three modules -- here, [`ordito.curvature`][ordito.curvature] and
    [`ordito.validation`][ordito.validation] -- and they must all reject the same call with the
    same message; a caller that validates its own arguments before dispatching between them can
    use it for that too.

    **Call it before an empty-mesh guard, not after.** A half-supplied pair is a caller bug
    whatever the mesh is, and the four wrappers that take the pair once disagreed about this, so
    the same wrong call raised or returned an empty answer depending on the input. The *derivation*
    goes the other way round -- below the guard -- because on an empty mesh
    [`face_adjacency`][ordito.adjacency.face_adjacency] would build two empty tables nothing reads.

    Parameters
    ----------
    face_adjacency
        ``(m, 2)`` candidate face pairs, or ``None``.
    face_adjacency_edges
        ``(m, 2)`` candidate shared-edge endpoints, or ``None``.

    Raises
    ------
    ValueError
        If exactly one of the two is given.
    RuntimeError
        If ``face_adjacency`` and ``face_adjacency_edges`` are not all on one device.

    See Also
    --------
    [`face_adjacency`][ordito.adjacency.face_adjacency]
        Produces the pair, with ``return_edges=True``.
    [`face_adjacency_unshared`][ordito.adjacency.face_adjacency_unshared]
    [`face_adjacency_projections`][ordito.adjacency.face_adjacency_projections]
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    adjacency, shared_edges = od.adjacency.face_adjacency(faces, return_edges=True)
    od.adjacency.require_paired_adjacency(adjacency, shared_edges)
    od.adjacency.require_paired_adjacency(None, None)
    try:
        od.adjacency.require_paired_adjacency(adjacency, None)
        rejected = False
    except ValueError:
        rejected = True
    print(rejected)  # True
    ```
    """
    require_same_device(face_adjacency=face_adjacency, face_adjacency_edges=face_adjacency_edges)
    if (face_adjacency is None) != (face_adjacency_edges is None):
        raise ValueError(
            "face_adjacency and face_adjacency_edges must both be provided or both omitted"
        )


def _sorted_pair_scan(
    faces: wp.array[wp.int32], n_vertices: int | None
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], int]:
    """
    Sort the ``3 * n_faces`` undirected halfedge keys and locate the runs of exactly two.

    Returns ``(order, inclusive, m)``: the sorting permutation's double-width buffer (sorted
    position ``i`` is halfedge ``order[i]``, which belongs to face ``order[i] // 3``), the in-place
    inclusive scan of the positions that start a run of exactly two equal keys -- one edge shared
    by exactly two faces, i.e. one adjacency pair, whose row is the scan's exclusive offset at its
    first position -- and the pair count ``m``, read back because it sizes the answer. The scan
    lives in the payload buffer's upper half, which the sort leaves free.

    The keys hash the edge rows over the vertex-index range (the caller's ``n_vertices``, or
    ``INDEX_RADIX_PAIR``); using ``n_faces`` as the base is wrong whenever the largest vertex
    index is >= n_faces. The partition is invariant to any sufficiently large base, and the keys
    come straight off ``faces`` in one launch, so the ``(3 * n_faces, 2)`` edge rows are never
    written or read back; hashing those rows would give byte-identical keys, hence identical pair
    order, for more work.
    """
    # Called where ``_common.bucket_unique_edges`` would not do, so neither would its buckets here.
    keys, order, n = _sorted_face_edge_buffers(faces, n_vertices, buckets=False)
    inclusive = _launch.view(order, n, 2 * n)
    _launch.launch(
        kernel_grouping.MARK_GROUP_STARTS[keys.dtype],
        dim=n,
        inputs=[keys, n, 2, inclusive],
        device=faces.device,
    )
    # The pair count sizes the output, so it has to come back to the host.
    return order, inclusive, scan_count(inclusive)


def vertex_face_adjacency(
    faces: wp.array[wp.int32], *, n_vertices: int | None = None
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Incidence CSR of the faces touching each vertex, as ``(vertex_faces, offsets)``.

    Row ``v`` is ``vertex_faces[offsets[v] : offsets[v + 1]]`` and lists every face that references
    vertex ``v``, once per reference. ``offsets`` has length ``n_vertices + 1``, so its last entry
    is the total ``3 * n_faces`` and no caller needs a sentinel appended. Values first and offsets
    second is the package's packed-buffer convention -- see
    [`array.pack_1d_arrays`][ordito.array.pack_1d_arrays], which states it.

    Built by counting sort rather than from halfedge twins, and that is a deliberate limitation
    rather than an omission: **each row is a set, not a rotation**. Ordering a row would require the
    halfedge structure, which does not exist at a vertex-non-manifold vertex — and the decimator and
    normal-flip guards that consume this must run on exactly such meshes. Use
    [`vertex_one_rings`][ordito.halfedge.vertex_one_rings] when the rotational order is what is
    wanted; it requires an edge-manifold mesh in exchange.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    n_vertices
        Number of vertices, i.e. the number of CSR rows. When ``None`` it is inferred from
        ``faces`` with [`array.index_bound`][ordito.array.index_bound], which costs one host
        readback; pass it when the caller already knows it. Rows for vertices no face references
        come out empty.

    Returns
    -------
    vertex_faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` face indices, grouped by vertex. Under
        [`is_deterministic`][ordito.config.is_deterministic] each row is in ascending face order,
        the same on every run; otherwise the order within a row is arbitrary.
    offsets : wp.array[wp.int32]
        ``(n_vertices + 1,)`` row offsets on ``faces.device``.

    See Also
    --------
    [`vertex_face_adjacency_from_counts`][ordito.adjacency.vertex_face_adjacency_from_counts]
        The same CSR from per-vertex corner counts the caller already holds.
    [`face_adjacency`][ordito.adjacency.face_adjacency]
    [`vertex_one_rings`][ordito.halfedge.vertex_one_rings]
    ``igl.vertex_triangle_adjacency``

    Examples
    --------
    Vertices 1 and 2 lie on the shared edge of two triangles, so they touch both faces:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    vertex_faces, offsets = od.adjacency.vertex_face_adjacency(faces, n_vertices=4)
    print(offsets.numpy().tolist())  # [0, 1, 3, 5, 6]
    print(sorted(vertex_faces.numpy()[offsets.numpy()[1] : offsets.numpy()[2]].tolist()))  # [0, 1]
    ```
    """
    device = faces.device
    n_faces = faces.size // 3
    row_count = od.array.index_bound(faces) if n_vertices is None else int(n_vertices)

    if n_faces == 0 or row_count == 0:
        # ``row_count == 0`` with faces present (reachable only via an explicit ``n_vertices=0``)
        # would otherwise hand back an unwritten ``3 * n_faces`` buffer of allocator garbage.
        return (
            _launch.zeros(3 * n_faces, dtype=wp.int32, device=device),
            _launch.zeros(row_count + 1, dtype=wp.int32, device=device),
        )

    deterministic = is_deterministic()
    if deterministic and not wp.get_device(device).is_cpu:
        # The rows and their offsets come off one stable sort of the face buffer: no corner counts
        # and no scan. Both share one allocation (a CSR pair is held and dropped together), written
        # whole by the emit.
        offsets, vertex_faces = _launch.carve(wp.int32, (row_count + 1, 3 * n_faces), device)
        _fill_sorted_vertex_faces(faces, row_count, vertex_faces, offsets)
        return vertex_faces, offsets
    # A flat face buffer *is* the corner -> vertex map, so one launch over all 3 * n_faces corners
    # gives each vertex its incident-face count. The counts are taken in the offsets' own buffer
    # and scanned there in place: behind the leading zero for the sorted fill, one slot further
    # on for the scatter, whose atomics advance each row's start to its end.
    lead = 1 if deterministic else 2
    # The rows share the offsets' allocation (a CSR pair is held and dropped together); only the
    # counts are zeroed, as the rows are written whole before they are read.
    buffer, vertex_faces = _launch.carve(wp.int32, (row_count + lead, 3 * n_faces), device)
    _launch.zero_(buffer)
    counts = _launch.view(buffer, lead, row_count + lead)
    _launch.launch(
        kernel_scatter.count_occurrences, dim=3 * n_faces, inputs=[faces, counts], device=device
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    offsets = _launch.view(buffer, 0, row_count + 1)
    if deterministic:
        _fill_sorted_vertex_faces(faces, row_count, vertex_faces)
    else:
        _launch.launch(
            kernel_adjacency.scatter_vertex_faces,
            dim=n_faces,
            inputs=[faces],
            outputs=[buffer, vertex_faces],
            device=device,
        )
    return vertex_faces, offsets


def vertex_face_adjacency_from_counts(
    faces: wp.array[wp.int32], counts: wp.array[wp.int32]
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency] from counts already taken.

    The second half of that function, for a caller whose own kernel visits every corner in a pass
    it makes anyway and counts each vertex's corners there: the corner histogram is the one launch
    this skips. ``counts`` is trusted, not checked: it must be exactly each vertex's number of
    corners in ``faces``.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer, every index in ``[0, n_vertices)``.
    counts
        ``(n_vertices,)`` ``int32`` number of corners of ``faces`` naming each vertex, on
        ``faces.device``. Not modified.

    Returns
    -------
    vertex_faces : wp.array[wp.int32]
        ``(3 * n_faces,)`` face indices grouped by vertex, ordered as in
        [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency].
    offsets : wp.array[wp.int32]
        ``(n_vertices + 1,)`` row offsets on ``faces.device``.

    Raises
    ------
    RuntimeError
        If ``faces`` and ``counts`` are not on one device.

    See Also
    --------
    [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency]
    [`ordito.graph.edges_to_neighbor_lists_from_counts`][ordito.graph.edges_to_neighbor_lists_from_counts]
        The same split for an edge list's neighbour lists.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    counts = wp.array([1, 2, 2, 1], dtype=wp.int32)
    vertex_faces, offsets = od.adjacency.vertex_face_adjacency_from_counts(faces, counts)
    print(offsets.numpy().tolist())  # [0, 1, 3, 5, 6]
    print(sorted(vertex_faces.numpy()[offsets.numpy()[1] : offsets.numpy()[2]].tolist()))  # [0, 1]
    ```
    """
    require_same_device(faces=faces, counts=counts)
    device = faces.device
    n_faces = faces.size // 3
    row_count = counts.size
    if n_faces == 0 or row_count == 0:
        return (
            _launch.zeros(3 * n_faces, dtype=wp.int32, device=device),
            _launch.zeros(row_count + 1, dtype=wp.int32, device=device),
        )
    deterministic = is_deterministic()
    if deterministic and not wp.get_device(device).is_cpu:
        # The sort gives the offsets as well, so the counts go unread.
        offsets, vertex_faces = _launch.carve(wp.int32, (row_count + 1, 3 * n_faces), device)
        _fill_sorted_vertex_faces(faces, row_count, vertex_faces, offsets)
        return vertex_faces, offsets
    # Deliberately NOT od.array.counts_to_offsets: that helper always reads the total back, and
    # this function never needs it (it is 3 * n_faces, known on the host). Converting for
    # symmetry would add a device synchronization where there is currently none. The rows share
    # the offsets' allocation (a CSR pair is held and dropped together).
    offsets, vertex_faces = _launch.carve(wp.int32, (row_count + 1, 3 * n_faces), device)
    if deterministic:
        _launch.zero_(_launch.view(offsets, 0, 1))
        _launch.array_scan(
            counts, out_array=_launch.view(offsets, 1, row_count + 1), inclusive=True
        )
        _fill_sorted_vertex_faces(faces, row_count, vertex_faces)
        return vertex_faces, offsets
    # Each row's start, scanned in behind entry 0, which the scatter writes: its claims advance the
    # starts to the rows' ends (``kernels/scatter.claim_row_slot``), so nothing is zeroed and the
    # counts are only read.
    _launch.array_scan(counts, out_array=_launch.view(offsets, 1, row_count + 1), inclusive=False)
    _launch.launch(
        kernel_adjacency.scatter_vertex_faces,
        dim=n_faces,
        inputs=[faces],
        outputs=[offsets, vertex_faces],
        device=device,
    )
    return vertex_faces, offsets


def _fill_sorted_vertex_faces(
    faces: wp.array[wp.int32],
    row_count: int,
    out_vertex_faces: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32] | None = None,
) -> None:
    """
    Fill the vertex-face rows in ascending face order, and on CUDA their offsets, from one sort.

    The stable sort of the face buffer lists each vertex's corners in ascending order, so its
    permutation's faces are the rows in ascending face order -- the same on every run, where the
    atomic scatter fills each row in the order its atomics commit -- and each row starts at the
    first sorted corner reaching its vertex. ``out_offsets`` is CUDA's: the CPU omits it, taking
    the offsets from the corner counts' scan, and fills the rows by a map
    (``kernels/adjacency.emit_sorted_vertex_faces`` says why).
    """
    sorted_vertices, corner_order = od.array.sort_and_argsort(
        faces, end_bit=_launch.key_bits(row_count)
    )
    if out_offsets is None:
        _launch.map(kernel_adjacency.corner_face, corner_order, out=out_vertex_faces)
        return
    _launch.launch(
        kernel_adjacency.emit_sorted_vertex_faces,
        dim=max(faces.size, out_offsets.size),
        inputs=[sorted_vertices, corner_order],
        outputs=[out_vertex_faces, out_offsets],
        device=faces.device,
    )


def face_adjacency_unshared(
    faces: wp.array[wp.int32],
    face_adjacency: odt.Array2dInt32 | None = None,
    face_adjacency_edges: odt.Array2dInt32 | None = None,
    *,
    n_vertices: int | None = None,
) -> odt.Array2dInt32:
    """
    Vertex on each adjacent face that is not on their shared edge.

    For each row of ``face_adjacency``, column 0 is the unshared vertex index on
    the first face and column 1 on the second face. When a face does not have
    exactly one vertex off the shared edge (degenerate case), that entry is ``-1``.

    The answer is defined by the **recorded shared edge** of each adjacency row, matching
    [`trimesh.graph.face_adjacency_unshared`][] exactly. This matters only for duplicate faces:
    two coincident triangles meet along all three of their edges, so they produce three adjacency
    rows and each one reports the corner off *its own* edge (``[[2, 2], [1, 1], [0, 0]]`` for two
    copies of ``(0, 1, 2)``). A cheaper "vertex of one face absent from the other" rule would
    return ``-1`` for all three, and would not be trimesh.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` buffer of triangle vertex indices, the same flat layout as
        [`face_adjacency`][ordito.adjacency.face_adjacency].
    face_adjacency
        ``(m, 2)`` face index pairs from
        [`face_adjacency`][ordito.adjacency.face_adjacency]. When
        ``None``, adjacency and shared edges are derived from ``faces`` directly and neither table
        is materialized.
    face_adjacency_edges
        ``(m, 2)`` sorted shared vertex pairs (as from
        [`face_adjacency`][ordito.adjacency.face_adjacency] with ``return_edges=True``), or
        ``None``. Must be supplied together with ``face_adjacency`` or omitted with it.
    n_vertices
        Optional vertex count used as the row-hashing radix, forwarded to
        [`face_adjacency`][ordito.adjacency.face_adjacency]. Ignored when the adjacency tables are
        supplied. It does not change the answer; see that function's note.

    Returns
    -------
    odt.Array2dInt32
        ``(m, 2)`` unshared vertex indices per face pair, on ``faces.device``. Row ``k`` gives
        vertex indices into
        ``faces`` for the corners not on ``face_adjacency_edges[k]``, or ``-1``
        when degenerate. Rows are in the same order
        [`face_adjacency`][ordito.adjacency.face_adjacency] returns for the same ``faces``, so the
        two line up row-for-row whether or not the tables were passed in.

    Raises
    ------
    ValueError
        If only one of ``face_adjacency`` and ``face_adjacency_edges`` is provided,
        or if their row counts differ.
    RuntimeError
        If ``faces``, ``face_adjacency`` and ``face_adjacency_edges`` are not all on one device.

    See Also
    --------
    [`face_adjacency`][ordito.adjacency.face_adjacency]
    [`trimesh.graph.face_adjacency_unshared`][]

    Examples
    --------
    The two triangles share the edge ``(1, 2)``; vertex 0 is off it on the first and vertex 3 on the
    second:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    print(od.adjacency.face_adjacency_unshared(faces).numpy().tolist())  # [[0, 3]]
    ```
    """
    require_same_device(
        faces=faces, face_adjacency=face_adjacency, face_adjacency_edges=face_adjacency_edges
    )
    # The derive branch below deliberately does *not* call face_adjacency, recovering both
    # owning faces and the shared edge from the sorted halfedge pairs instead. Only the pairing
    # rule is shared with the other wrappers that take this pair.
    require_paired_adjacency(face_adjacency, face_adjacency_edges)
    device = faces.device
    # Both branches end in one launch over ``m`` adjacency rows writing one ``(m, 2)`` buffer, so
    # the two differ only in the kernel and the table it reads. Resolving that first, and letting a
    # single ``m == 0`` return cover an empty mesh, an empty adjacency and an empty supplied table
    # alike, is what keeps the empty case to *one* allocation rather than building an empty
    # ``edge_groups`` only to size an empty output off it.
    if face_adjacency is None:
        m, dim, tables = 0, 0, ()
        if faces.size >= 3:
            order, inclusive, m = _sorted_pair_scan(faces, n_vertices)
            dim, tables = inclusive.size, (inclusive, order)
        kernel = kernel_adjacency.emit_sorted_unshared
    else:
        assert face_adjacency_edges is not None
        if face_adjacency.shape[0] != face_adjacency_edges.shape[0]:
            raise ValueError(
                "face_adjacency and face_adjacency_edges row counts must match, "
                f"got {face_adjacency.shape[0]} and {face_adjacency_edges.shape[0]}"
            )
        m = dim = int(face_adjacency.shape[0])
        kernel, tables = (
            kernel_adjacency.face_adjacency_unshared,
            (face_adjacency, face_adjacency_edges),
        )

    unshared = odt.empty_2d((m, 2), wp.int32, device=device)
    if m > 0:
        _launch.launch(kernel, dim=dim, inputs=[faces, *tables, unshared], device=device)
    return odt.as_array2d(unshared, wp.int32)


def face_adjacency_angles(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: odt.Array2dInt32 | None = None,
    face_normals: wp.array[wp.vec3] | None = None,
) -> wp.array[wp.float32]:
    """
    Unsigned angle in radians between each pair of adjacent faces.

    For each row of ``face_adjacency``, the angle is computed from the two
    corresponding face normals (unit vectors). Pair it with
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex] for the sign: that function
    reports which side of each shared edge the pair folds towards, which is exactly the sign this
    unsigned magnitude is missing.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (same layout as
        [`face_adjacency`][ordito.adjacency.face_adjacency]).
    face_adjacency
        ``(m, 2)`` face index pairs from
        [`face_adjacency`][ordito.adjacency.face_adjacency]. When
        ``None``, adjacency is computed from ``faces``.
    face_normals
        ``(n_faces,)`` unit face normals. When ``None``, normals
        are computed from ``vertices`` and ``faces`` via
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas].

    Returns
    -------
    wp.array[wp.float32]
        ``(m,)`` unsigned angles in radians on ``faces.device``, one per
        ``face_adjacency`` row. Empty when there are no faces or no adjacency pairs.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``face_adjacency`` and ``face_normals`` are not all on one
        device.

    See Also
    --------
    [`face_adjacency`][ordito.adjacency.face_adjacency]
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex]
        The sign this magnitude omits: convex or concave, per adjacency row.
    [`vector_angle`][ordito.points.vector_angle]
    [`trimesh.Trimesh.face_adjacency_angles`][]

    Examples
    --------
    Of the cube's 18 adjacent face pairs, the 6 split by a face diagonal are flat and the 12 across
    a side meet at a right angle:

    ```python
    import numpy as np

    import ordito as od

    vertices, faces = od.creation.box()
    angles = od.adjacency.face_adjacency_angles(vertices, faces)
    print(angles.shape)  # (18,)
    degrees = np.degrees(angles.numpy()).round(1)
    print(int((degrees == 90.0).sum()), int((degrees == 0.0).sum()))  # 12 6
    ```
    """
    require_same_device(
        vertices=vertices, faces=faces, face_adjacency=face_adjacency, face_normals=face_normals
    )
    device = faces.device
    n_faces = faces.size // 3
    if n_faces == 0:
        return _launch.empty(0, dtype=wp.float32, device=device)

    if face_adjacency is None:
        # The pairs come off the sorted halfedge keys, so no pair table is written; the normals
        # are read from ``face_normals`` or formed from the positions where they are read.
        if face_normals is None:
            kernel, table = kernel_adjacency.emit_sorted_angles, vertices
        else:
            kernel, table = kernel_adjacency.emit_sorted_normal_angles, face_normals
        return _sorted_pair_values(kernel, table, faces, vertices.size, wp.float32)

    m = int(face_adjacency.shape[0])
    if m == 0:
        return _launch.empty(0, dtype=wp.float32, device=device)

    out_angles = _launch.empty(m, dtype=wp.float32, device=device)
    if face_normals is None:
        # The pair's normals are formed where they are read, the values a normal table would hold.
        _launch.launch(
            kernel_adjacency.face_adjacency_angles_from_positions,
            dim=m,
            inputs=[vertices, faces, face_adjacency, out_angles],
            device=device,
        )
        return out_angles
    _launch.launch(
        kernel_adjacency.face_adjacency_angles,
        dim=m,
        inputs=[face_normals, face_adjacency, out_angles],
        device=device,
    )
    return out_angles


def face_adjacency_projections(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: odt.Array2dInt32 | None = None,
    face_adjacency_edges: odt.Array2dInt32 | None = None,
    face_adjacency_unshared: odt.Array2dInt32 | None = None,
    face_normals: wp.array[wp.vec3] | None = None,
) -> wp.array[wp.float32]:
    """
    Project each adjacent face pair's non-shared vertex onto the first face plane.

    For each row of ``face_adjacency``, the dot product is taken between the
    normal of face ``face_adjacency[k, 0]`` and the vector from one endpoint of
    the shared edge to the unshared vertex on ``face_adjacency[k, 1]``.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (same layout as
        [`face_adjacency`][ordito.adjacency.face_adjacency]).
    face_adjacency
        ``(m, 2)`` face index pairs from
        [`face_adjacency`][ordito.adjacency.face_adjacency]. When ``None``, adjacency and
        shared edges are computed from ``faces``.
    face_adjacency_edges
        ``(m, 2)`` sorted shared vertex pairs (as from
        [`face_adjacency`][ordito.adjacency.face_adjacency] with ``return_edges=True``), or
        ``None``. Must be supplied together with ``face_adjacency`` or omitted with it.
    face_adjacency_unshared
        ``(m, 2)`` unshared vertex indices per face pair from
        [`face_adjacency_unshared`][ordito.adjacency.face_adjacency_unshared]. When ``None``,
        computed from ``faces`` and the adjacency data.
    face_normals
        ``(n_faces,)`` unit face normals. When ``None``, normals
        are computed from ``vertices`` and ``faces`` via
        [`face_normals_and_areas`][ordito.triangles.face_normals_and_areas].

    Returns
    -------
    wp.array[wp.float32]
        ``(m,)`` projections on ``faces.device``, one per ``face_adjacency``
        row. Empty when there are no faces or no adjacency pairs. A row whose second face is
        degenerate (its
        [`face_adjacency_unshared`][ordito.adjacency.face_adjacency_unshared] entry is ``-1``)
        reads as ``+inf``, so it never registers as convex.

    Raises
    ------
    ValueError
        If only one of ``face_adjacency`` and ``face_adjacency_edges`` is provided, or if a
        supplied ``face_adjacency_unshared`` has a different row count from ``face_adjacency``.
    RuntimeError
        If ``vertices``, ``faces``, ``face_adjacency``, ``face_adjacency_edges``,
        ``face_adjacency_unshared`` and ``face_normals`` are not all on one device.

    See Also
    --------
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex]
    [`trimesh.Trimesh.face_adjacency_projections`][]

    Examples
    --------
    Folding the second triangle below the first face's plane gives a negative projection (a
    convex pair), folding it above a positive one:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    down = wp.array([*flat, [1.0, 1.0, -0.5]], dtype=wp.vec3)
    up = wp.array([*flat, [1.0, 1.0, 0.5]], dtype=wp.vec3)
    print(f"{od.adjacency.face_adjacency_projections(down, faces).numpy()[0]:.4f}")  # -0.5000
    print(f"{od.adjacency.face_adjacency_projections(up, faces).numpy()[0]:.4f}")  # 0.5000
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        face_adjacency=face_adjacency,
        face_adjacency_edges=face_adjacency_edges,
        face_adjacency_unshared=face_adjacency_unshared,
        face_normals=face_normals,
    )
    if _no_tables(face_adjacency, face_adjacency_edges, face_adjacency_unshared, face_normals):
        return _sorted_pair_values(
            kernel_adjacency.emit_sorted_projections,
            vertices,
            faces,
            vertices.size,
            wp.float32,
            wp.float32(0.0),
            after=(None,),
        )
    tables = _projection_tables(
        vertices, faces, face_adjacency, face_adjacency_edges, face_adjacency_unshared, face_normals
    )
    if tables is None:
        return _launch.empty(0, dtype=wp.float32, device=faces.device)
    out_projections = _launch.empty(int(tables[1].shape[0]), dtype=wp.float32, device=faces.device)
    _launch.launch(
        kernel_adjacency.face_adjacency_projections,
        dim=out_projections.size,
        inputs=[vertices, *tables, wp.float32(0.0), out_projections, None],
        device=faces.device,
    )
    return out_projections


def face_adjacency_convex(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: odt.Array2dInt32 | None = None,
    face_adjacency_edges: odt.Array2dInt32 | None = None,
    face_adjacency_unshared: odt.Array2dInt32 | None = None,
    face_normals: wp.array[wp.vec3] | None = None,
) -> wp.array[wp.bool]:
    """
    Whether each adjacent face pair is locally convex, one flag per adjacency row.

    A pair is locally convex when the unshared vertex of the second face,
    projected onto the plane of the first face, has a projection less than
    [`TOLERANCE_MERGE`][ordito.constants.TOLERANCE_MERGE].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (same layout as
        [`face_adjacency`][ordito.adjacency.face_adjacency]).
    face_adjacency
        ``(m, 2)`` face index pairs from
        [`face_adjacency`][ordito.adjacency.face_adjacency]. When ``None``, adjacency and
        shared edges are computed from ``faces``.
    face_adjacency_edges
        ``(m, 2)`` sorted shared vertex pairs, or ``None``. Must be supplied together with
        ``face_adjacency`` or omitted with it.
    face_adjacency_unshared
        ``(m, 2)`` unshared vertex indices per face pair, or ``None``.
    face_normals
        ``(n_faces,)`` unit face normals, or ``None``.

    Returns
    -------
    wp.array[wp.bool]
        ``(m,)`` mask on ``faces.device``, one per ``face_adjacency`` row. Empty when there are
        no faces or no adjacency pairs.

    Raises
    ------
    ValueError
        If only one of ``face_adjacency`` and ``face_adjacency_edges`` is provided, or if a
        supplied ``face_adjacency_unshared`` has a different row count from ``face_adjacency``.
    RuntimeError
        If ``vertices``, ``faces``, ``face_adjacency``, ``face_adjacency_edges``,
        ``face_adjacency_unshared`` and ``face_normals`` are not all on one device.

    See Also
    --------
    [`face_adjacency_projections`][ordito.adjacency.face_adjacency_projections]
    [`trimesh.Trimesh.face_adjacency_convex`][]

    Examples
    --------
    A pair folded below the first face's plane is convex; folded above it, concave:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    flat = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    down = wp.array([*flat, [1.0, 1.0, -0.5]], dtype=wp.vec3)
    up = wp.array([*flat, [1.0, 1.0, 0.5]], dtype=wp.vec3)
    print(od.adjacency.face_adjacency_convex(down, faces).numpy().tolist())  # [True]
    print(od.adjacency.face_adjacency_convex(up, faces).numpy().tolist())  # [False]
    vertices, faces = od.creation.box()
    print(bool(od.adjacency.face_adjacency_convex(vertices, faces).numpy().all()))  # True
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        face_adjacency=face_adjacency,
        face_adjacency_edges=face_adjacency_edges,
        face_adjacency_unshared=face_adjacency_unshared,
        face_normals=face_normals,
    )
    if _no_tables(face_adjacency, face_adjacency_edges, face_adjacency_unshared, face_normals):
        return _sorted_pair_values(
            kernel_adjacency.emit_sorted_projections,
            vertices,
            faces,
            vertices.size,
            wp.bool,
            TOLERANCE_MERGE_CONSTANT,
            None,
        )
    tables = _projection_tables(
        vertices, faces, face_adjacency, face_adjacency_edges, face_adjacency_unshared, face_normals
    )
    if tables is None:
        return _launch.empty(0, dtype=wp.bool, device=faces.device)
    # The projection and its threshold in one launch rather than the projections array plus a
    # ``wp.map`` comparison over it; the shared ``adjacency_projection`` keeps the two answers
    # row-for-row consistent.
    out_convex = _launch.empty(int(tables[1].shape[0]), dtype=wp.bool, device=faces.device)
    _launch.launch(
        kernel_adjacency.face_adjacency_projections,
        dim=out_convex.size,
        inputs=[vertices, *tables, TOLERANCE_MERGE_CONSTANT, None, out_convex],
        device=faces.device,
    )
    return out_convex


def _no_tables(*tables: object) -> bool:
    """Whether a projection caller supplied none of its optional per-row tables."""
    return all(table is None for table in tables)


def _sorted_pair_values(
    kernel: odt.Kernel,
    table: wp.array[Any],
    faces: wp.array[wp.int32],
    n_vertices: int,
    dtype: type,
    *params: object,
    after: tuple[object, ...] = (),
) -> wp.array[Any]:
    """
    One value per adjacency row, emitted straight off the sorted halfedge keys.

    The no-adjacency path of [`face_adjacency_angles`][ordito.adjacency.face_adjacency_angles],
    [`face_adjacency_projections`][ordito.adjacency.face_adjacency_projections] and
    [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex]: ``kernel`` is an
    ``emit_sorted_*`` kernel reading ``table`` (the vertex positions, or held face normals) and
    the pair's faces in the thread, so the adjacency, shared-edge and unshared tables are never
    written. ``params`` precede the output and ``after`` follows it (a kernel with two optional
    outputs takes ``None`` for the other). Rows align with
    [`face_adjacency`][ordito.adjacency.face_adjacency]'s, which sorts the same keys.
    ``n_vertices`` is the keys' radix.
    """
    device = faces.device
    if faces.size // 3 == 0:
        return _launch.empty(0, dtype=dtype, device=device)
    order, inclusive, m = _sorted_pair_scan(faces, n_vertices)
    out = _launch.empty(m, dtype=dtype, device=device)
    if m > 0:
        _launch.launch(
            kernel,
            dim=inclusive.size,
            inputs=[table, faces, inclusive, order, *params, out, *after],
            device=device,
        )
    return out


def _projection_tables(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: odt.Array2dInt32 | None,
    face_adjacency_edges: odt.Array2dInt32 | None,
    face_adjacency_unshared: odt.Array2dInt32 | None,
    face_normals: wp.array[wp.vec3] | None,
) -> tuple[wp.array[wp.vec3], odt.Array2dInt32, odt.Array2dInt32, odt.Array2dInt32] | None:
    """
    Resolve the four per-row tables a projection reads, or ``None`` when there is no row.

    The shared front of [`face_adjacency_projections`][ordito.adjacency.face_adjacency_projections]
    and [`face_adjacency_convex`][ordito.adjacency.face_adjacency_convex], which launch one kernel
    for different outputs over the same ``(face_normals, face_adjacency, face_adjacency_edges,
    face_adjacency_unshared)`` -- returned in that order, the kernel's own.

    The pairing check runs *before* the empty-mesh guard, so a caller who passed only one half of
    the pair is told about it whatever the mesh is, and the four wrappers that take this pair agree
    about that. The *resolve* stays below the guard, because on an empty mesh it would allocate two
    empty tables nothing reads.
    """
    require_paired_adjacency(face_adjacency, face_adjacency_edges)
    if faces.size // 3 == 0:
        return None
    if face_adjacency is None:
        # ``od.adjacency.`` rather than a bare call: the parameter shadows the module-level
        # ``face_adjacency`` it derives from.
        face_adjacency, face_adjacency_edges = od.adjacency.face_adjacency(
            faces, return_edges=True, n_vertices=vertices.size
        )
    assert face_adjacency_edges is not None
    m = int(face_adjacency.shape[0])
    if m == 0:
        return None

    if face_adjacency_unshared is None:
        face_adjacency_unshared = od.adjacency.face_adjacency_unshared(
            faces, face_adjacency=face_adjacency, face_adjacency_edges=face_adjacency_edges
        )
    elif int(face_adjacency_unshared.shape[0]) != m:
        # A caller-supplied table is otherwise trusted as-is; the kernel indexes it at every row up
        # to ``m``, so a shorter table is an out-of-bounds read rather than a wrong answer.
        raise ValueError(
            "face_adjacency_unshared row count must match face_adjacency, got "
            f"{face_adjacency_unshared.shape[0]} and {m}."
        )
    if face_normals is None:
        face_normals, _ = od.triangles.face_normals_and_areas(vertices, faces)
    return face_normals, face_adjacency, face_adjacency_edges, face_adjacency_unshared


def face_connected_component_labels(
    faces: wp.array[wp.int32],
    *,
    n_vertices: int | None = None,
    mates: wp.array[wp.int32] | None = None,
) -> wp.array[wp.int32]:
    """
    Connected-component label per face (face-adjacency graph).

    The labels are those
    [`connected_component_labels_from_edges`][ordito.graph.connected_component_labels_from_edges]
    gives over [`face_adjacency`][ordito.adjacency.face_adjacency] with
    ``node_count = n_faces`` -- each component named by its smallest face id -- and run through
    the same union-find, fed straight from
    [`halfedge_mates`][ordito.halfedge.halfedge_mates] instead of a compacted pair table.
    [`Trimesh.face_connected_component_labels`][ordito.mesh.Trimesh] calls the edge-list form
    directly when it already holds a cached adjacency.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (same as
        [`face_adjacency`][ordito.adjacency.face_adjacency]).
    n_vertices
        Optional exclusive bound on the vertex indices, forwarded to
        [`halfedge_mates`][ordito.halfedge.halfedge_mates], which pairs faster with it. It does
        not change the answer, and it is trusted, not checked: it must exceed every index.
    mates
        ``(3 * n_faces,)`` halfedge mate codes of ``faces``, from
        [`halfedge_mates`][ordito.halfedge.halfedge_mates], to spare building them here (and
        ``n_vertices`` is then unused). Not checked against ``faces`` beyond its length.
        [`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates] is the cached one to pass.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_faces,)`` component labels on ``faces.device``.

    Raises
    ------
    ValueError
        If ``mates`` is given and its length is not ``3 * n_faces``.
    RuntimeError
        If ``faces`` and ``mates`` are not on one device.

    See Also
    --------
    [`connected_component_labels`][ordito.graph.connected_component_labels]
    [`connected_component_labels_from_edges`][ordito.graph.connected_component_labels_from_edges]
    [`face_adjacency`][ordito.adjacency.face_adjacency]

    Examples
    --------
    The first two triangles share an edge and the third stands alone; each component is named by its
    smallest face index:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3, 4, 5, 6], dtype=wp.int32)
    print(od.adjacency.face_connected_component_labels(faces).numpy().tolist())  # [0, 0, 2]
    ```
    """
    require_same_device(faces=faces, mates=mates)
    n_faces = faces.size // 3
    if mates is not None and mates.size != 3 * n_faces:
        raise ValueError(
            f"mates must have one entry per halfedge, got {mates.size} for {n_faces} faces"
        )
    if n_faces == 0:
        return _launch.empty(0, dtype=wp.int32, device=faces.device)
    device = faces.device
    parents = _face_component_forest(faces, n_vertices, mates)
    labels = _launch.empty(n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_connected_components.ecl_flatten,
        dim=n_faces,
        inputs=[parents, labels, None],
        device=device,
    )
    return labels


def _face_component_forest(
    faces: wp.array[wp.int32], n_vertices: int | None, mates: wp.array[wp.int32] | None
) -> wp.array[wp.int32]:
    """
    [`face_connected_component_labels`][ordito.adjacency.face_connected_component_labels]' forest.

    The ``(n_faces,)`` union-find parents before the flatten, for a caller whose own flatten pass
    does more with each label than store it. ``n_faces`` must be positive; ``mates`` is trusted.
    """
    # The adjacency pairs straight off the halfedge mates, one union-find edge per halfedge (a
    # self-loop where no pair starts), formed inside the pre-hook and hook kernels: no compacted
    # table, no host read of its length, and no per-halfedge edge table written only to be read
    # back twice. The labels are each component's smallest face id whatever edges are hooked.
    device = faces.device
    n_faces = faces.size // 3
    spare: wp.array[wp.int32] | None = None
    if mates is None:
        # Where the pairing sorts, the mates are formed into the sort payload's free upper half
        # and the forest takes the keys' free upper half as scratch, so neither is an allocation
        # of its own; the mates then hold the sort's buffer alive. Where it buckets, the mates are
        # allocated and so is the forest.
        sorted_pairing = od.halfedge._sorted_pairing(faces, n_vertices)  # pyright: ignore[reportPrivateUsage]
        if sorted_pairing is None:
            mates = od.halfedge.halfedge_mates(faces, n_vertices)
        else:
            keys, order = sorted_pairing
            n_halfedges = 3 * n_faces
            mates = _launch.view(order, n_halfedges, 2 * n_halfedges)
            _launch.launch(
                kernel_halfedge.sorted_halfedge_mates,
                dim=n_halfedges,
                inputs=[
                    _launch.view(keys, 0, n_halfedges),
                    _launch.view(order, 0, n_halfedges),
                    mates,
                ],
                device=device,
            )
            spare = _launch.view_as(_launch.view(keys, n_halfedges, 2 * n_halfedges), wp.int32)
    n = mates.size
    if spare is not None:
        parents = _launch.view(spare, 0, n_faces)
    else:
        parents = _launch.empty(n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_adjacency.mate_pair_prehook, dim=n_faces, inputs=[mates, parents], device=device
    )
    if n_faces >= kernel_connected_components.ECL_COMPRESS_FROM:
        _launch.launch(
            kernel_connected_components.ecl_compress, dim=n_faces, inputs=[parents], device=device
        )
    _launch.launch(kernel_adjacency.mate_pair_hook, dim=n, inputs=[mates, parents], device=device)
    return parents


def sorted_face_edge_keys(
    faces: wp.array[wp.int32], *, n_vertices: int | None = None
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32]]:
    """
    Every halfedge's undirected edge key, sorted, and the permutation that sorted them.

    Halfedge ``3f + k`` is corner ``k`` of face ``f``, the
    [`faces_to_edges`][ordito.edges.faces_to_edges] row order, and its key packs the sorted
    endpoint pair ``(lo, hi)`` as ``lo + hi * radix`` -- the key
    [`hash_indices_rows`][ordito.grouping.hash_indices_rows] gives those rows. The sort is stable,
    so equal keys keep halfedge order: an edge's halfedges are one run, the pairs
    [`face_adjacency`][ordito.adjacency.face_adjacency] groups are its runs of exactly two, and
    ``order[i] // 3`` is the face owning sorted position ``i``.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    n_vertices
        Optional exclusive bound on the vertex indices, used as the packing radix. It lets the sort
        order only the low bits the keys can occupy, which is cheaper; without it the keys pack
        against [`constants.INDEX_RADIX_PAIR`][ordito.constants.INDEX_RADIX_PAIR], which orders
        them identically and needs no bound. It is trusted, not checked.

    Returns
    -------
    sorted_keys : wp.array[wp.uint64]
        ``(3 * n_faces,)`` ascending keys.
    order : wp.array[wp.int32]
        ``(3 * n_faces,)`` halfedge index of each sorted key.

    Raises
    ------
    ValueError
        If ``n_vertices`` is not positive.

    Examples
    --------
    With ``n_vertices=4`` an edge ``(lo, hi)`` packs as ``lo + 4 * hi``; the two halfedges of the
    shared edge ``(1, 2)`` (halfedges 1 and 3) sort next to each other:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    sorted_keys, order = od.adjacency.sorted_face_edge_keys(faces, n_vertices=4)
    print(sorted_keys.numpy().tolist())  # [4, 8, 9, 9, 13, 14]
    print(order.numpy().tolist())  # [0, 2, 1, 3, 4, 5]
    ```
    """
    keys, order, n = _sorted_face_edge_buffers(faces, n_vertices)
    return _launch.view(keys, 0, n), _launch.view(order, 0, n)


def _sorted_face_edge_buffers(
    faces: wp.array[wp.int32], n_vertices: int | None, *, buckets: bool = True
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32], int]:
    """
    Untrimmed sorted edge keys and permutation, as ``(keys, order, n)``.

    [`sorted_face_edge_keys`][ordito.adjacency.sorted_face_edge_keys]' sort, returning its two
    ``2 * n`` buffers, sorted in their leading halves. The upper halves are free scratch once
    the sort has run, which the internal callers borrow for a scan or a union-find forest instead
    of allocating one.
    ``buckets=False`` is a caller ``_common.bucket_unique_edges`` has already turned away.
    """
    device = faces.device
    n = faces.size // 3 * 3
    # Any base above every index packs a sorted pair injectively and in lexicographic order, so the
    # radix sort orders the keys -- and ``group`` emits the pairs -- identically whichever base is
    # used. ``INDEX_RADIX_PAIR`` exceeds every ``int32`` reinterpreted as ``uint32``, which is what
    # ``pack_edge_key`` packs, so no reduction has to find the bound and no host readback
    # serialises the call.
    if n_vertices is None:
        radix = INDEX_RADIX_PAIR
    elif n_vertices <= 0:
        raise ValueError(f"n_vertices must be positive, got {n_vertices}")
    else:
        radix = n_vertices
    # The keys and the identity payload are written straight into the leading halves of the radix
    # sort's double-width buffers in one launch, so no staging copy of every halfedge key is made
    # and the scratch halves are never filled; a known radix bounds the sorted bits.
    keys, order = _launch.sort_buffers(n, wp.uint64, device)
    if n == 0:
        return keys, order, 0
    if buckets and bucket_sorted_edge_keys(faces, n_vertices, keys, order):
        return keys, order, n
    _launch.launch(
        kernel_adjacency.face_edge_keys_and_order,
        dim=n // 3,
        inputs=[faces, wp.uint64(radix), keys, order],
        device=device,
    )
    _launch.radix_sort_pairs(keys, order, count=n, end_bit=_launch.key_bits(radix * radix))
    return keys, order, n
