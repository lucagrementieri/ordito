"""Face-subset extraction and vertex-selection morphology."""

from __future__ import annotations

from typing import Literal, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    component_forest,
    read_array,
    read_scalar,
    read_values,
    require_same_device,
    scan_count,
)
from ordito.constants import INDEX_RADIX_PAIR
from ordito.grouping import _sorted_run_ranks  # pyright: ignore[reportPrivateUsage]
from ordito.halfedge import halfedge_twins, require_matching_twins
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import selection as kernel_selection
from ordito.kernels.algorithms import connected_components as kernel_connected_components


def region_boundary_edges(
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    n_vertices: int | None = None,
    *,
    oriented: bool = False,
    mates: wp.array[wp.int32] | None = None,
) -> odt.Array2dInt32:
    """
    Interior edges on the boundary of a face region.

    Returns the edges that have exactly two incident faces, exactly one of which is in
    ``face_mask`` — i.e. the interior seam separating the region from the rest of the mesh (mesh
    boundary edges, with a single incident face, are excluded).

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    face_mask
        ``(n_faces,)`` region mask.
    n_vertices
        Optional exclusive bound on the vertex indices, forwarded to
        [`halfedge_mates`][ordito.halfedge.halfedge_mates], which pairs faster with it. It does
        not change the answer, and it is trusted, not checked: it must exceed every index.
    oriented
        Return each row as the **directed** pair belonging to its region face, instead of the
        ascending pair. That puts the region on the left of the contour, which is the orientation
        [`faces_left_of_contour`][ordito.selection.faces_left_of_contour] reads — the two are
        inverse and round-trip exactly. The default ascending form carries no orientation at all,
        so feeding it to that function seeds *both* sides and returns the whole mesh.
    mates
        ``(3 * n_faces,)`` [`halfedge_mates`][ordito.halfedge.halfedge_mates] of ``faces`` when the
        caller holds them ([`Trimesh.halfedge_mates`][ordito.mesh.Trimesh.halfedge_mates]), to spare
        the pairing sort. Trusted, not checked.

    Returns
    -------
    odt.Array2dInt32
        ``(k, 2)`` vertex pairs, ``k`` the seam edge count, on ``faces.device``, sorted ascending
        per row unless ``oriented``. The rows come in ascending index of each seam edge's lower
        halfedge (face by face).

    Raises
    ------
    ValueError
        If ``face_mask`` does not have one entry per face.
    RuntimeError
        If ``faces``, ``face_mask`` and ``mates`` are not all on one device.

    See Also
    --------
    [`faces_left_of_contour`][ordito.selection.faces_left_of_contour]
        The inverse: turns this seam back into the region it bounds, given ``oriented=True``.
    [`expand_vertex_mask`][ordito.selection.expand_vertex_mask]

    Examples
    --------
    One side of a cube (two triangles) is bounded by a seam of four edges; its shared diagonal is
    interior to the region and is not part of the seam:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _areas = od.triangles.face_normals_and_areas(vertices, faces)
    side = wp.array(normals.numpy()[:, 0] < -0.5, dtype=wp.bool)  # the two faces facing -x
    seam = od.selection.region_boundary_edges(faces, side)
    print(seam.shape)  # (4, 2)
    ```
    """
    require_same_device(faces=faces, face_mask=face_mask, mates=mates)
    device = faces.device
    n_faces = faces.size // 3
    if face_mask.size != n_faces:
        raise ValueError(
            f"face_mask must have one entry per face, got {face_mask.size} for {n_faces}"
        )
    if n_faces == 0:
        return odt.empty_2d((0, 2), wp.int32, device=device)
    # The halfedge mates flag a seam edge on its lower halfedge (an edge of exactly two halfedges
    # whose faces straddle the region), a bit a halfedge ranked in halfedge order: no unique-edge
    # table, no sort past the pairing's, and one readback, of the seam size.
    n = 3 * n_faces
    if mates is None:
        mates = od.halfedge.halfedge_mates(faces, n_vertices)
    n_words = (n + 31) // 32
    # The bits, then their words' populations, which the flagging launch adds and the scan ranks.
    buffer = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
    words = _launch.view_as(_launch.view(buffer, 0, n_words), wp.uint32)
    word_ranks = _launch.view(buffer, n_words, 2 * n_words)
    _launch.launch(
        kernel_selection.mark_region_seam,
        dim=n,
        inputs=[mates, face_mask, words, word_ranks],
        device=device,
    )
    # Sizes the output: the one host readback.
    n_seam = scan_count(word_ranks)
    out_edges = odt.empty_2d((n_seam, 2), wp.int32, device=device)
    if n_seam > 0:
        dim, by_rank = _launch.set_bit_launch(n, n_seam, device)
        _launch.launch(
            kernel_selection.emit_region_seam,
            dim=dim,
            inputs=[words, word_ranks, by_rank, mates, faces, face_mask, oriented, out_edges],
            device=device,
        )
    return out_edges


def faces_left_of_contour(
    faces: wp.array[wp.int32],
    contour_edges: odt.Array2dInt32,
    *,
    n_vertices: int | None = None,
    twins: wp.array[wp.int32] | None = None,
) -> wp.array[wp.bool]:
    """
    Flood-fill the faces on the left of a directed contour of mesh edges.

    The dual of [`region_boundary_edges`][ordito.selection.region_boundary_edges]: that one turns a
    face region into the seam around it, this one turns a seam back into a region. Which of the two
    sides comes back is decided **only** by the contour's direction: the seeds are the faces that
    own the halfedges ``a -> b``, and a face's corners run counter-clockwise, so reversing the rows
    returns the complement. Nothing else about the contour matters, and a closed contour on a closed
    mesh therefore partitions it exactly.

    The fill is a connected-component labelling of the face-adjacency graph with the contour's dual
    edges removed, so a contour that does *not* separate the mesh returns everything reachable --
    which is the whole surface. That is the honest answer rather than a failure, but it means the
    result is worth checking against the input's face count when the contour is meant to close.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    contour_edges
        ``(k, 2)`` **directed** vertex pairs, each an edge of the mesh. Consecutive rows need not
        be connected: the fill only cares about which edges are blocked and which halfedges seed
        it, so several disjoint contours can be passed at once. A row that is not a
        mesh edge blocks nothing and seeds nothing.
    n_vertices
        Optional total vertex count, forwarded to
        [`halfedge_twins`][ordito.halfedge.halfedge_twins] as its key radix when ``twins`` is
        built here. Never inferred: every key this function packs itself uses
        [`constants.INDEX_RADIX_PAIR`][ordito.constants.INDEX_RADIX_PAIR], which needs no bound.
    twins
        ``(3 * n_faces,)`` precomputed [`halfedge_twins`][ordito.halfedge.halfedge_twins], or
        ``None``. Building it is the single largest cost here, so pass it when several contours are
        filled on one mesh.

    Returns
    -------
    wp.array[wp.bool]
        ``(n_faces,)`` mask, ``True`` for the faces on the left of the contour, on
        ``faces.device``. All-``False`` only when no contour row is a mesh edge whose left face
        exists.

    Raises
    ------
    TypeError
        If ``contour_edges`` is not a rank-2 ``wp.int32`` array.
    ValueError
        If ``contour_edges`` does not have two columns, or if ``twins`` is given and is not a
        twin table for ``faces``
        ([`require_matching_twins`][ordito.halfedge.require_matching_twins] states what that
        means, and checking it costs one launch and one readback).
    RuntimeError
        If ``faces``, ``contour_edges`` and ``twins`` are not all on one device.

    See Also
    --------
    [`region_boundary_edges`][ordito.selection.region_boundary_edges]
        The dual: the seam around a region, which this turns back into a region.
    [`cut_along_edges`][ordito.seams.cut_along_edges]
        Splits the mesh along the same kind of edge set instead of labelling its sides.
    [`submesh_from_face_mask`][ordito.selection.submesh_from_face_mask]
        Turns the returned mask into a mesh.

    Examples
    --------
    The oriented seam of a region floods back to exactly that region; reversing the seam selects the
    complement:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _areas = od.triangles.face_normals_and_areas(vertices, faces)
    side = wp.array(normals.numpy()[:, 0] < -0.5, dtype=wp.bool)  # the two faces facing -x
    seam = od.selection.region_boundary_edges(faces, side, oriented=True)
    left = od.selection.faces_left_of_contour(faces, seam)
    print(np.array_equal(left.numpy(), side.numpy()))  # True
    reversed_seam = wp.array(seam.numpy()[:, ::-1].copy(), dtype=wp.int32)
    right = od.selection.faces_left_of_contour(faces, reversed_seam)
    print(int(right.numpy().sum()))  # 10
    ```
    """
    require_same_device(faces=faces, contour_edges=contour_edges, twins=twins)
    require_matching_twins(faces, twins)
    odt.ensure_edge_pairs(contour_edges, "contour_edges")
    device = faces.device
    n_faces = faces.size // 3
    n_contour = int(contour_edges.shape[0])
    if n_faces == 0 or n_contour == 0:
        return _launch.zeros(n_faces, dtype=wp.bool, device=device)
    if twins is None:
        twins = halfedge_twins(faces, n_vertices=n_vertices)
    # The directed keys pack against the pair radix, which needs no vertex bound and cannot alias a
    # contour row whose index is past the mesh onto a real edge.
    base = wp.uint64(INDEX_RADIX_PAIR)

    # Directed contour keys, sorted, and small: the kernels probe this once or twice per halfedge,
    # so a `k`-entry binary search replaces sorting a key per halfedge to look 320 of them up. The
    # keys are packed straight into the sort's double-width buffer; the payload is never read.
    # Both share one allocation with the fill's union-find parents and labels, all dying here.
    contour_keys, payload, parents, labels = _launch.carve_typed(
        (
            (wp.uint64, 2 * n_contour),
            (wp.int32, 2 * n_contour),
            (wp.int32, n_faces),
            (wp.int32, n_faces),
        ),
        device,
    )
    _launch.launch(
        kernel_grouping.pack_directed_index_keys,
        dim=n_contour,
        inputs=[contour_edges, base, contour_keys],
        device=device,
    )
    _launch.radix_sort_pairs(contour_keys, payload, count=n_contour)
    contour_keys = odt.as_dense(contour_keys[:n_contour])

    # The fill is a union-find over the face-adjacency graph with the contour's dual edges removed,
    # formed across ``twins`` in the thread rather than listed: a pre-hook (with the seeding), a
    # hook, and a flatten that also flags each seeded root.
    n_halfedges = 3 * n_faces
    seeds = _launch.empty(n_faces, dtype=wp.bool, device=device)
    # Each face's open halfedges ride in ``labels`` until the flatten writes it.
    _launch.launch(
        kernel_selection.seed_and_prehook_dual,
        dim=n_faces,
        inputs=[faces, twins, contour_keys, base],
        outputs=[parents, seeds, labels],
        device=device,
    )
    if n_faces >= kernel_connected_components.ECL_COMPRESS_FROM:
        _launch.launch(
            kernel_connected_components.ecl_compress, dim=n_faces, inputs=[parents], device=device
        )
    _launch.launch(
        kernel_selection.hook_dual, dim=n_halfedges, inputs=[twins, labels, parents], device=device
    )
    # The root flags overwrite ``seeds``: only a seeded component's root is ever written, and to
    # ``True``, so a thread reading a written entry is that root reading its own component's
    # answer, and every entry the gather below reads -- a root's -- ends ``True`` exactly when its
    # component holds a seed. The labels cannot overwrite ``parents`` the same way: another
    # thread's path halving may write a stale ancestor over a label already stored.
    _launch.launch(
        kernel_selection.label_flagged_components,
        dim=n_faces,
        inputs=[parents, seeds, True, labels, seeds],
        device=device,
    )
    # A label names a representative face, so the per-face answer is a gather of the per-label flag,
    # and it writes every entry.
    left = _launch.empty(n_faces, dtype=wp.bool, device=device)
    _launch.copy(left, seeds[labels])
    return left


def exclude_fully_selected_components(
    faces: wp.array[wp.int32],
    mask: wp.array[wp.bool],
    n_vertices: int,
    unique_edges: odt.Array2dInt32 | None = None,
) -> wp.array[wp.bool]:
    """
    Drop selected vertices whose entire connected component is selected.

    A vertex-connected component that is wholly inside ``mask`` would make a region-smoothing
    Dirichlet system singular (no fixed anchor), so those components are removed from the
    selection; components with at least one unselected vertex are kept intact.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    mask
        ``(n_vertices,)`` selection.
    n_vertices
        Vertex count (component labels span ``0 .. n_vertices - 1``).
    unique_edges
        ``(m, 2)`` precomputed edges to label the components over; the faces' own
        edges when ``None``, which give the same components.

    Returns
    -------
    wp.array[wp.bool]
        ``(n_vertices,)`` selection with fully-selected components removed, on ``mask.device``.

    Raises
    ------
    ValueError
        If ``mask`` does not have one entry per vertex.
    RuntimeError
        If ``faces``, ``mask`` and ``unique_edges`` are not all on one device.

    Examples
    --------
    Two separate triangles: the first is selected whole and is dropped, the second keeps its one
    selected vertex:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 3, 4, 5], dtype=wp.int32)
    mask = wp.array([True, True, True, True, False, False], dtype=wp.bool)
    kept = od.selection.exclude_fully_selected_components(faces, mask, 6)
    print(np.flatnonzero(kept.numpy()).tolist())  # [3]
    ```
    """
    require_same_device(faces=faces, mask=mask, unique_edges=unique_edges)
    if mask.size != n_vertices:
        raise ValueError(
            f"mask must have one entry per vertex, got {mask.size} for n_vertices={n_vertices}"
        )
    device = mask.device
    if n_vertices == 0:
        return _launch.clone(mask)
    # A union-find labels every component by its smallest vertex whatever the order and
    # multiplicity of the unions, so the faces' own edges, formed in the thread, give the identical
    # labels without an edge table. The endpoints are the face buffer's indices, which this
    # function trusts to be below ``n_vertices`` as the rest of its caller's pipeline does. The
    # forest and the labels its flatten writes share one allocation (``_common.component_forest``).
    if unique_edges is None:
        parents, labels = component_forest(
            kernel_connected_components.ecl_init_parent_faces,
            kernel_connected_components.ecl_hook_faces,
            [faces],
            faces.size // 3,
            n_vertices,
            device,
        )
    else:
        parents, labels = component_forest(
            kernel_connected_components.ecl_init_parent_edges,
            kernel_connected_components.ecl_hook_edges,
            [unique_edges],
            int(unique_edges.shape[0]),
            n_vertices,
            device,
        )
    # One flatten that also flags each component holding an unselected vertex -- one that is not
    # fully selected, and so keeps its selection.
    keep = _launch.zeros(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_selection.label_flagged_components,
        dim=n_vertices,
        inputs=[parents, mask, False, labels, keep],
        device=device,
    )
    out = _launch.empty(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_selection.keep_selected_by_component,
        dim=n_vertices,
        inputs=[mask, labels, keep, out],
        device=device,
    )
    return out


def fill_face_mask_holes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mask: wp.array[wp.bool],
    *,
    keep_largest: bool = False,
) -> wp.array[wp.bool]:
    """
    Add to a face selection every unselected region it encloses.

    The unselected faces split into *regions*: sets of faces connected across shared edges (an
    edge shared by three or more faces connects them all). A region is part of the *outside* of
    the selection, and stays unselected, when

    - on a mesh component with a rim (a boundary edge), it reaches the rim along an edge;
    - on a closed mesh component, it is the component's largest unselected region by area, the
      one holding the smallest face index on a tie.

    Every other region is a hole and is selected. The rules are decided per mesh component, so a
    mesh mixing closed and open parts gets each part's rule. A region touching the rim only at a
    vertex is enclosed. A face that repeats a corner spans no edge there: it neither connects
    regions nor counts as rim.

    The result is closed under the operation: filling it again changes nothing. It fills holes;
    it does not cut handles, so on a surface of higher genus a selected region can stay other
    than a disk, and a hole of the mesh itself (a rim loop inside the selection) is not a region
    and stays.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions, which give the region areas.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    mask
        ``(n_faces,)`` face selection.
    keep_largest
        Keep only the largest selected region of the filled selection by area (the one holding
        the smallest face index on a tie), so the result is one connected patch with no holes.
        Removing the other regions opens no new hole, since each of them borders only the
        outside. An empty selection stays empty.

    Returns
    -------
    wp.array[wp.bool]
        ``(n_faces,)`` filled selection, a superset of ``mask`` unless ``keep_largest`` drops
        regions.

    Raises
    ------
    ValueError
        If ``mask`` does not have one entry per face.
    RuntimeError
        If ``vertices``, ``faces`` and ``mask`` are not all on one device.

    Notes
    -----
    On a closed surface every unselected region is enclosed by the selection in some sense, so
    one of them has to be called the outside, and the largest is the convention. A selection on
    a closed surface with a single unselected region is therefore already filled, however small
    that region is.

    Examples
    --------
    A band of faces around a sphere leaves two unselected caps. The sphere is closed, so the
    larger cap is the outside and the smaller one is filled:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.uv_sphere(count=(16, 16))
    centroids = od.triangles.face_centroids(vertices, faces).numpy()
    band_np = np.abs(centroids[:, 2] - 0.3) < 0.1
    filled = od.selection.fill_face_mask_holes(vertices, faces, wp.array(band_np))
    above_np = centroids[:, 2] > 0.3
    print(bool(np.all(filled.numpy() == (band_np | above_np))))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mask=mask)
    n_faces = faces.size // 3
    if mask.size != n_faces:
        raise ValueError(f"mask must have one entry per face, got {mask.size} for {n_faces} faces")
    device = mask.device
    if n_faces == 0:
        return _launch.clone(mask)
    mates = od.halfedge.halfedge_mates(faces, vertices.size)
    # The labels, each component's smallest face, of the mesh's components and of its regions (the
    # components left when the adjacency is cut where ``mask`` changes), and flags, read at a
    # label, of the components and regions holding a rim halfedge.
    mesh_parents, region_parents, mesh_labels, region_labels = _launch.carve(
        wp.int32, [n_faces] * 4, device
    )
    mesh_rim, region_rim = _launch.carve(wp.bool, [n_faces, n_faces], device, zeroed=True)
    _launch.launch(
        kernel_selection.prehook_mesh_regions,
        dim=n_faces,
        inputs=[faces, mates, mask],
        outputs=[mesh_parents, region_parents],
        device=device,
    )
    if n_faces >= kernel_connected_components.ECL_COMPRESS_FROM:
        _launch.launch(
            kernel_selection.compress_mesh_regions,
            dim=n_faces,
            inputs=[mesh_parents, region_parents],
            device=device,
        )
    _launch.launch(
        kernel_selection.hook_mesh_regions,
        dim=3 * n_faces,
        inputs=[faces, mates, mask, mesh_parents, region_parents],
        device=device,
    )
    _launch.launch(
        kernel_selection.flatten_mesh_regions,
        dim=n_faces,
        inputs=[faces, mates, mesh_parents, region_parents],
        outputs=[mesh_labels, region_labels, mesh_rim, region_rim],
        device=device,
    )
    areas, sums = _region_areas(vertices, faces, region_labels)
    # Each closed mesh component's outside, in the slot of its label; ``-1`` is below every rank.
    best = _launch.full(n_faces, -1, dtype=wp.int64, device=device)
    _launch.launch(
        kernel_selection.rank_enclosing_regions,
        dim=n_faces,
        inputs=[mask, mesh_labels, region_labels, mesh_rim, areas, sums],
        outputs=[best],
        device=device,
    )
    filled = _launch.empty(n_faces, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_selection.fill_enclosed_regions,
        dim=n_faces,
        inputs=[mask, mesh_labels, region_labels, mesh_rim, region_rim, areas, sums, best],
        outputs=[filled],
        device=device,
    )
    if not keep_largest:
        return filled
    # The filled selection's own regions: its holes are gone, so its selected regions are the
    # patches to choose from. They are unions of the first pass's regions, hooked onto its labels
    # in place and flattened into the mesh labels, which nothing reads after the fill (not in
    # place: ``ecl_flatten``).
    _launch.launch(
        kernel_selection.hook_filled_regions,
        dim=3 * n_faces,
        inputs=[faces, mates, filled, region_labels],
        device=device,
    )
    _launch.launch(
        kernel_connected_components.ecl_flatten,
        dim=n_faces,
        inputs=[region_labels],
        outputs=[mesh_labels, None],
        device=device,
    )
    region_labels = mesh_labels
    areas, sums = _region_areas(vertices, faces, region_labels)
    best = _launch.full(1, -1, dtype=wp.int64, device=device)
    _launch.launch(
        kernel_selection.rank_selected_regions,
        dim=n_faces,
        inputs=[filled, region_labels, areas, sums],
        outputs=[best],
        device=device,
    )
    largest = _launch.empty(n_faces, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_selection.keep_best_region,
        dim=n_faces,
        inputs=[filled, region_labels, areas, sums, best],
        outputs=[largest],
        device=device,
    )
    return largest


def _region_areas(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], region_labels: wp.array[wp.int32]
) -> tuple[wp.array[wp.float32] | None, object]:
    """
    Each region's summed face area, slot per label, and the pass a consumer reads it through.

    ``(out, launch_pass)`` of a fused ``_launch.group_sums``, read by
    ``kernels/reduce.read_group_sum``: one ``float32`` atomic scatter with
    [`is_deterministic`][ordito.config.is_deterministic] off, an exact fixed-point sum with it on,
    so the choice of the largest region repeats bit for bit.
    """
    n_faces = faces.size // 3
    # A region can hold every face, so ``n_faces`` terms bound any one sum.
    sums = _launch.group_sums(n_faces, wp.float32, n_faces, faces.device, fused=True)
    _launch.launch_group_sums(
        kernel_selection.scatter_region_areas,
        dim=n_faces,
        inputs=[vertices, faces, region_labels],
        sums=sums,
        device=faces.device,
    )
    return sums.out, sums.launch_pass


@overload
def submesh_from_face_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_indices: wp.array[wp.int32],
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def submesh_from_face_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_indices: wp.array[wp.int32],
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def submesh_from_face_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_indices: wp.array[wp.int32],
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extract a face subset by index and reindex vertices from zero.

    Gathers the selected face triplets, compacts referenced vertices, and remaps
    face indices into the compact vertex buffer. Matches the core geometry step of
    [`trimesh.util.submesh`][] (without visuals, repair, watertight filtering, or
    append).

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (same layout as
        [`face_adjacency`][ordito.adjacency.face_adjacency]).
    face_indices
        ``(k,)`` face indices into the source mesh (``0 .. n_faces - 1``), on the same device as
        ``vertices``. May repeat a face: each occurrence keeps its own row of ``sub_faces``.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the submesh; its vertex map is computed by the
        extraction anyway.

    Returns
    -------
    sub_vertices : wp.array[wp.vec3]
        ``(n_sub_vertices,)`` compact positions on ``vertices.device``, length ``0`` when
        ``face_indices`` is empty.
    sub_faces : wp.array[wp.int32]
        ``(3 * k,)`` flat triangle index buffer into ``sub_vertices``.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each output vertex is a copy of the input
        vertex in ``vertex_index`` (ascending), and output face ``i`` comes from
        ``face_indices[i]``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``face_indices`` are not all on one device.

    See Also
    --------
    [`submesh_from_face_mask`][ordito.selection.submesh_from_face_mask]
    [`submesh_from_vertex_indices`][ordito.selection.submesh_from_vertex_indices]
    [`concatenate`][ordito.combine.concatenate]
    [`trimesh.util.submesh`][]

    Examples
    --------
    Two cube faces sharing a diagonal span four of the eight vertices:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    face_indices = wp.array([0, 1], dtype=wp.int32)
    sub_vertices, sub_faces, provenance = od.selection.submesh_from_face_indices(
        vertices, faces, face_indices, return_provenance=True
    )
    print(sub_vertices.shape, sub_faces.shape)  # (4,) (6,)
    print(provenance.vertex_index.numpy().tolist())  # [0, 1, 3, 4]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, face_indices=face_indices)
    device = vertices.device
    k = face_indices.size
    if k == 0:
        empty_vertices = _launch.empty(0, dtype=wp.vec3, device=device)
        empty_faces = _launch.empty(0, dtype=wp.int32, device=device)
        if return_provenance:
            empty_index = _launch.empty(0, dtype=wp.int32, device=device)
            return (
                empty_vertices,
                empty_faces,
                od.interpolation.Provenance(
                    empty_index, empty_index, None, vertices.size, faces.size // 3
                ),
            )
        return empty_vertices, empty_faces

    # The referenced vertices are a mask over the vertex count, and its in-place scan is both the
    # sorted unique set and every corner's compact rank: no dedup of ``face_indices`` (a duplicated
    # face reaches the vertices it already reached, and keeps its own row), no face gather and no
    # ``unique_1d``. One readback, of the vertex count.
    n_vertices = vertices.size
    inclusive = _launch.zeros(n_vertices, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.mark_indexed_face_vertices,
        dim=k,
        inputs=[faces, face_indices, inclusive],
        device=device,
    )
    # The kept vertex count sizes the outputs.
    n_sub = scan_count(inclusive)
    sub_vertices = _launch.empty(n_sub, dtype=wp.vec3, device=device)
    sub_faces = _launch.empty(3 * k, dtype=wp.int32, device=device)
    vertex_index = (
        _launch.empty(n_sub, dtype=wp.int32, device=device) if return_provenance else None
    )
    _launch.launch(
        kernel_selection.compact_indexed_submesh,
        dim=max(k, n_vertices),
        inputs=[vertices, faces, face_indices, inclusive, sub_faces, sub_vertices, vertex_index],
        device=device,
    )
    if vertex_index is None:
        return sub_vertices, sub_faces
    provenance = od.interpolation.Provenance(
        vertex_index, _launch.clone(face_indices), None, n_vertices, faces.size // 3
    )
    return sub_vertices, sub_faces, provenance


def submeshes_from_face_groups(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    group_face_indices: wp.array[wp.int32],
    group_offsets: wp.array[wp.int32],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Extract many face subsets at once: CSR groups in, CSR submeshes out.

    The batched form of
    [`submesh_from_face_indices`][ordito.selection.submesh_from_face_indices]. Every launch count
    is ``O(1)`` in the number of groups, so extracting ten thousand components costs the same
    number of kernel launches and host synchronisations as extracting one — which is the whole
    point, since the per-group loop it replaces pays a sort, a scan and a readback *each*.

    How it stays batched: each corner of each selected face is packed into the single ``int64`` key
    ``group * n_vertices + vertex``, and one global
    [`unique_1d`][ordito.grouping.unique_1d] deduplicates all groups together. Because the key is
    ``group * radix + vertex``, ascending key order is exactly ``(group, vertex)`` lexicographic
    order, so the unique slots come out already partitioned by group **and** ascending by original
    vertex index within each group — bit-identical to running ``unique_1d`` per group.

    A vertex shared by two groups is duplicated into both, matching
    [`trimesh.util.submesh`][] and the per-group loop.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    group_face_indices
        ``(m,)`` concatenated face indices of every group. Indices must be unique within a group
        (duplicates would produce duplicate output faces).
    group_offsets
        ``(k + 1,)`` total-terminated offsets of the groups in ``group_face_indices``, ``k`` the
        number of groups -- the package's one convention, stated at
        [`pack_1d_arrays`][ordito.array.pack_1d_arrays]. Groups must be non-empty.

    Returns
    -------
    vertices_all : wp.array[wp.vec3]
        ``(vertex_offsets[-1],)`` every group's compacted vertices, concatenated.
    vertex_offsets : wp.array[wp.int32]
        ``(k + 1,)`` total-terminated offsets; group ``g`` owns
        ``vertices_all[vertex_offsets[g] : vertex_offsets[g + 1]]``.
    faces_all : wp.array[wp.int32]
        ``(3 * m,)`` every group's reindexed flat faces, concatenated in the same group order. Group
        ``g`` owns ``faces_all[3 * group_offsets[g] : 3 * group_offsets[g + 1]]`` — the *input*
        offsets, scaled by three, because a group keeps exactly the faces it was given.

    Raises
    ------
    ValueError
        If ``k * n_vertices`` overflows the ``int64`` packing budget of ``2 ** 62``.
    RuntimeError
        If ``vertices``, ``faces``, ``group_face_indices`` and ``group_offsets`` are not all on one
        device.

    See Also
    --------
    [`submesh_from_face_indices`][ordito.selection.submesh_from_face_indices]
    [`split_with_offsets`][ordito.combine.split_with_offsets]
    [`unique_1d`][ordito.grouping.unique_1d]

    Examples
    --------
    Two groups of cube faces, ``[0, 1]`` and ``[2, 3, 4]``, extracted in one call:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    group_face_indices = wp.array([0, 1, 2, 3, 4], dtype=wp.int32)
    group_offsets = wp.array([0, 2, 5], dtype=wp.int32)
    vertices_all, vertex_offsets, faces_all = od.selection.submeshes_from_face_groups(
        vertices, faces, group_face_indices, group_offsets
    )
    print(vertex_offsets.numpy().tolist())  # [0, 4, 10]
    print(faces_all.shape)  # (15,)
    ```
    """
    require_same_device(
        vertices=vertices,
        faces=faces,
        group_face_indices=group_face_indices,
        group_offsets=group_offsets,
    )
    device = vertices.device
    k = max(group_offsets.size - 1, 0)
    n_selected = group_face_indices.size
    n_vertices = vertices.size
    if k == 0 or n_selected == 0:
        return (
            _launch.empty(0, dtype=wp.vec3, device=device),
            _launch.zeros(k + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
        )
    radix = max(n_vertices, 1)
    if k * radix >= 1 << 62:
        raise ValueError(
            f"submeshes_from_face_groups cannot pack {k} groups x {radix} vertices into int64"
        )
    vertex_offsets = _launch.empty(k + 1, dtype=wp.int32, device=device)
    vertices_all, faces_all, _ = _submeshes_from_face_groups(
        vertices, faces, group_face_indices, group_offsets, vertex_offsets
    )
    return vertices_all, vertex_offsets, faces_all


def _submeshes_from_face_groups(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    group_face_indices: wp.array[wp.int32],
    group_offsets: wp.array[wp.int32],
    vertex_offsets: wp.array[wp.int32],
    *,
    with_index: bool = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32] | None]:
    """
    ``submeshes_from_face_groups`` past its checks, writing the vertex offsets into a held buffer.

    ``vertex_offsets`` is any ``(k + 1,)`` contiguous ``int32`` buffer, so a caller can place it
    beside offsets of its own and read both back at once (``combine.split``). ``k`` and the
    selection are non-empty and the keys fit ``int64``, as the public form checks. The third
    return is the ``(vertex_offsets[-1],)`` input vertex of every output vertex under
    ``with_index`` (``combine.split``'s provenance), else ``None``.
    """
    device = vertices.device
    k = group_offsets.size - 1
    n_selected = group_face_indices.size
    radix = max(vertices.size, 1)
    n_corners = 3 * n_selected
    keys, order = _launch.carve_typed(
        ((wp.int64, 2 * n_corners), (wp.int32, 2 * n_corners)), device
    )
    _launch.launch(
        kernel_selection.pack_group_vertex_keys,
        dim=n_corners,
        inputs=[faces, group_face_indices, group_offsets, wp.int64(radix), keys, order],
        device=device,
    )

    # The sorted path of ``unique_1d(return_inverse=True)`` over the keys already in the sort's
    # buffers, its emit specialised: each sorted key's run rank is all the output needs. A key is
    # ``group * radix + vertex``, below ``k * radix``: only those bits are sorted.
    ranks, n_slots = _sorted_run_ranks(keys, order, n_corners, _launch.key_bits(k * radix))
    # One pass writes the vertex offsets, the gathered vertices and each corner's index within its
    # group, with no host synchronisation beyond the slot count that sizes the vertices.
    vertices_all = _launch.empty(n_slots, dtype=wp.vec3, device=device)
    vertex_index = _launch.empty(n_slots, dtype=wp.int32, device=device) if with_index else None
    faces_all = _launch.empty(n_corners, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.emit_group_submeshes,
        dim=n_corners,
        inputs=[keys, order, ranks, group_offsets, wp.int64(radix), vertices],
        outputs=[vertex_offsets, vertices_all, faces_all, vertex_index],
        device=device,
    )
    return vertices_all, faces_all, vertex_index


@overload
def submesh_from_face_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def submesh_from_face_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def submesh_from_face_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extract a face subset selected by a per-face boolean mask.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    face_mask
        ``(n_faces,)`` face selection on the same device as ``vertices``.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the submesh.

    Returns
    -------
    sub_vertices : wp.array[wp.vec3]
        ``(n_sub_vertices,)`` compact positions on ``vertices.device``.
    sub_faces : wp.array[wp.int32]
        ``(3 * n_sub_faces,)`` flat triangle index buffer into ``sub_vertices``, the selected faces
        in input order.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each output vertex is a copy of an input
        vertex, and each output face of the selected face it is.

    Raises
    ------
    ValueError
        If ``face_mask`` does not have one entry per face.
    RuntimeError
        If ``vertices``, ``faces`` and ``face_mask`` are not all on one device.

    See Also
    --------
    [`submesh_from_face_indices`][ordito.selection.submesh_from_face_indices]
    [`delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]
        The complement: keep everything *outside* a region, and report the rims that opens.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _areas = od.triangles.face_normals_and_areas(vertices, faces)
    side = wp.array(normals.numpy()[:, 0] < -0.5, dtype=wp.bool)  # the two faces facing -x
    sub_vertices, sub_faces = od.selection.submesh_from_face_mask(vertices, faces, side)
    print(sub_vertices.shape, sub_faces.shape)  # (4,) (6,)
    ```
    """
    require_same_device(vertices=vertices, faces=faces, face_mask=face_mask)
    n_faces = faces.size // 3
    if face_mask.size != n_faces:
        raise ValueError(
            f"face_mask must have one entry per face, got {face_mask.size} for {n_faces}"
        )
    sub_vertices, sub_faces, vertex_index, _ = _submesh_from_mask(
        vertices, faces, face_mask, keep_masked=True, with_index=return_provenance
    )
    if not return_provenance:
        return sub_vertices, sub_faces
    provenance = od.interpolation.Provenance(
        vertex_index, od.array.flatnonzero(face_mask), None, vertices.size, n_faces
    )
    return sub_vertices, sub_faces, provenance


@overload
def delete_region_keep_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], list[wp.array[wp.int32]]]: ...
@overload
def delete_region_keep_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3], wp.array[wp.int32], list[wp.array[wp.int32]], od.interpolation.Provenance
]: ...
def delete_region_keep_boundary(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], list[wp.array[wp.int32]]]
    | tuple[
        wp.array[wp.vec3], wp.array[wp.int32], list[wp.array[wp.int32]], od.interpolation.Provenance
    ]
):
    """
    Remove a face region and report the boundary loops the removal opened.

    The complement of
    [`submesh_from_face_mask`][ordito.selection.submesh_from_face_mask]: it keeps everything the
    mask does *not* select, and it answers the question that makes the result usable -- **which rims
    are new**. That is the distinction a caller needs and cannot recover afterwards: the surviving
    mesh's boundary loops are the rims the deletion made *plus* whatever rims the input already had,
    and only the former should be filled. It is the natural input to
    [`ordito.holes.fill_min_weight`][ordito.holes.fill_min_weight], and the first half of
    [`ordito.holes.refill_region`][ordito.holes.refill_region].

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    face_mask
        ``(n_faces,)`` mask, ``True`` for each face to **delete**.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the surviving submesh.

    Returns
    -------
    kept_vertices : wp.array[wp.vec3]
        ``(n_kept_vertices,)`` compact positions of the surviving submesh.
    kept_faces : wp.array[wp.int32]
        ``(3 * n_kept_faces,)`` flat triangle index buffer into ``kept_vertices``.
    new_loops : list[wp.array[wp.int32]]
        The boundary loops the deletion opened, as vertex-index cycles **into** ``kept_vertices`` --
        the same form [`ordito.boundary.boundary_loops`][ordito.boundary.boundary_loops] returns.
        A loop the input already had is excluded, so an open input's original rims do not appear.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each surviving vertex is a copy of the input
        vertex its ``vertex_index`` names, and each surviving face the input face its
        ``face_index`` names.

    Raises
    ------
    ValueError
        If ``face_mask`` does not have one entry per face.
    RuntimeError
        If ``vertices``, ``faces`` and ``face_mask`` are not all on one device.

    Notes
    -----
    A loop counts as pre-existing when **every** one of its edges was already a boundary edge of the
    input. That is the right test rather than "any": deleting a face that touches an existing rim
    extends that rim rather than opening a new one, and the extended loop has to be reported --
    otherwise a caller filling only the new loops would leave the extension open.

    The test is answered from the deletion rather than from the input's boundary: a loop edge the
    survivor holds in exactly one face was an input boundary edge exactly when no deleted face
    contains it, so the classification sorts only the deleted faces' edges, never the mesh's. That
    holds for every loop [`ordito.boundary.boundary_loops`][ordito.boundary.boundary_loops] can
    return, since each of its consecutive pairs is a boundary edge on any input. On a mesh that is
    not edge-manifold a rim can be missing from that trace altogether, and then it is not reported
    either. The call's cost is dominated by the loop trace and the submesh extraction, so anything
    spent optimizing this function further belongs in
    [`ordito.boundary.boundary_loops`][ordito.boundary.boundary_loops] rather than here.

    See Also
    --------
    [`delete_region_keep_boundary_with_offsets`][ordito.selection.delete_region_keep_boundary_with_offsets]
        The same, with the new loops packed into one buffer and their offsets.
    [`submesh_from_face_mask`][ordito.selection.submesh_from_face_mask]
        The same extraction with the mask's polarity reversed and no loop report.
    [`ordito.holes.refill_region`][ordito.holes.refill_region]
        Delete and immediately fill, which is what this is usually the first half of.

    Examples
    --------
    Deleting one side of a cube leaves an open box with one new square rim:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _areas = od.triangles.face_normals_and_areas(vertices, faces)
    side = wp.array(normals.numpy()[:, 0] < -0.5, dtype=wp.bool)  # the two faces facing -x
    kept_vertices, kept_faces, new_loops = od.selection.delete_region_keep_boundary(
        vertices, faces, side
    )
    print(kept_vertices.shape, kept_faces.shape)  # (8,) (30,)
    print([loop.shape for loop in new_loops])  # [(4,)]
    *_, provenance = od.selection.delete_region_keep_boundary(
        vertices, faces, side, return_provenance=True
    )
    print(provenance.face_index.shape)  # (10,)
    ```
    """
    face_index: list[wp.array[wp.int32]] | None = [] if return_provenance else None
    kept_vertices, kept_faces, _, _, views, vertex_index = _delete_region_loops(
        vertices, faces, face_mask, host_bounds=True, face_index=face_index
    )
    assert views is not None
    if face_index is None:
        return kept_vertices, kept_faces, views
    provenance = od.interpolation.Provenance(
        vertex_index, face_index[0], None, vertices.size, faces.size // 3
    )
    return kept_vertices, kept_faces, views, provenance


@overload
def delete_region_keep_boundary_with_offsets(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]: ...
@overload
def delete_region_keep_boundary_with_offsets(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: Literal[True],
) -> tuple[
    wp.array[wp.vec3],
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.int32],
    od.interpolation.Provenance,
]: ...
def delete_region_keep_boundary_with_offsets(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]
    | tuple[
        wp.array[wp.vec3],
        wp.array[wp.int32],
        wp.array[wp.int32],
        wp.array[wp.int32],
        od.interpolation.Provenance,
    ]
):
    """
    Remove a face region and report the boundary loops it opened, packed with their offsets.

    The packed form of
    [`delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]: the same
    surviving mesh and the same new loops in the same order, the loops concatenated into one buffer
    with no per-loop Python object. It is the form
    [`ordito.boundary.boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]
    returns, so a packed hole filler can take it directly.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    face_mask
        ``(n_faces,)`` mask, ``True`` for each face to **delete**.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the surviving submesh.

    Returns
    -------
    kept_vertices : wp.array[wp.vec3]
        ``(n_kept_vertices,)`` compact positions of the surviving submesh.
    kept_faces : wp.array[wp.int32]
        ``(3 * n_kept_faces,)`` flat triangle index buffer into ``kept_vertices``.
    loops : wp.array[wp.int32]
        ``(loop_offsets[-1],)`` every new boundary loop's vertex cycle **into** ``kept_vertices``,
        loop after loop.
    loop_offsets : wp.array[wp.int32]
        ``(n_loops + 1,)`` total-terminated offsets: loop ``i`` is
        ``loops[loop_offsets[i] : loop_offsets[i + 1]]``, and ``[0]`` when the deletion opened no
        rim.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each surviving vertex is a copy of the input
        vertex its ``vertex_index`` names, and each surviving face the input face its
        ``face_index`` names.

    Raises
    ------
    ValueError
        If ``face_mask`` does not have one entry per face.
    RuntimeError
        If ``vertices``, ``faces`` and ``face_mask`` are not all on one device.

    Notes
    -----
    Which loops count as new is decided exactly as in
    [`delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]'s Notes. The kept
    loops are compacted on the device, and the one readback is the scan's tail, which sizes the
    buffer.

    See Also
    --------
    [`delete_region_keep_boundary`][ordito.selection.delete_region_keep_boundary]
        The same, with one array per new loop.
    [`ordito.boundary.boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    normals, _areas = od.triangles.face_normals_and_areas(vertices, faces)
    side = wp.array(normals.numpy()[:, 0] < -0.5, dtype=wp.bool)  # the two faces facing -x
    kept_vertices, kept_faces, loops, loop_offsets = (
        od.selection.delete_region_keep_boundary_with_offsets(vertices, faces, side)
    )
    print(kept_faces.shape)  # (30,)
    print(loop_offsets.numpy().tolist())  # [0, 4]
    ```
    """
    face_index: list[wp.array[wp.int32]] | None = [] if return_provenance else None
    kept_vertices, kept_faces, loops, loop_offsets, _, vertex_index = _delete_region_loops(
        vertices, faces, face_mask, host_bounds=False, face_index=face_index
    )
    if face_index is None:
        return kept_vertices, kept_faces, loops, loop_offsets
    provenance = od.interpolation.Provenance(
        vertex_index, face_index[0], None, vertices.size, faces.size // 3
    )
    return kept_vertices, kept_faces, loops, loop_offsets, provenance


def _delete_region_loops(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    host_bounds: bool,
    face_index: list[wp.array[wp.int32]] | None = None,
    touches_rim: list[bool] | None = None,
) -> tuple[
    wp.array[wp.vec3],
    wp.array[wp.int32],
    wp.array[wp.int32],
    wp.array[wp.int32],
    list[wp.array[wp.int32]] | None,
    wp.array[wp.int32],
]:
    """
    Both ``delete_region_keep_boundary`` forms: ``(vertices, faces, loops, offsets, views, index)``.

    ``index`` is the extraction's map from each kept vertex to its input vertex.

    With ``host_bounds`` the one readback is every loop's verdict and extent, and ``views`` cuts
    the kept loops straight out of the traced ones (``loops`` / ``offsets`` are then the traced,
    unfiltered pair and not an answer). Without it the verdicts are scanned on the device, the kept
    loops compacted into ``loops`` / ``offsets``, the one readback is the scan's tail, and
    ``views`` is ``None``. Both forms share the classification, so they cannot disagree about
    which loops are new. ``index`` is each surviving vertex's input vertex, and a ``face_index``
    list receives each surviving face's input face (``_submesh_from_mask``).

    A ``touches_rim`` list receives whether the region reaches the input's own boundary, by an edge
    or a vertex, where some loop it opened does (nothing where it opened none): a new loop then
    runs along the old rim as well, or the region held a whole rim. It takes ``host_bounds``.
    """
    require_same_device(vertices=vertices, faces=faces, face_mask=face_mask)
    device = vertices.device
    n_faces = faces.size // 3
    if face_mask.size != n_faces:
        raise ValueError(
            f"face_mask must have one entry per face, got {face_mask.size} for {n_faces}"
        )

    # The extraction also writes the deleted faces' edge keys (the classification below sorts them)
    # into the leading half of a radix sort's double-width scratch, in the pass that visits them.
    base = wp.uint64(vertices.size)
    kept_vertices, kept_faces, vertex_index, key_buffer = _submesh_from_mask(
        vertices, faces, face_mask, keep_masked=False, dropped_key_base=base, face_index=face_index
    )

    def no_loops() -> tuple[
        wp.array[wp.vec3],
        wp.array[wp.int32],
        wp.array[wp.int32],
        wp.array[wp.int32],
        list[wp.array[wp.int32]] | None,
        wp.array[wp.int32],
    ]:
        # Built only when returned: two allocations the common path must not pay.
        return (
            kept_vertices,
            kept_faces,
            *_launch.empty_packed(wp.int32, device),
            [] if host_bounds else None,
            vertex_index,
        )

    if kept_faces.size == 0:
        return no_loops()
    # Nothing deleted opens no rim: every loop the submesh has is the input's own. The face count
    # says so without a readback, and it skips the loop extraction as well as the classification.
    if kept_faces.size == 3 * n_faces:
        return no_loops()

    flat_loops, loop_offsets = od.boundary.boundary_loops_with_offsets(kept_vertices, kept_faces)
    n_loops = loop_offsets.size - 1
    if n_loops == 0:
        return no_loops()

    # Classify every loop at once on the device, from the deletion rather than from the input's
    # boundary, so no table here is mesh-sized: the deleted faces' edges are sorted, and each loop
    # edge is searched in them (see ``loops_are_input_rims`` for why that agrees with the
    # input-boundary test on every loop the trace can return).
    #
    # Done on the host this was a readback per loop plus a Python membership test per rim edge, so
    # its cost grew with the *loop count* as much as with the mesh.
    assert key_buffer is not None
    n_deleted_keys = 3 * (n_faces - kept_faces.size // 3)
    payload = _launch.empty(2 * n_deleted_keys, dtype=wp.int32, device=device)
    # A key is ``min + max * n_vertices``, below ``n_vertices ** 2``: only those bits are sorted.
    n_vertices = vertices.size
    _launch.radix_sort_pairs(
        key_buffer, payload, count=n_deleted_keys, end_bit=_launch.key_bits(n_vertices * n_vertices)
    )
    deleted_keys = odt.as_dense(key_buffer[:n_deleted_keys])

    kept_counts = _launch.empty(n_loops, dtype=wp.vec3i, device=device)
    # Behind each loop's count of opened edges, the edges of the region's outline.
    opened = None
    if touches_rim is not None:
        opened = _launch.zeros(n_loops + 1, dtype=wp.int32, device=device)
    _launch.launch_tiled(
        kernel_selection.loops_are_input_rims,
        dim=[n_loops],
        inputs=[flat_loops, loop_offsets, vertex_index, deleted_keys, base, kept_counts, opened],
        device=device,
    )
    if touches_rim is not None and opened is not None:
        _launch.launch_tiled(
            kernel_selection.count_unpaired_keys,
            dim=[kernel_reduce.blocks_1d(n_deleted_keys)],
            inputs=[deleted_keys, opened],
            device=device,
        )
        # Decides the host's next step: a region clear of the rim opens loops made only of its
        # outline's edges, and all of them.
        opened_np, sizes_np = read_array(opened), np.diff(read_array(loop_offsets))
        mixed_np = (opened_np[:-1] > 0) & (opened_np[:-1] < sizes_np)
        touches_rim.append(bool(mixed_np.any()) or int(opened_np[:-1].sum()) != int(opened_np[-1]))
    if host_bounds:
        # The list form's one readback: each loop's verdict and extent, from which its views are
        # cut straight out of the traced loops -- no scan and no compaction.
        counts_np = read_array(kept_counts)
        views = [
            odt.as_dense(flat_loops[int(start) : int(start) + int(size)])
            for kept, size, start in counts_np
            if kept
        ]
        return kept_vertices, kept_faces, flat_loops, loop_offsets, views, vertex_index
    _launch.array_scan(kept_counts, out_array=kept_counts, inclusive=True)
    # The packed form's one readback: the scan's tail sizes the kept loops.
    tail = read_scalar(kept_counts)
    n_new, n_values = int(tail[0]), int(tail[1])
    if n_new == 0:
        return no_loops()
    loops = _launch.empty(n_values, dtype=wp.int32, device=device)
    offsets = _launch.empty(n_new + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.compact_kept_loops,
        dim=n_loops,
        inputs=[flat_loops, loop_offsets, kept_counts, loops, offsets],
        device=device,
    )
    return kept_vertices, kept_faces, loops, offsets, None, vertex_index


def _submesh_from_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    *,
    keep_masked: bool,
    with_index: bool = True,
    dropped_key_base: wp.uint64 | None = None,
    face_index: list[wp.array[wp.int32]] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.uint64] | None]:
    """
    Extract the faces whose mask entry equals ``keep_masked``, reindexed from zero.

    Returns ``(sub_vertices, sub_faces, vertex_index, dropped_keys)``, the first three as
    [`submesh_from_face_indices`][ordito.selection.submesh_from_face_indices] returns them. One
    scan orders the kept faces and the vertices they reference, and a single two-value readback
    sizes both outputs. Without ``with_index`` the ``vertex_index`` returned is empty and none is
    written. With ``dropped_key_base``, ``dropped_keys`` is a ``(6 * n_dropped,)`` buffer whose
    first half holds the dropped faces' undirected edge keys, three a face in face order -- a
    radix sort's double-width scratch -- written by the compaction itself; it is ``None`` without
    it, or when no face is kept or none dropped. A ``face_index`` list receives the
    ``(n_kept_faces,)`` input face of every kept face, written by the compaction itself.
    """
    device = vertices.device
    n_faces = face_mask.size
    n_vertices = vertices.size
    if n_faces == 0:
        empty_index = _launch.empty(0, dtype=wp.int32, device=device)
        if face_index is not None:
            face_index.append(empty_index)
        return _launch.empty(0, dtype=wp.vec3, device=device), empty_index, empty_index, None

    ranks = _launch.zeros(n_faces + n_vertices, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.mark_submesh_faces_and_vertices,
        dim=n_faces,
        inputs=[faces, face_mask, keep_masked, ranks],
        device=device,
    )
    return _compact_submesh_core(
        vertices, faces, face_mask, ranks, keep_masked, with_index, dropped_key_base, face_index
    )


@overload
def submesh_from_vertex_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_indices: wp.array[wp.int32],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def submesh_from_vertex_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_indices: wp.array[wp.int32],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def submesh_from_vertex_indices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_indices: wp.array[wp.int32],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extract faces incident on the given vertices and reindex from zero.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    vertex_indices
        ``(k,)`` vertex indices on the same device as ``vertices``.
    face_mode
        ``"all"`` selects faces whose three vertex indices all lie in ``vertex_indices``;
        ``"any"`` selects faces with at least one vertex index in ``vertex_indices``.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the submesh.

    Returns
    -------
    sub_vertices : wp.array[wp.vec3]
        ``(n_sub_vertices,)`` compact positions on ``vertices.device``.
    sub_faces : wp.array[wp.int32]
        ``(3 * n_sub_faces,)`` flat triangle index buffer into ``sub_vertices``, the selected faces
        in input order.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each output vertex is a copy of an input
        vertex, and each output face of the selected face it is.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``vertex_indices`` are not all on one device.

    See Also
    --------
    [`face_indices_from_vertex_indices`][ordito.selection.face_indices_from_vertex_indices]
    [`submesh_from_vertex_mask`][ordito.selection.submesh_from_vertex_mask]
    [`submesh_from_face_indices`][ordito.selection.submesh_from_face_indices]

    Examples
    --------
    On a 3 x 3 vertex grid the four vertices of the lower-left cell hold its two triangles under
    ``"all"``; under ``"any"`` every face touching one of them is taken:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    vertex_indices = wp.array([0, 1, 3, 4], dtype=wp.int32)
    _sub_vertices, sub_faces = od.selection.submesh_from_vertex_indices(
        vertices, faces, vertex_indices
    )
    print(sub_faces.shape[0] // 3)  # 2
    _sub_vertices, sub_faces = od.selection.submesh_from_vertex_indices(
        vertices, faces, vertex_indices, face_mode="any"
    )
    print(sub_faces.shape[0] // 3)  # 8
    ```
    """
    require_same_device(vertices=vertices, faces=faces, vertex_indices=vertex_indices)
    # The index list as a membership mask, then the mask path: one scan and one readback size the
    # faces and the vertices together. Both orders are ascending, as the indexed route gives them.
    vertex_mask = od.array.indices_to_mask(vertex_indices, vertices.size, device=vertices.device)
    return _submesh_from_vertex_mask(vertices, faces, vertex_mask, face_mode, return_provenance)


@overload
def submesh_from_vertex_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_mask: wp.array[wp.bool],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def submesh_from_vertex_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_mask: wp.array[wp.bool],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]: ...
def submesh_from_vertex_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_mask: wp.array[wp.bool],
    *,
    face_mode: Literal["all", "any"] = "all",
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extract faces incident on vertices selected by a boolean mask.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions on the target device.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    vertex_mask
        ``(n_vertices,)`` vertex selection on the same device as ``vertices``.
    face_mode
        ``"all"`` selects faces whose three corners are all selected; ``"any"`` selects faces with
        at least one corner selected. Same rule as
        [`submesh_from_vertex_indices`][ordito.selection.submesh_from_vertex_indices]'s.
    return_provenance
        If ``True``, also return the [`Provenance`][ordito.interpolation.Provenance] that carries
        any per-vertex or per-face field onto the submesh.

    Returns
    -------
    sub_vertices : wp.array[wp.vec3]
        ``(n_sub_vertices,)`` compact positions on ``vertices.device``.
    sub_faces : wp.array[wp.int32]
        ``(3 * n_sub_faces,)`` flat triangle index buffer into ``sub_vertices``, the selected faces
        in input order.
    provenance : Provenance
        Only when ``return_provenance`` is ``True``: each output vertex is a copy of an input
        vertex, and each output face of the selected face it is.

    Raises
    ------
    ValueError
        If ``vertex_mask`` length does not equal ``n_vertices``, or ``face_mode`` is not
        ``"all"`` or ``"any"``.
    RuntimeError
        If ``vertices``, ``faces`` and ``vertex_mask`` are not all on one device.

    Notes
    -----
    A mask is a *cheaper* input than the equivalent index list, not merely a more convenient one:
    the face reduction reads it directly, where the index form has to rebuild membership through
    [`isin`][ordito.array.isin] first. The index form still pays that cost, because it starts from
    indices and has nothing else to go on.

    See Also
    --------
    [`submesh_from_vertex_indices`][ordito.selection.submesh_from_vertex_indices]
        The index form, for a caller that holds a list rather than a mask.
    [`submesh_from_face_mask`][ordito.selection.submesh_from_face_mask]
        The per-face selection this reduces onto.

    Examples
    --------
    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    vertex_mask = wp.array(np.isin(np.arange(9), [0, 1, 3, 4]), dtype=wp.bool)
    sub_vertices, sub_faces = od.selection.submesh_from_vertex_mask(vertices, faces, vertex_mask)
    print(sub_vertices.shape, sub_faces.shape)  # (4,) (6,)
    ```
    """
    require_same_device(vertices=vertices, faces=faces, vertex_mask=vertex_mask)
    n_vertices = vertices.size
    if vertex_mask.size != n_vertices:
        raise ValueError(
            f"vertex_mask length must equal n_vertices={n_vertices}, got {vertex_mask.size}"
        )

    return _submesh_from_vertex_mask(vertices, faces, vertex_mask, face_mode, return_provenance)


def _submesh_from_vertex_mask(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    vertex_mask: wp.array[wp.bool],
    face_mode: Literal["all", "any"],
    return_provenance: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
):
    """
    Extract the faces a vertex mask selects under the all/any rule, reindexed from zero.

    ``_submesh_from_mask`` with each face's selection decided from its corners in the marking
    pass (``kernels/selection.mark_submesh_by_vertex_mask``) rather than by a separate face-mask
    launch. A mask is the cheap input: three O(1) lookups per face, where
    [`face_indices_from_vertex_indices`][ordito.selection.face_indices_from_vertex_indices] needs a
    scan and a compaction of the selected faces.
    """
    if face_mode not in ("all", "any"):
        raise ValueError(f'face_mode must be "all" or "any", got {face_mode!r}')
    device = vertices.device
    n_faces = faces.size // 3
    if n_faces == 0:
        sub_vertices = _launch.empty(0, dtype=wp.vec3, device=device)
        sub_faces = _launch.empty(0, dtype=wp.int32, device=device)
        if return_provenance:
            empty_index = _launch.empty(0, dtype=wp.int32, device=device)
            provenance = od.interpolation.Provenance(
                empty_index, empty_index, None, vertices.size, 0
            )
            return sub_vertices, sub_faces, provenance
        return sub_vertices, sub_faces
    face_mask = _launch.empty(n_faces, dtype=wp.bool, device=device)
    ranks = _launch.zeros(n_faces + vertices.size, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.mark_submesh_by_vertex_mask,
        dim=n_faces,
        inputs=[faces, vertex_mask, wp.bool(face_mode == "all"), face_mask, ranks],
        device=device,
    )
    sub_vertices, sub_faces, vertex_index, _ = _compact_marked_submesh(
        vertices, faces, face_mask, ranks, keep_masked=True, with_index=return_provenance
    )
    if not return_provenance:
        return sub_vertices, sub_faces
    provenance = od.interpolation.Provenance(
        vertex_index, od.array.flatnonzero(face_mask), None, vertices.size, n_faces
    )
    return sub_vertices, sub_faces, provenance


def _compact_marked_submesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    ranks: wp.array[wp.int32],
    *,
    keep_masked: bool,
    with_index: bool = True,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Scan, size and compact a submesh whose rank buffer is already marked.

    The second half of ``_submesh_from_mask``, for a caller
    whose own kernel wrote the face mask and the ``(n_faces + n_vertices,)`` 0/1 flags (with
    ``kernels/selection.mark_submesh_face``) in the pass that decided them. Returns what
    ``_submesh_from_mask`` returns, ``with_index`` included; ``n_faces`` must be positive.
    """
    sub_vertices, sub_faces, vertex_index, _ = _compact_submesh_core(
        vertices, faces, face_mask, ranks, keep_masked, with_index, None
    )
    return sub_vertices, sub_faces, vertex_index, ranks


def _compact_submesh_core(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_mask: wp.array[wp.bool],
    ranks: wp.array[wp.int32],
    keep_masked: bool,
    with_index: bool,
    dropped_key_base: wp.uint64 | None,
    face_index: list[wp.array[wp.int32]] | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.uint64] | None]:
    """``_compact_marked_submesh``'s body, returning ``_submesh_from_mask``'s four values."""
    device = vertices.device
    n_faces = face_mask.size
    n_vertices = vertices.size
    _launch.array_scan(ranks, out_array=ranks, inclusive=True)
    counts = _launch.empty(2, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.submesh_counts, dim=1, inputs=[ranks, n_faces, counts], device=device
    )
    # One readback sizes both outputs.
    n_kept_faces, n_kept_vertices = read_values(counts, 0, 2)

    sub_vertices = _launch.empty(n_kept_vertices, dtype=wp.vec3, device=device)
    sub_faces = _launch.empty(3 * n_kept_faces, dtype=wp.int32, device=device)
    vertex_index = _launch.empty(
        n_kept_vertices if with_index else 0, dtype=wp.int32, device=device
    )
    kept_face_index = None
    if face_index is not None:
        kept_face_index = _launch.empty(n_kept_faces, dtype=wp.int32, device=device)
        face_index.append(kept_face_index)
    dropped_keys = None
    if dropped_key_base is not None and 0 < n_kept_faces < n_faces:
        dropped_keys = _launch.empty(6 * (n_faces - n_kept_faces), dtype=wp.uint64, device=device)
    if n_kept_faces > 0:
        _launch.launch(
            kernel_selection.compact_submesh,
            dim=max(n_faces, n_vertices),
            inputs=[
                vertices,
                faces,
                face_mask,
                keep_masked,
                ranks,
                wp.uint64(0) if dropped_key_base is None else dropped_key_base,
                sub_faces,
                sub_vertices,
                vertex_index if with_index else None,
                dropped_keys,
                kept_face_index,
            ],
            device=device,
        )
    return sub_vertices, sub_faces, vertex_index, dropped_keys


def expand_vertex_mask(
    faces: wp.array[wp.int32], mask: wp.array[wp.bool], hops: int
) -> wp.array[wp.bool]:
    """
    Grow a vertex selection by ``hops`` one-ring layers.

    Each round adds every vertex sharing a mesh edge with a currently-selected vertex, so after
    ``hops`` rounds the mask covers all vertices within graph distance ``hops`` of the input
    selection.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    mask
        ``(n_vertices,)`` selection to dilate.
    hops
        Number of one-ring dilation rounds (``0`` returns a copy).

    Returns
    -------
    wp.array[wp.bool]
        ``(n_vertices,)`` dilated mask on ``mask.device``.

    Raises
    ------
    RuntimeError
        If ``faces`` and ``mask`` are not on one device.

    See Also
    --------
    [`shrink_vertex_mask`][ordito.selection.shrink_vertex_mask]

    Notes
    -----
    Dilation is vertex-based: a vertex enters the mask when any 1-ring neighbour is in it. On a
    triangle mesh two vertices are one-ring neighbours exactly when they share a face, so a round
    marks the corners of every face with a selected corner and no edge table is built. Vertices no
    face references are neither reached nor removed.

    Examples
    --------
    On a 3 x 3 vertex grid one hop from corner vertex 0 reaches its three neighbours, and two hops
    the whole grid:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    corner = wp.array(np.arange(9) == 0, dtype=wp.bool)
    one_hop = od.selection.expand_vertex_mask(faces, corner, 1)
    print(np.flatnonzero(one_hop.numpy()).tolist())  # [0, 1, 3, 4]
    two_hops = od.selection.expand_vertex_mask(faces, corner, 2)
    print(int(two_hops.numpy().sum()))  # 9
    ```
    """
    require_same_device(faces=faces, mask=mask)
    n = mask.size
    if hops <= 0 or n == 0:
        return _launch.clone(mask)
    return _dilate_vertex_mask(faces, mask, hops, value=True)


def shrink_vertex_mask(
    faces: wp.array[wp.int32], mask: wp.array[wp.bool], hops: int
) -> wp.array[wp.bool]:
    """
    Erode a vertex selection by ``hops`` one-ring layers.

    Implemented as the complement of an [`expand_vertex_mask`][ordito.selection.expand_vertex_mask]
    of the complement: a vertex is removed if any vertex within ``hops`` hops is unselected.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    mask
        ``(n_vertices,)`` selection to erode.
    hops
        Number of one-ring erosion rounds.

    Returns
    -------
    wp.array[wp.bool]
        ``(n_vertices,)`` eroded mask on ``mask.device``.

    Raises
    ------
    RuntimeError
        If ``faces`` and ``mask`` are not on one device.

    See Also
    --------
    [`expand_vertex_mask`][ordito.selection.expand_vertex_mask]

    Notes
    -----
    Erosion here is vertex-based: a vertex survives when every 1-ring neighbour is also in the
    mask. MeshLab's Erode Selection is a *face*-based operation and gives a different answer.

    Examples
    --------
    Unselecting corner vertex 0 of a 3 x 3 vertex grid and eroding by one hop also drops its
    neighbours:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    mask = wp.array(np.arange(9) != 0, dtype=wp.bool)
    eroded = od.selection.shrink_vertex_mask(faces, mask, 1)
    print(np.flatnonzero(eroded.numpy()).tolist())  # [2, 5, 6, 7, 8]
    ```
    """
    require_same_device(faces=faces, mask=mask)
    n = mask.size
    if hops <= 0 or n == 0:
        return _launch.clone(mask)
    # The dilation of the complement, run on the mask itself with the polarity flipped: a face with
    # an unselected corner clears all three. No complement is formed on either side.
    return _dilate_vertex_mask(faces, mask, hops, value=False)


def vertex_hop_distance(
    faces: wp.array[wp.int32], mask: wp.array[wp.bool], max_hops: int
) -> wp.array[wp.int32]:
    """
    Count the mesh edges from each vertex to the nearest selected vertex, up to a bound.

    The breadth-first distance over the mesh's edges from every selected vertex at once: ``0`` on
    the selection, ``1`` on its one-ring, and so on out to ``max_hops``.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    mask
        ``(n_vertices,)`` selection the distances are measured from.
    max_hops
        Largest distance measured.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_vertices,)`` hop count on ``mask.device``; ``2**31 - 1`` at a vertex more than
        ``max_hops`` edges from the selection, or not connected to it, so a test
        ``distance <= k`` for ``k <= max_hops`` needs no special case.

    Raises
    ------
    RuntimeError
        If ``faces`` and ``mask`` are not on one device.
    ValueError
        If ``max_hops`` is negative.

    See Also
    --------
    [`expand_vertex_mask`][ordito.selection.expand_vertex_mask] :
        ``vertex_hop_distance(faces, mask, k) <= k`` as a mask.
    [`shortest_path_envelope`][ordito.graph.shortest_path_envelope] :
        Distances along weighted edges.

    Notes
    -----
    Each hop is one pass over the faces, whatever the size of the selection, so the cost is
    ``max_hops`` such passes. Vertices no face references are reached only when selected.

    Examples
    --------
    Hops from corner vertex 0 of a 3 x 3 vertex grid, whose diagonals run from vertex 0 towards
    vertex 8:

    ```python
    import numpy as np
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    corner = wp.array(np.arange(9) == 0, dtype=wp.bool)
    hops = od.selection.vertex_hop_distance(faces, corner, 4)
    print(hops.numpy().tolist())  # [0, 1, 2, 1, 1, 2, 2, 2, 2]
    ```
    """
    require_same_device(faces=faces, mask=mask)
    if max_hops < 0:
        raise ValueError(f"max_hops must be non-negative, got {max_hops}")
    if mask.size == 0:
        return _launch.empty(0, dtype=wp.int32, device=mask.device)
    return _vertex_hops(faces, mask, max_hops, value=True)[0]


def _dilate_vertex_mask(
    faces: wp.array[wp.int32], mask: wp.array[wp.bool], hops: int, *, value: bool
) -> wp.array[wp.bool]:
    """
    Spread ``value`` through ``mask`` by ``hops`` one-ring rounds, into a buffer of its own.

    ``True`` dilates the selection and ``False`` erodes it.

    Several rounds share one ``int32`` buffer holding the round each vertex was first reached in,
    grown in place by one launch per round that also writes ``value`` into the answer at every
    vertex it reaches, the answer having been seeded with the mask beside the hops; so a round
    costs a launch and no copy, and nothing converts the hops afterwards. A single round skips the
    hop buffer: it seeds a copy of the mask and spreads into it directly. The caller's ``mask``
    is never written. ``hops`` must be positive.
    """
    device = mask.device
    n_faces = faces.size // 3
    if hops == 1:
        out_mask = _launch.clone(mask)
        if n_faces > 0:
            _launch.launch(
                kernel_selection.dilate_vertex_mask,
                dim=n_faces,
                inputs=[faces, mask, value, out_mask],
                device=device,
            )
        return out_mask
    return _vertex_hops(faces, mask, hops, value=value)[1]


def _vertex_hops(
    faces: wp.array[wp.int32], mask: wp.array[wp.bool], hops: int, *, value: bool
) -> tuple[wp.array[wp.int32], wp.array[wp.bool]]:
    """
    Grow the hop buffer of ``_dilate_vertex_mask`` by ``hops`` rounds, and the mask beside it.

    Returns the ``int32`` round each vertex was first reached in (``INT32_MAX`` where none reached
    it) and the dilated mask. ``hops`` may be zero, which only seeds the two.
    """
    device = mask.device
    n_vertices = mask.size
    n_faces = faces.size // 3
    hop_of = _launch.empty(n_vertices, dtype=wp.int32, device=device)
    out_mask = _launch.empty(n_vertices, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_selection.vertex_hops_from_mask,
        dim=n_vertices,
        inputs=[mask, value],
        outputs=[hop_of, out_mask],
        device=device,
    )
    if hops <= 0:
        return hop_of, out_mask
    if n_faces > 0 and not wp.get_device(device).is_cuda:
        # The CPU device runs a launch's threads one after another: every round in one launch.
        _launch.launch(
            kernel_selection.dilate_vertex_hops_serial,
            dim=1,
            inputs=[faces, hops, value, hop_of, out_mask],
            device=device,
        )
    elif n_faces > 0:
        for hop in range(1, hops + 1):
            _launch.launch(
                kernel_selection.dilate_vertex_hops,
                dim=n_faces,
                inputs=[faces, hop, value, hop_of, out_mask],
                device=device,
            )
    return hop_of, out_mask


def face_indices_from_vertex_indices(
    faces: wp.array[wp.int32],
    vertex_indices: wp.array[wp.int32],
    *,
    face_mode: Literal["all", "any"] = "all",
    n_vertices: int | None = None,
) -> wp.array[wp.int32]:
    """
    Face indices whose vertex indices match a set under an all/any rule.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    vertex_indices
        ``(k,)`` vertex indices on the same device as ``faces``.
    face_mode
        ``"all"`` keeps faces whose three vertex indices all lie in ``vertex_indices``;
        ``"any"`` keeps faces with at least one vertex index in ``vertex_indices``.
    n_vertices
        Optional vertex count, the length of the membership mask over the vertices. Supplying it
        skips the reduction and host readback that would otherwise size the mask from
        ``vertex_indices``. Must be greater than every index in ``vertex_indices``.

    Returns
    -------
    wp.array[wp.int32]
        ``(m,)`` selected face indices on ``faces.device``, ``m <= n_faces``. Empty when no faces
        match or ``vertex_indices`` is empty.

    Raises
    ------
    ValueError
        If ``face_mode`` is not ``"all"`` or ``"any"``.
    RuntimeError
        If ``faces`` and ``vertex_indices`` are not all on one device.

    Examples
    --------
    The faces of a 3 x 3 vertex grid that touch its centre vertex 4:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.grid(count=(3, 3))
    centre = wp.array([4], dtype=wp.int32)
    face_indices = od.selection.face_indices_from_vertex_indices(faces, centre, face_mode="any")
    print(face_indices.numpy().tolist())  # [0, 1, 2, 5, 6, 7]
    ```
    """
    require_same_device(faces=faces, vertex_indices=vertex_indices)
    if face_mode not in ("all", "any"):
        raise ValueError(f'face_mode must be "all" or "any", got {face_mode!r}')

    device = faces.device
    n_faces = faces.size // 3
    if vertex_indices.size == 0 or n_faces == 0:
        return _launch.empty(0, dtype=wp.int32, device=device)

    # A membership mask over the vertices, read per corner, is the ``isin`` over the index list;
    # its reads are range-guarded, so a mask only as long as the listed indices need is exact.
    if n_vertices is None:
        n_vertices = max(od.array.index_bound(vertex_indices), 0)
    vertex_mask = od.array.indices_to_mask(vertex_indices, n_vertices, device=device)
    inclusive = _launch.empty(n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.face_flags_from_vertex_mask,
        dim=n_faces,
        inputs=[faces, vertex_mask, wp.bool(face_mode == "all"), inclusive],
        device=device,
    )
    # Sizes the output: the one host readback when ``n_vertices`` is supplied.
    return od.array.flatnonzero_in_place(inclusive)
