"""
Equality of meshes, point sets, row sets and partitions up to how their elements are numbered.

Two triangle meshes describe the same surface when one is the other with its vertices renumbered,
its faces listed in another order, and each face started at another corner. None of those choices
is part of the answer: a parallel construction and a serial one, or two libraries, settle them
differently and are both right. The functions here compare what remains.

- [`meshes_allclose`][ordito.equality.meshes_allclose] is the whole comparison: positions within a
  tolerance, each vertex matched to exactly one of the other mesh's, and the same faces under that
  match.
- [`triangles_allclose`][ordito.equality.triangles_allclose] is the looser comparison of the
  triangles alone, each face as its three corner positions: how the faces share their vertices
  does not count, so a mesh equals its copy with coincident vertices unwelded.
- [`faces_equal`][ordito.equality.faces_equal] is the comparison of two face buffers over one
  vertex buffer, where the vertex numbering is already shared.
- [`canonical_faces`][ordito.equality.canonical_faces] is the form both compare through: every
  face rotated to start at its smallest corner, the faces in lexicographic order.

The same question asked of the other unordered answers a mesh library returns:

- [`points_allclose`][ordito.equality.points_allclose]: two point sets, up to order (the vertex
  half of [`meshes_allclose`][ordito.equality.meshes_allclose]).
- [`rows_equal`][ordito.equality.rows_equal]: two tables of integer rows (edges, segments, index
  pairs), up to row order.
- [`partitions_equal`][ordito.equality.partitions_equal]: two labellings, up to the names of
  their labels.

A rotation keeps a face's winding and a reflection does not, so a face and its reversed twin stay
distinct throughout: a mesh with one face flipped is not equal to the original.
"""

from __future__ import annotations

import math

import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    checked_index_bound,
    index_extrema,
    read_scalar,
    read_values,
    require_same_device,
)
from ordito.constants import ALLCLOSE_ATOL, ALLCLOSE_RTOL
from ordito.kernels import equality as kernel_equality
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import reduce as kernel_reduce

# How many nearest centroids a face of ``triangles_allclose`` may claim among: as many faces as list
# one triangle, with its reversed twins.
_TIE_CANDIDATES = int(kernel_equality.TIE_CANDIDATES)
# The relative tolerance from which a match can lie arbitrarily far off, so no cell bounds it.
_LINKED_RTOL_LIMIT = 0.5


def meshes_allclose(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    rtol: float = ALLCLOSE_RTOL,
    atol: float = ALLCLOSE_ATOL,
) -> bool:
    """
    Test whether two meshes are equal up to vertex numbering, face order and face rotation.

    Each vertex of ``a`` is matched to its nearest vertex of ``b``. The meshes are equal when every
    match lies within ``atol + rtol * |b_vertex|`` (the Euclidean distance, ``numpy.allclose``'s
    asymmetric convention applied to points), no vertex of ``b`` is matched twice, and the faces of
    ``a`` written through the match are the faces of ``b`` as a multiset of rows, each compared from
    its smallest corner.

    Parameters
    ----------
    vertices_a
        ``(n_vertices,)`` positions of the first mesh.
    faces_a
        ``(3 * n_faces,)`` flat triangle index buffer of the first mesh.
    vertices_b
        ``(n_vertices,)`` positions of the second mesh.
    faces_b
        ``(3 * n_faces,)`` flat triangle index buffer of the second mesh.
    rtol
        Relative tolerance on the distance between matched vertices, against the ``b`` vertex's
        distance from the origin. Defaults to ``1e-05``.
    atol
        Absolute tolerance on the distance between matched vertices. Defaults to ``1e-08``.

    Returns
    -------
    bool
        ``True`` when the meshes are equal. ``False`` when their vertex or face counts differ, or
        when a face names a vertex outside ``[0, n_vertices)``.

    Raises
    ------
    ValueError
        If ``faces_a`` or ``faces_b`` does not hold a whole number of triangles.
    RuntimeError
        If the four arrays are not all on one device.

    Notes
    -----
    The match is by nearest neighbour, not by sorting coordinates, so it does not depend on how two
    nearly equal coordinates of different vertices round on either side. Vertices of ``b`` at one
    place (bit-equal coordinates, as an unwelded seam or a soup has) are paired with those of ``a``
    by the faces each copy carries, and the meshes are equal when that pairing carries the faces of
    ``a`` onto those of ``b``. Distinct vertices of ``b`` closer together than twice the tolerance
    are not: two vertices of ``a`` within tolerance of one of them both match it, and the meshes
    compare unequal. Weld such vertices
    ([`remove_duplicated_vertices`][ordito.repair.remove_duplicated_vertices]) before comparing, or
    compare the triangles alone with
    [`triangles_allclose`][ordito.equality.triangles_allclose].

    Vertices no face uses take part in the match like any other.

    See Also
    --------
    [`triangles_allclose`][ordito.equality.triangles_allclose]
        The comparison of the triangles alone, whatever vertices they share.
    [`faces_equal`][ordito.equality.faces_equal]
        The same comparison of the faces alone, over one shared vertex buffer.
    [`allclose`][ordito.array.allclose]
        Element-wise comparison, for two meshes in the same numbering.

    Examples
    --------
    A tetrahedron against itself with its vertices renumbered and its faces reordered and rotated:

    ```python
    import warp as wp

    import ordito as od

    vertices_np = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    faces_np = [0, 2, 1, 0, 1, 3, 1, 2, 3, 0, 3, 2]
    vertices = wp.array(vertices_np, dtype=wp.vec3)
    faces = wp.array(faces_np, dtype=wp.int32)

    # The second mesh lists old vertices 2, 0, 3, 1, so old vertex 0 is new vertex 1, and so on.
    renumbered = wp.array([vertices_np[k] for k in (2, 0, 3, 1)], dtype=wp.vec3)
    reordered = wp.array([2, 1, 3, 0, 3, 1, 2, 0, 1, 3, 0, 2], dtype=wp.int32)
    print(od.equality.meshes_allclose(vertices, faces, renumbered, reordered))  # True

    # One face flipped is a different mesh.
    flipped = wp.array([3, 1, 2, 0, 3, 1, 2, 0, 1, 3, 0, 2], dtype=wp.int32)
    print(od.equality.meshes_allclose(vertices, faces, renumbered, flipped))  # False
    ```
    """
    require_same_device(
        vertices_a=vertices_a, faces_a=faces_a, vertices_b=vertices_b, faces_b=faces_b
    )
    _require_triangles(faces_a=faces_a, faces_b=faces_b)
    n_vertices = vertices_a.size
    if vertices_b.size != n_vertices or faces_b.size != faces_a.size:
        return False
    if n_vertices == 0:
        return faces_a.size == 0
    for linked in (True, False):
        findings = _launch.zeros(3, dtype=wp.int32, device=vertices_a.device)
        match = _flag_unmatched_points(
            vertices_a, vertices_b, rtol, atol, findings, 2, linked=linked
        )
        # A failed match still leaves every entry of ``match`` a valid ``b`` index, so the faces are
        # compared either way and one readback answers both.
        if _same_faces(faces_a, match, faces_b, n_vertices, findings):
            return True
        # Host readback, on the way to ``False`` only: whether the vertices' lists could tell.
        if int(read_scalar(findings, 2)) == 0:
            break
    rematched = _match_coincident_points(
        vertices_a, vertices_b, match, rtol, atol, faces_a, faces_b
    )
    if rematched is None:
        return False
    match, findings = rematched
    return _same_faces(faces_a, match, faces_b, n_vertices, findings)


def triangles_allclose(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    rtol: float = ALLCLOSE_RTOL,
    atol: float = ALLCLOSE_ATOL,
) -> bool:
    """
    Test whether two meshes hold the same triangles, up to face order and rotation.

    Each face is the triangle of its three corner positions. Each face of ``a`` is matched to the
    face of ``b`` whose centroid is nearest its own. The meshes are equal when, for every match,
    some rotation of the ``a`` face's corners (the winding kept) puts each corner within
    ``atol + rtol * |b_corner|`` of the same corner of the ``b`` face, and no face of ``b`` is
    matched twice.

    Unlike [`meshes_allclose`][ordito.equality.meshes_allclose], no vertex is matched: how the
    faces share their corners does not count. A mesh equals its copy with coincident vertices
    left unwelded or welded, with unused vertices added or removed, and the two vertex counts may
    differ.

    Parameters
    ----------
    vertices_a
        ``(n_vertices_a,)`` positions of the first mesh.
    faces_a
        ``(3 * n_faces,)`` flat triangle index buffer of the first mesh.
    vertices_b
        ``(n_vertices_b,)`` positions of the second mesh.
    faces_b
        ``(3 * n_faces,)`` flat triangle index buffer of the second mesh.
    rtol
        Relative tolerance on the distance between matched corners, against the ``b`` corner's
        distance from the origin. Defaults to ``1e-05``.
    atol
        Absolute tolerance on the distance between matched corners. Defaults to ``1e-08``.

    Returns
    -------
    bool
        ``True`` when the meshes hold the same triangles. ``False`` when their face counts differ,
        or when a face names a vertex outside its own vertex buffer.

    Raises
    ------
    ValueError
        If ``faces_a`` or ``faces_b`` does not hold a whole number of triangles.
    RuntimeError
        If the four arrays are not all on one device.

    Notes
    -----
    The match requires the tolerance to be smaller than half the distance between distinct face
    centroids of ``b``: two faces of ``a`` within tolerance of one face of ``b`` both match it,
    and the meshes compare unequal. Faces with one centroid are the exception: a triangle listed
    several times, or beside its reversed twin, is matched among the nearest centroids, up to
    eight faces sharing one centroid, and the meshes are equal when they list it as often.

    See Also
    --------
    [`meshes_allclose`][ordito.equality.meshes_allclose]
        The stricter comparison, which also matches the vertices one to one.
    [`points_allclose`][ordito.equality.points_allclose]
        The same match for two point sets.

    Examples
    --------
    A square against its copy with the shared diagonal left unwelded:

    ```python
    import warp as wp

    import ordito as od

    corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    vertices = wp.array(corners, dtype=wp.vec3)
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    unwelded = wp.array([corners[k] for k in (0, 1, 2, 0, 2, 3)], dtype=wp.vec3)
    soup = wp.array([3, 4, 5, 1, 2, 0], dtype=wp.int32)
    print(od.equality.triangles_allclose(vertices, faces, unwelded, soup))  # True
    print(od.equality.meshes_allclose(vertices, faces, unwelded, soup))  # False
    ```
    """
    require_same_device(
        vertices_a=vertices_a, faces_a=faces_a, vertices_b=vertices_b, faces_b=faces_b
    )
    _require_triangles(faces_a=faces_a, faces_b=faces_b)
    if faces_b.size != faces_a.size:
        return False
    if faces_a.size == 0:
        return True
    if vertices_a.size == 0 or vertices_b.size == 0:
        # A face names a vertex the empty buffer does not hold.
        return False
    device = vertices_a.device
    n_faces = faces_a.size // 3
    if rtol < _LINKED_RTOL_LIMIT:
        # A match lies within the tolerance, so the barycentres of ``b`` go into hashed cells of
        # about that size and each face of ``a`` looks into the one or two its own falls in.
        corners, heads, links = _linked_cells(vertices_b, n_faces)
        findings = _launch.zeros(2, dtype=wp.int32, device=device)
        unequal, undecided = _launch.view(findings, 0, 1), _launch.view(findings, 1, 2)
        tolerances = (wp.float32(rtol), wp.float32(atol))
        _launch.launch(
            kernel_equality.link_face_centroids,
            dim=n_faces,
            inputs=[vertices_b, faces_b, corners, *tolerances],
            outputs=[heads, links, unequal],
            device=device,
        )
        claimed = _launch.zeros(n_faces, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_equality.claim_linked_triangles,
            dim=n_faces,
            inputs=[
                vertices_a,
                faces_a,
                vertices_b,
                faces_b,
                corners,
                heads,
                links,
                *tolerances,
                claimed,
            ],
            outputs=[unequal, undecided],
            device=device,
        )
        # The answer is a host ``bool``, unless a cell held too many faces to walk.
        different, unknown = read_values(findings, 0, 2)
        if different or not unknown:
            return not different
        del corners, heads, links, claimed
    # Each face of ``a`` claims among the nearest barycentres of ``b``, found by a search that no
    # tolerance troubles.
    unequal = _launch.zeros(1, dtype=wp.int32, device=device)
    centroids_a = _launch.empty(n_faces, dtype=wp.vec3, device=device)
    centroids_b = _launch.empty(n_faces, dtype=wp.vec3, device=device)
    # A match's barycentre lies within a face's own tolerance, so the search looks no farther.
    radii = _launch.empty(n_faces, dtype=wp.float32, device=device)
    tolerances = (wp.float32(rtol), wp.float32(atol))
    for vertices, faces, centroids, reach in (
        (vertices_a, faces_a, centroids_a, radii),
        (vertices_b, faces_b, centroids_b, None),
    ):
        _launch.launch(
            kernel_equality.checked_face_centroids,
            dim=n_faces,
            inputs=[vertices, faces, *tolerances, centroids, reach, unequal],
            device=device,
        )
    candidates = od.neighbors.query_nearest(
        centroids_b,
        centroids_a,
        min(_TIE_CANDIDATES, n_faces),
        max_radius=radii,
        return_distances=False,
    )
    claimed = _launch.zeros(n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_equality.claim_matching_triangles,
        dim=n_faces,
        inputs=[
            vertices_a,
            faces_a,
            vertices_b,
            faces_b,
            candidates,
            *tolerances,
            claimed,
            unequal,
        ],
        device=device,
    )
    # The answer is a host ``bool``.
    return int(read_scalar(unequal, 0)) == 0


def points_allclose(
    points_a: wp.array[wp.vec3],
    points_b: wp.array[wp.vec3],
    *,
    rtol: float = ALLCLOSE_RTOL,
    atol: float = ALLCLOSE_ATOL,
) -> bool:
    """
    Test whether two point sets are equal within a tolerance, up to the order of their points.

    Each point of ``a`` is matched to its nearest point of ``b``. The sets are equal when every
    match lies within ``atol + rtol * |b_point|`` (the Euclidean distance) and no point of ``b`` is
    matched twice, so the match is a bijection.

    Parameters
    ----------
    points_a
        ``(n,)`` points.
    points_b
        ``(n,)`` points.
    rtol
        Relative tolerance on the distance between matched points, against the ``b`` point's
        distance from the origin. Defaults to ``1e-05``.
    atol
        Absolute tolerance on the distance between matched points. Defaults to ``1e-08``.

    Returns
    -------
    bool
        ``True`` when the sets are equal. ``False`` when their sizes differ.

    Raises
    ------
    RuntimeError
        If ``points_a`` and ``points_b`` are not on one device.

    Notes
    -----
    As in [`meshes_allclose`][ordito.equality.meshes_allclose], the tolerance must be smaller than
    half the distance between any two distinct points of ``b``: two points of ``a`` within
    tolerance of one point of ``b`` both match it, and the sets compare unequal. Points of ``b`` at
    one place (bit-equal coordinates) count with their multiplicity: a set holding a point twice
    equals another holding it twice.

    See Also
    --------
    [`meshes_allclose`][ordito.equality.meshes_allclose]
        The same match, with the faces carried through it.
    [`allclose`][ordito.array.allclose]
        Element-wise comparison, for two sets in the same order.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    points = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], dtype=wp.vec3)
    shuffled = wp.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=wp.vec3)
    moved = wp.array([[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [1.1, 0.0, 0.0]], dtype=wp.vec3)
    print(od.equality.points_allclose(points, shuffled))  # True
    print(od.equality.points_allclose(points, moved))  # False
    ```
    """
    require_same_device(points_a=points_a, points_b=points_b)
    if points_b.size != points_a.size:
        return False
    if points_a.size == 0:
        return True
    for linked in (True, False):
        findings = _launch.zeros(2, dtype=wp.int32, device=points_a.device)
        match = _flag_unmatched_points(points_a, points_b, rtol, atol, findings, 1, linked=linked)
        # The answer is a host ``bool``, unless a cell held too many points to walk.
        unequal, undecided = read_values(findings, 0, 2)
        if not unequal:
            return True
        if not undecided:
            break
    rematched = _match_coincident_points(points_a, points_b, match, rtol, atol)
    if rematched is None:
        return False
    # The answer is a host ``bool``.
    return int(read_scalar(rematched[1], 0)) == 0


def _flag_unmatched_points(
    points_a: wp.array[wp.vec3],
    points_b: wp.array[wp.vec3],
    rtol: float,
    atol: float,
    findings: wp.array[wp.int32],
    undecided: int,
    *,
    linked: bool,
) -> odt.Array1dInt32:
    """
    Match each of the ``n > 0`` points of ``a`` to its nearest of ``b``; return the match.

    ``findings[0]`` is raised unless the match is a bijection within tolerance, and
    ``findings[undecided]`` beside it where that has to be asked again without ``linked``. Every
    entry of the returned match is a valid ``b`` index either way.
    """
    device = points_a.device
    n = points_a.size
    tolerances = (wp.float32(rtol), wp.float32(atol))
    hits = _launch.zeros(n, dtype=wp.int32, device=device)
    if linked and rtol < _LINKED_RTOL_LIMIT:
        # A match lies within the tolerance, so the points of ``b`` go into hashed cells of about
        # that size and each point of ``a`` looks into the one or two its ball overlaps.
        corners, heads, links = _linked_cells(points_b, n)
        _launch.launch(
            kernel_equality.link_points,
            dim=n,
            inputs=[points_b, corners, *tolerances],
            outputs=[heads, links],
            device=device,
        )
        match = _launch.empty(n, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_equality.match_linked_points,
            dim=n,
            inputs=[points_a, corners, heads, links, *tolerances],
            outputs=[match, hits, findings, _launch.view(findings, undecided, undecided + 1)],
            device=device,
        )
        return match
    # The default search: the point tree's ``k == 1`` descent below its size gate, the hash grid
    # past it. On a cloud queried against itself the descent took 0.70-0.86x the grid's time up to
    # 1 M points and the grid 0.36x the descent's at 2 M (CUDA).
    match, _distance = od.neighbors.query_nearest(points_b, points_a)
    _launch.launch(
        kernel_equality.flag_unmatched_vertices,
        dim=n,
        inputs=[points_a, points_b, match, *tolerances, hits, findings],
        device=device,
    )
    return match


def _linked_cells(
    points: wp.array[wp.vec3], n: int
) -> tuple[wp.array[wp.float32], wp.array[wp.int32], wp.array[wp.vec4i]]:
    """
    Return the packed box of ``points`` and the empty lists for ``n`` points inside it.

    The lists are the heads, one a slot of a hash table of at least ``n`` slots, and the entries.
    """
    device = points.device
    corners = _launch.full(6, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_chunked,
        dim=kernel_reduce.chunks_1d(points.size),
        inputs=[points, corners],
        device=device,
    )
    # Half ``hash_table_mask``'s slots: a list resolves a collision, where a probe chain would grow.
    heads = _launch.full(
        (kernel_grouping.hash_table_mask(n) + 1) // 2, -1, dtype=wp.int32, device=device
    )
    return corners, heads, _launch.empty(n, dtype=wp.vec4i, device=device)


def _match_coincident_points(
    points_a: wp.array[wp.vec3],
    points_b: wp.array[wp.vec3],
    match: odt.Array1dInt32,
    rtol: float,
    atol: float,
    faces_a: wp.array[wp.int32] | None = None,
    faces_b: wp.array[wp.int32] | None = None,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]] | None:
    """
    Match ``a`` to ``b`` again through ``b``'s coincident points; ``None`` if it has none.

    The nearest-point match sends every point of ``a`` at a place ``b`` holds twice to one of the
    copies. Here each point of ``a`` takes the class of the ``b`` point it matched (``b``'s points
    of bit-equal coordinates), and the members of a class pair off in the order of a signature:
    the sum of a word per incident face, read in classes from that point's corner, which tells a
    seam's copies apart by the faces they carry (no faces: by index). Returns the new match and a
    flag of its own, raised unless the classes agree and the match is a bijection within
    tolerance; the caller's face comparison then decides, so a pairing the signatures got wrong
    can only answer ``False``.
    """
    device = points_a.device
    n = points_a.size
    # Host readback inside ``unique_rows``: the class count decides whether there is anything to
    # pair, on a path only an unequal first match reaches.
    unique, inverse = od.grouping.unique_rows(points_b, return_inverse=True)
    if unique.size == n:
        return None
    signatures_a = signatures_b = None
    if faces_a is not None and faces_b is not None:
        signatures_a = _launch.zeros(n, dtype=wp.uint64, device=device)
        signatures_b = _launch.zeros(n, dtype=wp.uint64, device=device)
        for faces, side_match, signatures in (
            (faces_a, match, signatures_a),
            (faces_b, None, signatures_b),
        ):
            if faces.size > 0:
                _launch.launch(
                    kernel_equality.coincidence_signatures,
                    dim=faces.size // 3,
                    inputs=[faces, inverse, side_match],
                    outputs=[signatures],
                    device=device,
                )
    keys_a, order_a, keys_b, order_b = _launch.carve_typed(
        ((wp.uint64, 2 * n), (wp.int32, 2 * n)) * 2, device
    )
    for side_match, signatures, keys, order in (
        (match, signatures_a, keys_a, order_a),
        (None, signatures_b, keys_b, order_b),
    ):
        _launch.launch(
            kernel_equality.coincidence_keys,
            dim=n,
            inputs=[inverse, side_match, signatures],
            outputs=[keys, order],
            device=device,
        )
        _launch.radix_sort_pairs(keys, order, n)
    rematch = _launch.empty(n, dtype=wp.int32, device=device)
    unequal = _launch.zeros(2, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_equality.pair_coincident_vertices,
        dim=n,
        inputs=[keys_a, order_a, keys_b, order_b],
        outputs=[rematch, unequal],
        device=device,
    )
    hits = _launch.zeros(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_equality.flag_unmatched_vertices,
        dim=n,
        inputs=[points_a, points_b, rematch, wp.float32(rtol), wp.float32(atol), hits, unequal],
        device=device,
    )
    return rematch, unequal


def faces_equal(
    faces_a: wp.array[wp.int32], faces_b: wp.array[wp.int32], *, n_vertices: int | None = None
) -> bool:
    """
    Test whether two face buffers hold the same faces, up to face order and rotation.

    The two buffers index one vertex buffer. They are equal when they hold the same multiset of
    triangles, each compared from its smallest corner: a face may be listed anywhere and start at
    any of its three corners, but its winding counts.

    Parameters
    ----------
    faces_a
        ``(3 * n_faces,)`` flat triangle index buffer.
    faces_b
        ``(3 * n_faces,)`` flat triangle index buffer over the same vertices.
    n_vertices
        Exclusive upper bound on every vertex index, typically the vertex count. A face naming an
        index outside ``[0, n_vertices)`` makes the buffers unequal. When ``None`` (default) the
        bound is read off the two buffers.

    Returns
    -------
    bool
        ``True`` when the faces are equal. ``False`` when the face counts differ.

    Raises
    ------
    ValueError
        If either buffer does not hold a whole number of triangles, or -- when ``n_vertices`` is
        ``None`` -- holds a negative index.
    RuntimeError
        If ``faces_a`` and ``faces_b`` are not on one device.

    See Also
    --------
    [`meshes_allclose`][ordito.equality.meshes_allclose]
        The comparison of two meshes that number their vertices differently.
    [`canonical_faces`][ordito.equality.canonical_faces]
        The form the two buffers are compared in.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 1, 3], dtype=wp.int32)
    rotated = wp.array([1, 3, 2, 2, 0, 1], dtype=wp.int32)
    flipped = wp.array([1, 3, 2, 0, 2, 1], dtype=wp.int32)
    print(od.equality.faces_equal(faces, rotated))  # True
    print(od.equality.faces_equal(faces, flipped))  # False
    ```
    """
    require_same_device(faces_a=faces_a, faces_b=faces_b)
    _require_triangles(faces_a=faces_a, faces_b=faces_b)
    if faces_a.size != faces_b.size:
        return False
    if faces_a.size == 0:
        return True
    if n_vertices is None:
        # The bound sizes the sort keys, so it is read back before anything is keyed.
        n_vertices = max(_index_bound(faces_a), _index_bound(faces_b))
    findings = _launch.zeros(2, dtype=wp.int32, device=faces_a.device)
    return _same_faces(faces_a, None, faces_b, n_vertices, findings)


def _same_faces(
    faces_a: wp.array[wp.int32],
    vertex_map: odt.ArrayNdInt32 | None,
    faces_b: wp.array[wp.int32],
    n_vertices: int,
    findings: wp.array[wp.int32],
) -> bool:
    """
    Test whether ``faces_a`` through ``vertex_map`` and ``faces_b`` hold the same faces.

    Both buffers hold ``n_faces`` faces; an out-of-range corner on either side, or ``findings[0]``
    raised already, answers ``False``. ``findings`` is ``(2,)`` and otherwise zero; ``n_vertices``
    is positive.
    """
    device = faces_a.device
    n_faces = faces_a.size // 3
    bucketed = _buckets_fit(n_faces, n_vertices)
    if bucketed and n_faces > 0:
        # Every face of one side claims an equal one of the other, found among those led by its
        # smallest corner: no order is needed, so nothing is sorted.
        ends, rows = _bucketed_faces(faces_a, vertex_map, n_vertices, findings)
        _launch.launch(
            kernel_equality.claim_canonical_rows,
            dim=n_faces,
            inputs=[faces_b, None, n_vertices, ends, rows, findings],
            device=device,
        )
        del ends, rows
    # Host readback: the answer is a host ``bool``, unless a bucket was too long to walk.
    unequal, unfit = read_values(findings, 0, 2)
    if unequal or n_faces == 0 or (bucketed and not unfit):
        return not unequal
    unequal_rows = _launch.zeros(1, dtype=wp.int32, device=device)
    order_a = _canonical_order(faces_a, vertex_map, n_vertices, unequal_rows)
    order_b = _canonical_order(faces_b, None, n_vertices, unequal_rows)
    _launch.launch(
        kernel_equality.flag_unequal_canonical_rows,
        dim=n_faces,
        inputs=[faces_a, vertex_map, order_a, faces_b, None, order_b, n_vertices, unequal_rows],
        device=device,
    )
    return int(read_scalar(unequal_rows, 0)) == 0


def canonical_faces(
    faces: wp.array[wp.int32], *, n_vertices: int | None = None
) -> wp.array[wp.int32]:
    """
    Faces rotated to start at their smallest corner, in lexicographic order.

    Two face buffers over one vertex buffer hold the same faces, up to face order and the corner
    each face starts at, exactly when their canonical forms are equal element for element. The
    rotation keeps each face's winding, so a face and its reversed twin stay distinct.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    n_vertices
        Exclusive upper bound on every vertex index, typically the vertex count. When given it is
        trusted rather than checked, which skips a reduction over ``faces`` and its host readback:
        a bound at or below an index leaves that face out of order. When ``None`` (default) the
        indices are validated and the bound read off them.

    Returns
    -------
    wp.array[wp.int32]
        ``(3 * n_faces,)`` flat buffer of the same faces, each rotated to start at its smallest
        corner, in ascending lexicographic order of their rows.

    Raises
    ------
    ValueError
        If ``faces`` does not hold a whole number of triangles, or -- when ``n_vertices`` is
        ``None`` -- holds a negative index.

    See Also
    --------
    [`faces_equal`][ordito.equality.faces_equal]
        The comparison of two buffers through this form.
    [`unique_faces`][ordito.grouping.unique_faces]
        Deduplication of faces regardless of winding.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([3, 1, 2, 2, 0, 1], dtype=wp.int32)
    print(od.equality.canonical_faces(faces).numpy().tolist())  # [0, 1, 2, 1, 2, 3]
    ```
    """
    _require_triangles(faces=faces)
    if faces.size == 0:
        return _launch.empty(0, dtype=wp.int32, device=faces.device)
    if n_vertices is None:
        # The bound sizes the sort keys, so it is read back before anything is keyed.
        n_vertices = _index_bound(faces)
    return _canonical_faces(faces, n_vertices)


def _canonical_faces(faces: wp.array[wp.int32], n_vertices: int) -> wp.array[wp.int32]:
    """
    Return [`canonical_faces`][ordito.equality.canonical_faces] of the non-empty ``faces``.

    A counting sort by the first corner and a rank within its few rows, or the radix sort of
    ``_canonical_order`` where that will not do.
    """
    device = faces.device
    n_faces = faces.size // 3
    out_faces = _launch.empty(3 * n_faces, dtype=wp.int32, device=device)
    if _buckets_fit(n_faces, n_vertices):
        findings = _launch.zeros(2, dtype=wp.int32, device=device)
        ends, rows = _bucketed_faces(faces, None, n_vertices, findings)
        _launch.launch(
            kernel_equality.rank_canonical_rows,
            dim=n_vertices,
            inputs=[ends, rows],
            outputs=[_launch.view_as(out_faces, wp.vec3i)],
            device=device,
        )
        # Host readback: a bucket too long to walk, or an index past the bound taken on trust,
        # leaves the call to the sort.
        if not any(read_values(findings, 0, 2)):
            return out_faces
        del ends, rows
    order = _canonical_order(faces, None, n_vertices, None)
    _launch.launch(
        kernel_equality.emit_canonical_faces,
        dim=n_faces,
        inputs=[faces, None, n_vertices, order, out_faces],
        device=device,
    )
    return out_faces


def _buckets_fit(n_faces: int, n_vertices: int) -> bool:
    """Whether a table over the vertices is in proportion to the faces it would bucket."""
    return 0 < n_vertices <= 4 * n_faces + 1024


def _bucketed_faces(
    faces: wp.array[wp.int32],
    vertex_map: odt.ArrayNdInt32 | None,
    n_vertices: int,
    findings: wp.array[wp.int32],
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Gather the canonical rows of the non-empty ``faces`` by their first corner: ``(ends, rows)``.

    ``rows`` holds each row's last two corners in the slots of its first, ``ends`` those buckets'
    ends. ``findings[0]`` is raised by a corner out of range, whose face is left out, and
    ``findings[1]`` by a bucket too long to walk, which is for a sort instead.
    """
    device = faces.device
    n_faces = faces.size // 3
    ends = _launch.zeros(n_vertices + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_equality.count_canonical_rows,
        dim=n_faces,
        inputs=[faces, vertex_map, n_vertices, ends, findings],
        device=device,
    )
    starts = _launch.view(ends, 1, n_vertices + 1)
    _launch.array_scan(starts, out_array=starts, inclusive=True)
    rows = _launch.empty(2 * n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_equality.scatter_canonical_rows,
        dim=n_faces,
        inputs=[faces, vertex_map, n_vertices, ends, rows],
        device=device,
    )
    return ends, rows


def _canonical_order(
    faces: wp.array[wp.int32],
    vertex_map: odt.ArrayNdInt32 | None,
    n_vertices: int,
    invalid: wp.array[wp.int32] | None,
) -> wp.array[wp.int32]:
    """
    Return the faces in canonical order: sorted position ``i`` holds canonical row ``i``'s face.

    ``faces`` is non-empty and its rows are ``kernels/equality.canonical_corner_triple`` of them
    through ``vertex_map`` (``None`` for the identity). ``invalid`` (or ``None``) has ``invalid[0]``
    raised by a corner outside ``[0, n_vertices)``, which a map reads as ``0``. One radix sort while
    three indices below ``n_vertices`` pack into 64 bits (``n_vertices`` up to ``2 ** 21``). Past
    that, a least-significant-digit pair of stable sorts: the last two corners packed into one key,
    then the leading corner alone.
    """
    device = faces.device
    n_faces = faces.size // 3
    base = max(n_vertices, 1)
    whole_row = base**3 <= 1 << 64
    index_bits = _launch.key_bits(base)
    keys, order = _launch.sort_buffers(n_faces, wp.uint64, device)
    _launch.launch(
        kernel_equality.canonical_face_keys,
        dim=n_faces,
        inputs=[faces, vertex_map, n_vertices, int(whole_row), keys, order, invalid],
        device=device,
    )
    if whole_row:
        end_bit = _launch.key_bits(base**3)
        _launch.radix_sort_pairs(keys, order, count=n_faces, end_bit=end_bit)
        return order
    _launch.radix_sort_pairs(keys, order, count=n_faces, end_bit=32 + index_bits)
    leading, leading_order = _launch.sort_buffers(n_faces, wp.int32, device)
    _launch.launch(
        kernel_equality.leading_corner_keys,
        dim=n_faces,
        inputs=[faces, vertex_map, n_vertices, order, leading, leading_order],
        device=device,
    )
    _launch.radix_sort_pairs(leading, leading_order, count=n_faces, end_bit=index_bits)
    return leading_order


def rows_equal(rows_a: odt.Array2dInt32, rows_b: odt.Array2dInt32) -> bool:
    """
    Test whether two tables hold the same integer rows, up to the order of the rows.

    The tables are equal when they hold the same multiset of rows; the order of the entries within
    a row counts. For a row whose entries are unordered (an undirected edge), sort each row first
    ([`sort_rows`][ordito.array.sort_rows]).

    Parameters
    ----------
    rows_a
        ``(n, k)`` table of ``int32`` rows.
    rows_b
        ``(n, k)`` table of ``int32`` rows.

    Returns
    -------
    bool
        ``True`` when the tables hold the same rows. ``False`` when their shapes differ.

    Raises
    ------
    RuntimeError
        If ``rows_a`` and ``rows_b`` are not on one device.

    See Also
    --------
    [`faces_equal`][ordito.equality.faces_equal]
        The triangle form, which also ignores the corner each face starts at.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    edges = wp.array([[0, 1], [1, 2], [2, 0]], dtype=wp.int32)
    reordered = wp.array([[2, 0], [0, 1], [1, 2]], dtype=wp.int32)
    reversed_edge = wp.array([[0, 2], [0, 1], [1, 2]], dtype=wp.int32)
    print(od.equality.rows_equal(edges, reordered))  # True
    print(od.equality.rows_equal(edges, reversed_edge))  # False
    ```
    """
    require_same_device(rows_a=rows_a, rows_b=rows_b)
    if tuple(rows_a.shape) != tuple(rows_b.shape):
        return False
    n_rows, width = int(rows_a.shape[0]), int(rows_a.shape[1])
    if n_rows == 0 or width == 0:
        return True
    # Every row of one side claims an equal one of the other, found among those sharing its first
    # entry's low bits: the rows of an index table share few with as many buckets as a quarter of
    # the rows.
    device = rows_a.device
    mask = (1 << (n_rows // 4).bit_length()) - 1
    ends, claimed, findings = _launch.carve_typed(
        ((wp.int32, mask + 2), (wp.int32, n_rows), (wp.int32, 2)), device, zeroed=True
    )
    _launch.launch(
        kernel_equality.count_rows, dim=n_rows, inputs=[rows_a, mask, ends, findings], device=device
    )
    starts = _launch.view(ends, 1, mask + 2)
    _launch.array_scan(starts, out_array=starts, inclusive=True)
    bucketed = odt.empty_2d((n_rows, width), wp.int32, device=device)
    _launch.launch(
        kernel_equality.scatter_rows,
        dim=n_rows,
        inputs=[rows_a, mask, ends, bucketed],
        device=device,
    )
    _launch.launch(
        kernel_equality.claim_rows,
        dim=n_rows,
        inputs=[rows_b, mask, ends, bucketed, claimed, findings],
        device=device,
    )
    # Host readback: the answer is a host ``bool``, unless a bucket was too long to walk.
    unequal_rows, unfit = read_values(findings, 0, 2)
    if unequal_rows or not unfit:
        return not unequal_rows
    del ends, starts, claimed, findings, bucketed
    order_a = _lexicographic_row_order(rows_a)
    order_b = _lexicographic_row_order(rows_b)
    unequal = _launch.zeros(1, dtype=wp.int32, device=rows_a.device)
    _launch.launch(
        kernel_equality.flag_unequal_ordered_rows,
        dim=(n_rows, width),
        inputs=[rows_a, order_a, rows_b, order_b, unequal],
        device=rows_a.device,
    )
    # The answer is a host ``bool``.
    return int(read_scalar(unequal, 0)) == 0


def _lexicographic_row_order(rows: odt.Array2dInt32) -> wp.array[wp.int32]:
    """
    Return the permutation listing the non-empty ``rows`` in ascending lexicographic order.

    One stable radix sort per column, last column first (least significant digit first), each
    carrying the permutation so far; ``int32`` keys sort by sign, so negative entries order too.
    """
    device = rows.device
    n_rows, width = int(rows.shape[0]), int(rows.shape[1])
    keys, order = _launch.sort_buffers(n_rows, wp.int32, device)
    previous: wp.array[wp.int32] | None = None
    spare = _launch.empty(2 * n_rows, dtype=wp.int32, device=device)
    for column in range(width - 1, -1, -1):
        _launch.launch(
            kernel_equality.column_keys,
            dim=n_rows,
            inputs=[rows, column, previous, keys, order],
            device=device,
        )
        _launch.radix_sort_pairs(keys, order, count=n_rows)
        previous, order, spare = order, spare, order
    assert previous is not None
    return previous


def partitions_equal(labels_a: wp.array[wp.int32], labels_b: wp.array[wp.int32]) -> bool:
    """
    Test whether two labellings induce the same partition, up to the names of the labels.

    Item ``i`` carries label ``labels_a[i]`` in one labelling and ``labels_b[i]`` in the other.
    The partitions are equal when two items share a label in one exactly when they share a label in
    the other: the labels correspond one to one, whatever their values.

    Parameters
    ----------
    labels_a
        ``(n,)`` label of each item.
    labels_b
        ``(n,)`` label of each item.

    Returns
    -------
    bool
        ``True`` when the partitions are equal. ``False`` when the lengths differ.

    Raises
    ------
    RuntimeError
        If ``labels_a`` and ``labels_b`` are not on one device.

    Notes
    -----
    The partitions are equal exactly when every label of one labelling meets a single label of
    the other, both ways. Labels in ``[0, n)`` are checked in linear time through a table over them;
    any others take two sorts of the items' label pairs.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    labels = wp.array([0, 0, 1, 2, 2], dtype=wp.int32)
    renamed = wp.array([7, 7, 3, 5, 5], dtype=wp.int32)
    merged = wp.array([7, 7, 3, 3, 3], dtype=wp.int32)
    print(od.equality.partitions_equal(labels, renamed))  # True
    print(od.equality.partitions_equal(labels, merged))  # False
    ```
    """
    require_same_device(labels_a=labels_a, labels_b=labels_b)
    if labels_b.size != labels_a.size:
        return False
    if labels_a.size == 0:
        return True
    device = labels_a.device
    n = labels_a.size
    # An item of each label, in a table over the labels: every item must share both its labels with
    # them. Component and index labels are below the item count, any others take the sorts below.
    items = odt.empty_2d((2, n), wp.int32, device=device)
    findings = _launch.zeros(2, dtype=wp.int32, device=device)
    for kernel in (kernel_equality.label_representatives, kernel_equality.check_representatives):
        _launch.launch(kernel, dim=n, inputs=[labels_a, labels_b, items, findings], device=device)
    # Host readback: the answer is a host ``bool``, unless a label had no slot.
    apart, unlisted = read_values(findings, 0, 2)
    if apart or not unlisted:
        return not apart
    del items
    # The partitions are equal when every ``a`` label meets one ``b`` label and every ``b`` label
    # one ``a`` label: each holds when no run of one label in the pairs sorted by it holds two
    # distinct pairs. Two sorts of packed pairs, ``a`` major then ``b`` major, each checked by a
    # pass over its neighbours, raise one flag, read once; nothing reads the sorts' payloads.
    keys_ab, order_ab, keys_ba, order_ba, unequal = _launch.carve_typed(
        (
            (wp.uint64, 2 * n),
            (wp.int32, 2 * n),
            (wp.uint64, 2 * n),
            (wp.int32, 2 * n),
            (wp.int32, 1),
        ),
        device,
    )
    _launch.launch(
        kernel_equality.label_pair_keys,
        dim=n,
        inputs=[labels_a, labels_b],
        outputs=[keys_ab, unequal],
        device=device,
    )
    _launch.radix_sort_pairs(keys_ab, order_ab, count=n)
    _launch.launch(
        kernel_equality.check_pairs_and_swap_keys,
        dim=n,
        inputs=[keys_ab, labels_a, labels_b, keys_ba, unequal],
        device=device,
    )
    _launch.radix_sort_pairs(keys_ba, order_ba, count=n)
    _launch.launch(kernel_equality.check_pairs, dim=n, inputs=[keys_ba, unequal], device=device)
    # The answer is a host ``bool``.
    return int(read_scalar(unequal, 0)) == 0


def _require_triangles(**named: wp.array[wp.int32]) -> None:
    """Raise ``ValueError`` unless every named buffer holds a whole number of triangles."""
    for name, faces in named.items():
        if faces.size % 3:
            raise ValueError(
                f"{name} must hold a whole number of triangles, got {faces.size} indices"
            )


def _index_bound(faces: wp.array[wp.int32]) -> int:
    """One past the largest index of the non-empty ``faces``, which must hold no negative one."""
    # A reduction with a host readback: the bound sizes the sort keys.
    return checked_index_bound(*index_extrema(faces), "faces")
