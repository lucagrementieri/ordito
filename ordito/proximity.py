"""
Queries that ask where a point stands relative to a triangle mesh.

Three answers, in increasing order of what they need from the mesh:
[`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh] and
[`normals_at_closest_faces`][ordito.proximity.normals_at_closest_faces] need only a surface;
[`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh] needs a consistent winding
to give the distance a sign; and [`winding_number`][ordito.proximity.winding_number] needs neither
watertightness nor manifoldness, which is why it is the robust inside test on damaged input.
[`containing_faces_2d`][ordito.proximity.containing_faces_2d] is the planar case -- point location
in a 2D triangulation -- and
[`query_mesh_aabb_with_offsets`][ordito.proximity.query_mesh_aabb_with_offsets] is
the low-level box query the others are built over.

Everything here takes raw ``(vertices, faces)`` buffers. The queries phrased the other way round --
*how far away* the surface is rather than *where* it is, all taking a prebuilt ``wp.Mesh`` and a set
of points to measure at -- live in [`ordito.visibility`][ordito.visibility]: ambient occlusion and
obscurance outward, shape diameter and thickness inward, and the maximal tangent sphere in every
direction at once.

Everything signed here, plus [`contains_points`][ordito.ray.contains_points], follows Warp's SDF
sign convention: outside positive, inside negative. Trimesh's ``signed_distance`` uses the opposite
sign.

Point-set acceleration structures (``wp.Bvh`` / ``wp.HashGrid``) and raw neighbor queries live in
[`ordito.neighbors`][ordito.neighbors]; axis-aligned bounding boxes in
[`ordito.bounds`][ordito.bounds].
"""

from __future__ import annotations

import math
from typing import Literal, cast, overload

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    CROP_SHARE,
    closest_face_seeds,
    closest_faces_in_runs,
    crop_to_overlap,
    inside_by_crossings,
    lattice_signed_distance,
    mesh_id,
    mesh_lattice_signed_distance,
    offsets_buffer,
    point_tree,
    ray_crossings,
    read_scalar,
    read_values,
    require_nonempty_mesh,
    require_same_device,
    scan_count,
    search_order,
    search_order_and_spread,
    searched_mesh,
    searches_face_runs,
    signed_distance_in_runs,
)
from ordito.config import is_deterministic
from ordito.constants import INT64_MAX, TILE_1D
from ordito.kernels import neighbors as kernel_neighbors
from ordito.kernels import proximity as kernel_proximity
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

# Elements per thread for the two *per-query* lane-free reductions here (solid-angle sum, packed
# support argmax). Unlike a global reduction, these have one accumulator per query, so the query
# dimension already supplies the parallelism and a short slice only multiplies the atomic traffic.
# This is not a sensitive knob: the optimum is flat over a fairly wide range.
ITEMS_PER_QUERY_SLICE = 128

# Few queries starve those two reductions instead (the tiled winding number runs below 128 queries,
# and a tangent-sphere call often leaves a handful of escaped rays), so on CUDA their slices grow
# toward ``QUERY_SLICE_FILL_THREADS`` threads, none shorter than ``QUERY_SLICE_MIN`` elements
# (``kernels/array.RegisterBlockedTable.slice_count``).
QUERY_SLICE_FILL_THREADS = 1 << 15
QUERY_SLICE_MIN = 32

# The threads that share the strips of ``_winding_number_by_rays``' open edges, and the fewest
# strips a thread takes.
_RAY_SLICE_THREADS = 1 << 17
_RAY_STRIPS_PER_SLICE = 64

# Queries, and queries times faces, from which ``winding_number`` goes by rays and not by a sum over
# the triangles. Level (2026-12-30) at 2.5e7 pairs on 5 000 faces and 1.2e7 from 16 000 to 0.87 M,
# and at six queries on ``lucy``; on the CPU, whose sum is two orders slower a pair, at 1.5e4 to
# 6e4 pairs and two or three queries.
_WINDING_RAYS_FROM_QUERIES = 6
_WINDING_RAYS_FROM_PAIRS_CUDA = 1 << 24
_WINDING_RAYS_FROM_PAIRS_CPU = 1 << 15

# On CUDA a winding-signed distance is found as the closest distance and the exact winding number,
# each by its own method (``_signed_distance_by_winding``), at the accuracy
# ``kernels/proximity.WINDING_DOUBT`` was measured at or a finer one. Against Warp's one walk, which
# finds both (2026-12-30, split / one walk with its build): 0.08-0.4x at a million points on meshes
# of 5 000 faces to 28 M. Beside a mesh the caller holds, 0.07-1.0x, but 1.2-2.4x on ``lucy`` below
# 10 000 near points, where the pass over the faces is most of the call: from a point in so many
# faces.
_WINDING_SPLIT_ACCURACY = 2.0
_WINDING_SPLIT_HELD_FACES_PER_QUERY = 1 << 13

# When a parity-signed distance takes its signs from ``inside_by_crossings`` on CUDA, and its walk
# finds the distance alone. With them / with the vote in the walk, held mesh, RTX 5090, 2026-12-31:
# at 10 000, 100 000 and 1 M near points ``sphere_large`` 0.51, 0.37 and 0.37x, ``dragon`` 0.75,
# 0.57 and 0.48x, but ``bunny`` 1.08, 0.66 and 0.62x and ``saddle_graded`` 1.38, 1.0 and 0.86x;
# ``lucy`` 1.16, 0.98 and 0.81x, whose pass over the faces is long.
_PARITY_SPLIT_POINTS_CUDA = 1 << 16
_PARITY_SPLIT_PAIRS_CUDA = 1 << 30
_PARITY_SPLIT_FACES_PER_POINT_CUDA = 1 << 10

# Fallback first search radius for
# [`closest_point_on_edges`][ordito.proximity.closest_point_on_edges], as a fraction of the
# ``max_dist`` its deepening loop is capped at, taken only when the kernel's seeding descent
# (``kernels/proximity.edge_seed_radius``) returns no number. The descent's nearest-edge distance
# is the first radius otherwise, so the first scan usually certifies.
_EDGE_INITIAL_RADIUS_SCALE = 0.01

# Smallest positive normal float32, used as the floor on
# [`mesh_to_mesh_distance`][ordito.proximity.mesh_to_mesh_distance]'s seeded running minimum: two
# touching meshes give an ``upper_bound`` of ``0``, and a limit of ``0`` would prune every candidate
# including the zero-gap pair that achieves the answer.
_MIN_POSITIVE_FLOAT32 = 1.1754943508222875e-38

# Query points to draw from mesh A when deriving ``mesh_to_mesh_distance``'s own upper bound: the
# first corner of every ``n_faces_a // _BOUND_SAMPLE_TARGET``-th face. The bound only has to be an
# upper bound -- it seeds the broad phase's prune limit and nothing else -- so a *subsample* of A's
# surface is as correct as all of it and merely looser, and the whole question is what a looser
# bound costs the traversal it is paying for.
#
# Face corners rather than vertices, because a vertex no face references is not a point of A's
# surface: a stray one near B gave a bound below the answer, and the walk then pruned the pair that
# achieves it and returned ``inf``. A stride, not a random draw: it is deterministic and needs no
# RNG, and a pathological face ordering can only make the bound looser, never wrong.
_BOUND_SAMPLE_TARGET = 16_384

# Points per side of the brute-force corner sample that caps those bound queries' ``max_dist``.
# Its only job is to be *some* surface-to-surface distance not far above the answer: an unbounded
# closest-point query from a point far from B walks most of B's BVH, and on the largest scan mesh
# that was nearly half the call. The brute force is ``_SEED_SAMPLE_TARGET ** 2`` pair tests, which
# is negligible here, and a larger sample tightens a cap that is already within a few tens of
# percent of the answer.
_SEED_SAMPLE_TARGET = 1024

# Faces in the two meshes together from which ``mesh_to_mesh_distance`` first drops those too far
# from the other mesh's box to matter: with B's tree built inside the call, and with one handed in,
# which leaves the crop only the walk to save. New/old on CUDA, 2026-12-28: at 1.3 M faces 0.93-1.3x
# and 2.6x with a tree, at 2.2 M 0.45-0.83x and 2.16x, under 200 k 1.1-3.2x.
_CROP_FROM_FACES = 1 << 20
_CROP_FROM_FACES_WITH_TREE = 1 << 23

# The share of B's faces up to which a tree over the kept ones replaces the caller's.
_CROP_SHARE_WITH_TREE = 1.0 / 16.0

# Ray-origin offset *below* the surface along the inward normal, as a fraction of the query AABB
# diagonal: without it the cone's own starting triangle is the nearest hit for every ray.
_SDF_SURFACE_OFFSET = 1e-4

# [`containing_faces_2d`][ordito.proximity.containing_faces_2d]'s candidate search radius, as a
# fraction of the triangulation's bounding-box diagonal, and the barycentric slack that then decides
# containment. The radius only has to exceed the float32 rounding of a closest-point query on a flat
# mesh, and being generous costs only BVH descent on queries that land outside; the sign test
# classifies, so the two are not a precision trade-off.
_CONTAINMENT_SEARCH_SCALE = wp.float32(1e-3)
_CONTAINMENT_BARYCENTRIC_EPS = wp.float32(1e-6)


@overload
def closest_point_on_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    mesh: wp.Mesh | None = None,
    return_barycentric: Literal[False] = False,
) -> tuple[wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32]]: ...


@overload
def closest_point_on_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    mesh: wp.Mesh | None = None,
    return_barycentric: Literal[True],
) -> tuple[wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32], wp.array[wp.vec3]]: ...


def closest_point_on_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    mesh: wp.Mesh | None = None,
    return_barycentric: bool = False,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32], wp.array[wp.vec3]]
):
    """
    For each query point, find the closest point on any triangle of the mesh.

    Distances are unsigned Euclidean lengths in ``float32``. Where several faces are equally near,
    as around the vertex a point is nearest to, any one of them is reported.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index array.
        A ``wp.Mesh`` built internally aliases these buffers rather than copying them;
        do not mutate them for the duration of the call.
    points
        ``(m,)`` query positions in space.
    max_dist
        Maximum search radius per query. Faces farther than this are ignored.
        When ``None``, the search is
        unbounded, which finds the same closest point as any radius at least as long as the
        diagonal of the box enclosing the mesh and the query points.
    mesh
        A ``wp.Mesh`` already built over ``vertices`` and ``faces``, to spare the clone and BVH
        build this otherwise pays on every call. Purely an optimization: the distances are the same
        up to rounding either way, though of equally near faces another may be reported. It is not
        checked against ``vertices`` / ``faces`` -- passing a mesh over *different* geometry
        silently answers for that geometry, since only ``mesh`` is queried.
        [`Trimesh.warp_mesh`][ordito.mesh.Trimesh.warp_mesh] is a cached property and is what to
        pass.
    return_barycentric
        When ``True``, also return each closest point's barycentric coordinates in its triangle.

    Returns
    -------
    closest
        ``(m,)`` closest point on the mesh surface for each query.
    distance
        ``(m,)`` unsigned distance from each query to its closest surface point.
    triangle_id
        ``(m,)`` index of the triangle containing each closest point, or ``-1``
        when no face lies within ``max_dist``.
    barycentric
        ``(m,)`` weights of each closest point on its triangle's three corners, in the order
        ``faces`` lists them, so ``closest`` is their weighted sum
        ([`barycentric_to_points`][ordito.triangles.barycentric_to_points]); ``(0, 0, 0)`` where
        ``triangle_id`` is ``-1``. Only with ``return_barycentric=True``.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces``, ``points`` and ``mesh`` are not all on one device.

    Examples
    --------
    From a point ``1.5`` outside a unit cube the closest surface point is straight across on the
    ``x = 0.5`` face; from the centre every face is ``0.5`` away:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    points = wp.array([[2.0, 0.1, 0.2], [0.0, 0.0, 0.0]], dtype=wp.vec3)
    closest, distances, triangle_ids = od.proximity.closest_point_on_mesh(vertices, faces, points)
    print(closest.numpy()[0].round(3))  # [0.5 0.1 0.2]
    print(distances.numpy().tolist())  # [1.5, 0.5]
    _, _, triangle_ids = od.proximity.closest_point_on_mesh(vertices, faces, points, max_dist=1.0)
    print(triangle_ids.numpy()[0])  # -1
    ```

    The barycentric coordinates locate the closest point within its triangle; they sum to one and
    reproduce the point:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    points = wp.array([[2.0, 0.1, 0.2]], dtype=wp.vec3)
    closest, _, triangle_ids, weights = od.proximity.closest_point_on_mesh(
        vertices, faces, points, return_barycentric=True
    )
    corners = vertices.numpy()[faces.numpy().reshape(-1, 3)[triangle_ids.numpy()[0]]]
    print(round(float(weights.numpy()[0].sum()), 5))  # 1.0
    print((weights.numpy()[0] @ corners).round(3))  # [0.5 0.1 0.2]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, points=points, mesh=mesh)
    device = vertices.device
    m = points.size
    n_faces = faces.size // 3
    if m == 0:
        empty = (
            _launch.empty(0, dtype=wp.vec3, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
        )
        if return_barycentric:
            return (*empty, _launch.empty(0, dtype=wp.vec3, device=device))
        return empty
    if n_faces == 0:
        nan = float("nan")
        out_closest = _launch.full(m, wp.vec3(nan, nan, nan), dtype=wp.vec3, device=device)
        out_distance = _launch.full(m, float("inf"), dtype=wp.float32, device=device)
        out_face = _launch.full(m, -1, dtype=wp.int32, device=device)
        if return_barycentric:
            out_weights = _launch.zeros(m, dtype=wp.vec3, device=device)
            return out_closest, out_distance, out_face, out_weights
        return out_closest, out_distance, out_face

    out_closest = _launch.empty(m, dtype=wp.vec3, device=device)
    out_distance = _launch.empty(m, dtype=wp.float32, device=device)
    out_face = _launch.empty(m, dtype=wp.int32, device=device)
    out_weights = _launch.empty(m, dtype=wp.vec3, device=device) if return_barycentric else None
    if mesh is None and searches_face_runs(m, n_faces, device):
        closest_faces_in_runs(
            vertices,
            faces,
            points,
            out_distance,
            out_face,
            out_closest,
            out_weights,
            max_dist=max_dist,
        )
        if out_weights is not None:
            return out_closest, out_distance, out_face, out_weights
        return out_closest, out_distance, out_face
    # The order is chosen before the mesh is built, so the read it may take waits on no build.
    order, spread = search_order_and_spread(points, n_faces)
    if mesh is None:
        require_nonempty_mesh(faces, "closest_point_on_mesh")
    if max_dist is None:
        max_dist = math.inf

    mesh, tree = searched_mesh(vertices, faces, mesh, m, in_place="closest")
    lanes = _launch.walk_lanes(m, device, tree_items=spread)
    if mesh is not None and tree is None and wp.get_device(device).is_cuda:
        _launch.launch(
            kernel_proximity.closest_point_on_mesh_in_place,
            dim=m * lanes,
            inputs=[
                mesh.id,
                points,
                wp.float32(max_dist),
                order,
                wp.int32(lanes),
                out_closest,
                out_distance,
                out_face,
                out_weights,
            ],
            device=device,
        )
        if out_weights is not None:
            return out_closest, out_distance, out_face, out_weights
        return out_closest, out_distance, out_face
    seeds = closest_face_seeds((mesh, tree, points, order), max_dist=max_dist)
    _launch.launch(
        kernel_proximity.closest_point_on_mesh,
        dim=m * lanes,
        inputs=[
            mesh_id(mesh),
            tree,
            points,
            wp.float32(max_dist),
            order,
            wp.int32(lanes),
            seeds,
            out_closest,
            out_distance,
            out_face,
            out_weights,
        ],
        device=device,
    )
    if out_weights is not None:
        return out_closest, out_distance, out_face, out_weights
    return out_closest, out_distance, out_face


def closest_point_on_edges(
    vertices: wp.array[wp.vec3],
    edges: odt.Array2dInt32,
    queries: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    bvh: wp.Bvh | None = None,
) -> tuple[wp.array[wp.vec3], wp.array[wp.float32], wp.array[wp.int32]]:
    """
    For each query point, find the closest point on any edge of an edge set.

    The **wireframe** counterpart of
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]: same return triple, same
    ``max_dist`` semantics, but the geometry is a set of segments rather than a surface. That is the
    query a crease set, a seam, a boundary rim or a feature curve wants -- all four are already
    produced as an edge array by [`ordito.seams`][ordito.seams],
    [`ordito.boundary`][ordito.boundary] and [`ordito.edges`][ordito.edges].

    Parameters
    ----------
    vertices
        ``(n,)`` positions the edges index.
    edges
        ``(n_edges, 2)`` vertex-index pairs. Order within a pair is irrelevant, and
        edges may share vertices or repeat.
    queries
        ``(m,)`` query positions in space.
    max_dist
        Maximum search distance per query; an edge farther than this is ignored and the query
        reports a miss. When ``None``, derived from the box enclosing ``vertices`` and ``queries``,
        which no real query can exceed.
    bvh
        A ``wp.Bvh`` already built over this edge set's per-edge boxes, to spare the bounds pass and
        the build. Purely an optimization -- and, as with
        [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]'s ``mesh``, it is not
        checked against ``vertices`` / ``edges``: a BVH over a *different* edge set silently answers
        for the boxes it holds while the distances are computed from these vertices.

    Returns
    -------
    closest
        ``(m,)`` closest point on the edge set for each query.
    distance
        ``(m,)`` unsigned distance from each query to that point.
    edge_id
        ``(m,)`` row of ``edges`` the closest point lies on, or ``-1`` when no edge lies within
        ``max_dist``.

    Raises
    ------
    TypeError
        If ``edges`` is not a rank-2 ``wp.int32`` array.
    ValueError
        If ``edges`` does not have two columns.
    RuntimeError
        If ``vertices``, ``edges``, ``queries`` and ``bvh`` are not all on one device.

    Notes
    -----
    A miss reports the query point itself and ``max_dist``, alongside the ``-1`` id -- the same
    convention [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh] uses, so the two
    are interchangeable in a caller that only reads the id.

    The traversal is iterative deepening over a per-edge-box BVH and is **exact**, not a broad-phase
    approximation: a scan of the cube of half-extent ``r`` about a query enumerates every edge whose
    closest point lies within ``r``, so a best distance under ``r`` certifies the answer. The
    tempting shortcut -- one degenerate ``(a, b, b)`` triangle per edge, queried with
    ``wp.mesh_query_point_no_sign`` -- does **not** work: Warp's closest-point query never returns
    a triangle collapsed onto a segment, on either device (a triangle collapsed onto a single
    point ``(a, a, a)`` *is* returned; only the segment shape is lost).

    See Also
    --------
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]
        The surface form. On a closed mesh its answer is never farther than this one's.
    [`ordito.polyline.polyline_point_distance`][ordito.polyline.polyline_point_distance]
        The same computation for an *ordered* chain, where the segments are consecutive vertices and
        no index structure is built.

    Examples
    --------
    The four sides of a unit square, queried from above it and from its right:

    ```python
    import warp as wp

    import ordito as od

    corners = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]]
    vertices = wp.array(corners, dtype=wp.vec3)
    edges = wp.array([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=wp.int32)
    queries = wp.array([[0.5, 2.0, 0.0], [3.0, 0.5, 0.0]], dtype=wp.vec3)
    closest, distances, edge_ids = od.proximity.closest_point_on_edges(vertices, edges, queries)
    print(edge_ids.numpy().tolist())  # [2, 1]
    print(distances.numpy().tolist())  # [1.0, 2.0]
    print(closest.numpy()[0])  # [0.5 1.  0. ]
    ```
    """
    require_same_device(vertices=vertices, edges=edges, queries=queries, bvh=bvh)
    device = vertices.device
    odt.ensure_edge_pairs(edges, "edges")
    m = queries.size
    n_edges = int(edges.shape[0])

    if m == 0:
        return (
            _launch.empty(0, dtype=wp.vec3, device=device),
            _launch.empty(0, dtype=wp.float32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
        )
    if n_edges == 0:
        return (
            _launch.clone(queries),
            _launch.full(m, float("inf"), dtype=wp.float32, device=device),
            _launch.full(m, -1, dtype=wp.int32, device=device),
        )

    # The scene box bounds each query's *complete* search radius, so a query outside the geometry
    # still terminates exactly rather than growing to ``max_dist``. It and, with no ``max_dist``,
    # the default limit (the diagonal of the box enclosing ``vertices`` and ``queries``) are taken
    # in the kernel from one twelve-slot corner buffer (``vertices`` first, ``queries`` second),
    # so neither is read back. With a limit given, only the vertex box is reduced. Without a
    # ``bvh`` the per-edge boxes it is built from are formed in the same launch.
    # The order is chosen first, so the read it may take waits on no launch of this call.
    order = search_order(queries, sampled_on_cuda=kernel_proximity.SAMPLED_ORDER_ON_CUDA)
    corners = _launch.full(12, math.inf, dtype=wp.float32, device=device)
    n_query_chunks = kernel_reduce.chunks_1d(m) if max_dist is None else 0
    n_bounds = n_edges if bvh is None else 0
    lower = upper = None
    if bvh is None:
        lower, upper = _launch.carve(wp.vec3, [n_edges, n_edges], device)
    _launch.launch(
        kernel_proximity.edge_bounds_and_scene_box,
        dim=n_bounds + kernel_reduce.chunks_1d(vertices.size) + n_query_chunks,
        inputs=[vertices, edges, queries, wp.int32(n_query_chunks)],
        outputs=[lower, upper, corners],
        device=device,
    )
    if bvh is None:
        assert lower is not None
        assert upper is not None
        if wp.get_device(device).is_cpu:
            leaf_size = kernel_proximity.EDGE_BVH_LEAF_SIZE_CPU
        elif n_edges >= kernel_proximity.EDGE_BVH_WIDE_LEAF_MIN_EDGES:
            leaf_size = kernel_proximity.EDGE_BVH_LEAF_SIZE_CUDA
        else:
            leaf_size = 4
        bvh = od.neighbors.bvh_from_bounds(lower, upper, leaf_size=leaf_size)
    caller_max_dist = 0.0 if max_dist is None else max_dist

    out_closest = _launch.empty(m, dtype=wp.vec3, device=device)
    out_distance = _launch.empty(m, dtype=wp.float32, device=device)
    out_edge = _launch.empty(m, dtype=wp.int32, device=device)
    lanes = _launch.walk_lanes(m, device)
    _launch.launch(
        kernel_proximity.closest_point_on_edges,
        dim=m * lanes,
        inputs=[
            vertices,
            edges,
            queries,
            bvh.id,
            corners,
            wp.int32(max_dist is None),
            wp.float32(caller_max_dist),
            wp.float32(_EDGE_INITIAL_RADIUS_SCALE * caller_max_dist),
            wp.float32(_EDGE_INITIAL_RADIUS_SCALE),
            order,
            wp.int32(lanes),
            out_closest,
            out_distance,
            out_edge,
        ],
        device=device,
    )
    return out_closest, out_distance, out_edge


def mesh_to_mesh_distance(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    *,
    upper_bound: float | None = None,
    mesh_b: wp.Mesh | None = None,
) -> tuple[float, int, int]:
    """
    Smallest distance between two triangle meshes, with the pair of faces that achieves it.

    The clearance between two parts, and zero when they touch or overlap. Unlike a vertex-to-mesh
    query this is the true minimum over the *surfaces*: two boxes edge to edge realise their
    clearance between edge interiors, and every vertex of each is further from the other than
    that.

    Two phases. An upper bound comes first -- the smallest distance from a *sample* of points on
    ``A``'s faces to ``B``, which is a real distance between the surfaces and therefore an upper
    bound on their minimum. Then every face of ``A`` walks a BVH over ``B``'s faces, leaving every
    box farther than the smallest distance found so far, and the faces it reaches get the exact
    triangle-triangle distance. The bound is what makes the walk sound rather than heuristic: the
    true minimum is at most the bound, so the pair achieving it has boxes within that distance and
    cannot be culled -- and that argument needs an upper bound rather than a *tight* one, which is
    why sampling is sound and why supplying your own coarse ``upper_bound`` is too. The returned
    distance is exact either way; a looser bound only leaves more pairs to reject.

    Parameters
    ----------
    vertices_a, faces_a
        ``(n_vertices_a,)`` positions and ``(3 * n_faces_a,)`` index buffer of the first mesh.
    vertices_b, faces_b
        ``(n_vertices_b,)`` positions and ``(3 * n_faces_b,)`` index buffer of the second mesh.
    upper_bound
        A distance known to be at least the answer, which prunes the broad phase. Supply one when
        you have it -- from a previous frame, or from a bounding-volume gap -- and the sampled query
        that would otherwise derive it is skipped. **Too small a bound gives a wrong answer**, not a
        slow one: it culls the pair that would have won. ``None`` derives a sound bound.
    mesh_b
        A ``wp.Mesh`` already built over ``vertices_b`` and ``faces_b``, to spare the build each
        call otherwise pays (worth it when the second mesh is measured against repeatedly). Not
        checked against them: the answer is for the geometry it holds.
        [`Trimesh.warp_mesh`][ordito.mesh.Trimesh.warp_mesh] is the cached one to pass.

    Returns
    -------
    distance : float
        The minimum distance. ``0.0`` exactly when some pair of faces crosses.
    face_a : int
        The face of the first mesh achieving it, or ``-1`` if either mesh is empty.
    face_b : int
        The face of the second mesh achieving it, or ``-1``.

    Raises
    ------
    ValueError
        If ``upper_bound`` is negative.
    RuntimeError
        If ``vertices_a``, ``faces_a``, ``vertices_b``, ``faces_b`` and ``mesh_b`` are not all on
        one device.

    See Also
    --------
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]
        Point-to-mesh, which is the query this derives its bound from.
    [`mesh_with_mesh`][ordito.intersection.mesh_with_mesh]
        The zero-distance case in detail: every intersecting pair and the segments they cross on.
    [`face_self_intersecting_mask`][ordito.validation.face_self_intersecting_mask]
        The one-mesh analogue of that.

    Notes
    -----
    !!! note "Witness faces are ambiguous under ties"
        Two parallel plates have a continuum of closest pairs and any of them is a correct answer,
        and ties are the common case rather than the exotic one: whenever the closest approach is
        realised at a *vertex*, every face around that vertex achieves the minimum exactly. The
        tie-break on ``face_a`` is the lowest index; ``face_b`` is **unspecified** among the faces
        attaining it, and which one comes back can differ between runs of the identical input even
        though the squared distance is bit-identical. Compare *distances* against another
        implementation, and faces only where the configuration is generic.

    Examples
    --------
    Two unit cubes whose facing sides are ``2`` apart:

    ```python
    import ordito as od

    vertices_a, faces_a = od.creation.box()
    vertices_b, faces_b = od.creation.box(bounds=[[2.5, -0.5, -0.5], [3.5, 0.5, 0.5]])
    distance, face_a, face_b = od.proximity.mesh_to_mesh_distance(
        vertices_a, faces_a, vertices_b, faces_b
    )
    print(f"{distance:.4f}")  # 2.0000
    ```
    """
    require_same_device(
        vertices_a=vertices_a,
        faces_a=faces_a,
        vertices_b=vertices_b,
        faces_b=faces_b,
        mesh_b=mesh_b,
    )
    if upper_bound is not None and upper_bound < 0.0:
        raise ValueError(f"upper_bound must be non-negative, got {upper_bound}")
    device = faces_a.device
    n_faces_a = faces_a.size // 3
    n_faces_b = faces_b.size // 3
    if n_faces_a == 0 or n_faces_b == 0:
        return math.inf, -1, -1

    index_a = index_b = None
    crop_from = _CROP_FROM_FACES if mesh_b is None else _CROP_FROM_FACES_WITH_TREE
    if n_faces_a + n_faces_b >= crop_from:
        # Only faces within the bound of the other mesh's box can achieve the answer, so two large
        # meshes are cut down to those before a tree is built or a face walked. The corner samples
        # give the bound when the caller has none; the readback sizes nothing, it is the margin.
        margin = upper_bound
        if margin is None:
            bounds = _launch.full(2, math.inf, dtype=wp.float32, device=device)
            _launch_corner_gap(
                vertices_a,
                faces_a,
                max(1, n_faces_a // _SEED_SAMPLE_TARGET),
                vertices_b,
                faces_b,
                max(1, n_faces_b // _SEED_SAMPLE_TARGET),
                bounds,
            )
            margin = math.sqrt(float(read_scalar(bounds, index=int(kernel_proximity.SEED_SQ_SLOT))))
        crop = crop_to_overlap(
            vertices_a,
            faces_a,
            vertices_b,
            faces_b,
            margin=margin * (1.0 + 1e-4),
            target_share=CROP_SHARE if mesh_b is None else _CROP_SHARE_WITH_TREE,
            # On the CPU the lattice saves the walk no more than it costs (0.98-1.2x).
            lattice=mesh_b is None and wp.get_device(device).is_cuda,
        )
        # ``None`` is a caller's bound below the answer: the walk's to report.
        if crop is not None:
            (faces_a, index_a), (faces_b, index_b) = crop
            n_faces_a = faces_a.size // 3
            n_faces_b = faces_b.size // 3
            if index_b is not None:
                mesh_b = None

    # One tree over B for both phases, bound to a name for the whole call: the kernels take its id.
    if mesh_b is None:
        require_nonempty_mesh(faces_b, "mesh_to_mesh_distance")
        mesh_b = wp.Mesh(points=vertices_b, indices=faces_b)

    # The walk's limit and the seed that caps the sampled queries (``kernels.proximity.*_SLOT``).
    if upper_bound is None:
        # The smallest distance from a *sample* of A's surface to B is a real distance between the
        # surfaces, so it bounds the answer from above. A subsample because a minimum over a subset
        # is still an upper bound and this query can otherwise dominate the call on a large mesh --
        # see ``_BOUND_SAMPLE_TARGET``; face corners rather than vertices, because a vertex no face
        # references is not a point of A's surface and would bound nothing. The limit is written on
        # the device, so the walk below is issued behind it with no readback.
        sample_stride = max(1, n_faces_a // _BOUND_SAMPLE_TARGET)
        n_samples = (n_faces_a + sample_stride - 1) // sample_stride
        # Unbounded, a closest-point query from a point far from B walks most of B's BVH. So the
        # queries are capped by a cheap, loose upper bound first -- the closest pair between two
        # small corner samples, brute force -- and a point farther than it is a miss that stops at
        # the top of the tree. See ``_SEED_SAMPLE_TARGET``.
        bounds = _launch.full(2, math.inf, dtype=wp.float32, device=device)
        _launch_corner_gap(
            vertices_a,
            faces_a,
            sample_stride * max(1, n_samples // _SEED_SAMPLE_TARGET),
            vertices_b,
            faces_b,
            max(1, n_faces_b // _SEED_SAMPLE_TARGET),
            bounds,
        )
        _launch.launch(
            kernel_proximity.sampled_corner_distance_min,
            dim=n_samples,
            inputs=[mesh_b.id, vertices_a, faces_a, sample_stride],
            outputs=[bounds],
            device=device,
        )
    else:
        # Seeded at *exactly* ``upper_bound ** 2`` this is wrong: the walk skips a box whose gap is
        # ``>=`` the limit, so when the bound *is* the answer -- two spheres whose closest points
        # are vertices -- the very pair achieving it is skipped and the result comes back ``inf``.
        # The relative bump is what keeps that pair, ``1e-4`` rather than an ulp because a bound
        # from ``mesh_query_point_no_sign`` is itself accurate to a few times 1e-5. ``max`` covers
        # touching meshes, where the bound is ``0`` and any positive limit keeps the
        # exactly-zero-gap pair. The sampled bound above is published into the limit by the same
        # rule, on the device (``publish_best_sq``).
        bounds = _launch.array(
            np.array(
                [max(upper_bound * upper_bound * (1.0 + 1e-4), _MIN_POSITIVE_FLOAT32), math.inf],
                dtype=np.float32,
            ),
            dtype=wp.float32,
            device=device,
        )

    distance_sq = _launch.empty(n_faces_a, dtype=wp.float32, device=device)
    witness = _launch.empty(n_faces_a, dtype=wp.int32, device=device)
    lanes = _launch.walk_lanes(n_faces_a, device, _launch.WALK_THREADS_NARROW)
    _launch.launch(
        kernel_proximity.nearest_face_pairs,
        dim=n_faces_a * lanes,
        inputs=[vertices_a, faces_a, vertices_b, faces_b, mesh_b.id, lanes, bounds],
        outputs=[distance_sq, witness],
        device=device,
    )
    # One launch reduces the packed ``(distance_sq, face_a)`` key -- low half the winning face, high
    # half its squared distance's own float32 bits -- and writes that face's witness beside it, so
    # all three answers come back in one readback.
    n_blocks = kernel_reduce.blocks_1d(n_faces_a)
    result = _launch.full(3, INT64_MAX, dtype=wp.int64, device=device)
    _launch.launch_tiled(
        kernel_neighbors.nearest_key_pair,
        dim=n_blocks,
        inputs=[distance_sq, witness, n_blocks, result],
        block_dim=TILE_1D,
        device=device,
    )
    # The answer itself, the three scalars this function returns, in the leading two slots (the
    # third is the reduction's ticket).
    key, face_b = (int(value) for value in read_values(result, 0, 2))
    best_distance_sq = np.array([key >> 32], dtype=np.uint32).view(np.float32)[0]
    face_a = key & 0xFFFFFFFF
    # Host readbacks: the winning faces' own indices, where the meshes were cropped.
    if index_a is not None:
        face_a = int(read_scalar(index_a, index=face_a))
    if index_b is not None and face_b >= 0:
        face_b = int(read_scalar(index_b, index=face_b))
    return math.sqrt(float(best_distance_sq)), face_a, face_b


def _launch_corner_gap(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    stride_a: int,
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    stride_b: int,
    bounds: wp.array[wp.float32],
) -> None:
    """Fold the smallest squared distance between two strided corner samples into ``bounds``."""
    n_faces_a, n_faces_b = faces_a.size // 3, faces_b.size // 3
    _launch.launch(
        kernel_proximity.sampled_corner_gap_sq,
        dim=(kernel_proximity.SEED_SLICES, (n_faces_a + stride_a - 1) // stride_a),
        inputs=[
            vertices_a,
            faces_a,
            stride_a,
            vertices_b,
            faces_b,
            stride_b,
            (n_faces_b + stride_b - 1) // stride_b,
            bounds,
        ],
        device=faces_a.device,
    )


def normals_at_closest_faces(
    mesh: wp.Mesh,
    points: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    face_normals: wp.array[wp.vec3] | None = None,
) -> wp.array[wp.vec3]:
    """
    Return unit face normals at the closest mesh triangle for each query point.

    For each position in ``points``, runs an unsigned closest-point query on
    ``mesh`` and returns the normal of the hit triangle.

    Parameters
    ----------
    mesh
        Warp mesh (BVH built by caller).
    points
        ``(m,)`` query positions.
    max_dist
        Maximum search radius per query. When ``None``, the search is
        unbounded, which finds the same closest point as any radius at least as long as the
        diagonal of the box enclosing the mesh and the query points.
    face_normals
        ``(n_faces,)`` unit face normals of ``mesh``
        ([`face_normals_and_areas`][ordito.triangles.face_normals_and_areas]); when ``None``,
        each query's hit face normal is computed from its corners instead, to the same value.
        [`Trimesh.face_normals`][ordito.mesh.Trimesh.face_normals] has them cached.

    Returns
    -------
    wp.array[wp.vec3]
        ``(m,)`` face normals at the closest triangle for each query. A query with no face
        within ``max_dist`` reports the first face's normal; use
        [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh] directly, whose
        ``triangle_id`` is ``-1`` there, when a miss has to be detected. A mesh with no faces
        reports an all-NaN normal for every query, matching
        [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]'s own zero-face
        convention.

    Raises
    ------
    RuntimeError
        If ``mesh``, ``points`` and ``face_normals`` are not all on one device.

    See Also
    --------
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]

    Examples
    --------
    A point beside the ``+x`` face of a unit cube and one below its ``-z`` face:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    mesh = wp.Mesh(points=vertices, indices=faces)
    points = wp.array([[2.0, 0.1, 0.2], [0.1, 0.2, -3.0]], dtype=wp.vec3)
    normals = od.proximity.normals_at_closest_faces(mesh, points)
    print(normals.numpy()[0, 0], normals.numpy()[1, 2])  # 1.0 -1.0
    ```
    """
    require_same_device(mesh=mesh, points=points, face_normals=face_normals)
    device = points.device
    m = points.size
    if m == 0:
        return _launch.empty(0, dtype=wp.vec3, device=device)
    if mesh.indices.size == 0:
        # Every query misses a mesh with no faces, and the kernel below maps a miss to face 0 -- of
        # a face_normals array that has no face 0, an out-of-bounds read that segfaults rather than
        # raising. Match closest_point_on_mesh's own zero-face convention instead.
        nan = float("nan")
        return _launch.full(m, wp.vec3(nan, nan, nan), dtype=wp.vec3, device=device)

    if max_dist is None:
        max_dist = math.inf
    order, spread = search_order_and_spread(
        points, mesh.indices.size // 3, sampled_on_cuda=kernel_proximity.SAMPLED_ORDER_ON_CUDA
    )
    tree = point_tree(mesh, m, in_place="closest")
    out_normals = _launch.empty(m, dtype=wp.vec3, device=device)
    lanes = _launch.walk_lanes(m, device, tree_items=spread)
    if tree is None and wp.get_device(device).is_cuda:
        _launch.launch(
            kernel_proximity.normals_at_closest_faces_in_place,
            dim=m * lanes,
            inputs=[
                mesh.id,
                points,
                wp.float32(max_dist),
                mesh.points,
                mesh.indices,
                face_normals,
                order,
                wp.int32(lanes),
                out_normals,
            ],
            device=device,
        )
        return out_normals
    if face_normals is None:
        # No table: the hit face's normal is formed in the query's thread, the same value the
        # per-face table would hold.
        _launch.launch(
            kernel_proximity.normals_at_closest_faces_computed,
            dim=m * lanes,
            inputs=[
                mesh.id,
                tree,
                points,
                wp.float32(max_dist),
                mesh.points,
                mesh.indices,
                order,
                wp.int32(lanes),
                out_normals,
            ],
            device=device,
        )
        return out_normals
    _launch.launch(
        kernel_proximity.normals_at_closest_faces,
        dim=m * lanes,
        inputs=[
            mesh.id,
            tree,
            points,
            wp.float32(max_dist),
            face_normals,
            order,
            wp.int32(lanes),
            out_normals,
        ],
        device=device,
    )
    return out_normals


def signed_distance_on_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    max_dist: float | None = None,
    sign_mode: Literal["parity", "winding", "pseudonormal"] = "parity",
    n_sample: int = 5,
    perturbation_scale: float = 0.1,
    accuracy: float = 2.0,
    winding_threshold: float = 0.5,
    mesh: wp.Mesh | None = None,
) -> wp.array[wp.float32]:
    """
    Signed distance from each query point to a triangle mesh (Warp SDF convention).

    Distances follow Warp's signed-distance field convention:

    * Points **outside** the mesh have **positive** distance.
    * Points **inside** have **negative** distance.
    * Points within [`TOLERANCE_MERGE`][ordito.constants.TOLERANCE_MERGE] of the surface
      return positive unsigned distance.

    Trimesh ``signed_distance`` uses the opposite sign; negate its output to compare.
    See also [`contains_points`][ordito.ray.contains_points] (inside iff signed distance is
    negative, except on the on-surface tolerance band).

    The **unsigned** distance is identical in every ``sign_mode`` — only the sign differs.

    !!! note "Choosing a `sign_mode`"

        ``"parity"`` (default) takes the vote of ``wp.mesh_query_point_sign_parity``: it casts
        ``n_sample`` perturbed rays and votes on the crossing parity, stopping once the majority
        is decided. Exact on a watertight mesh, cheap, but
        it has no principled answer on an open or holed surface — a ray that escapes through a
        hole flips the verdict.

        ``"winding"`` uses ``wp.mesh_query_point_sign_winding_number``, which evaluates the
        *generalized winding number* on the mesh BVH (a Barnes-Hut style traversal governed by
        ``accuracy``) and compares it against ``winding_threshold``. This is the
        Jacobson et al. robust inside/outside criterion and it degrades gracefully on
        non-watertight input, which is why it is the mode to reach for on raw scan data.

        The two modes agree on watertight meshes, but on a surface with an open patch ``"winding"``
        reproduces the exact generalized winding number's sign far more often than ``"parity"``
        does. The cost is a slower query and a larger ``wp.Mesh``: ``support_winding_number=True``
        stores a solid-angle expansion per BVH node, using noticeably more device memory.

        ``"winding"`` is still much cheaper than thresholding
        [`winding_number`][ordito.proximity.winding_number] yourself, because that sums the exact
        solid angle over *every* face for *every* query rather than using the BVH's Barnes-Hut
        traversal, and the gap widens with the face count. Reach for
        [`winding_number`][ordito.proximity.winding_number] only when you need the winding
        *value* — Warp exposes no builtin for the approximated value, only its sign.

        ``"pseudonormal"`` signs by the side of the surface the point lies on: the offset from the
        closest point is dotted with the angle-weighted pseudonormal (Bærentzen and Aanæs) of
        the face, edge or vertex that point lies on -- the face's normal, the sum of the normals
        of the faces sharing the edge, or the angle-weighted sum of those sharing the vertex.
        It casts no ray and needs no extra mesh data, so it costs little more than the unsigned
        query. On a closed, consistently wound mesh it agrees with the other two modes. On an
        open surface it is the one that answers *which side*: a point in front of the surface
        (along its normals) is positive, one behind it negative, wherever the point is. That is
        the usual sign for a deviation from a scan. Signing by the closest *face*'s normal alone
        is wrong wherever the closest point is on an edge or vertex where the surface bends
        sharply; the pseudonormal avoids that.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index array.
        The internally built ``wp.Mesh`` aliases these buffers rather than copying them;
        do not mutate them for the duration of the call.
    points
        ``(m,)`` query positions in space.
    max_dist
        Maximum search radius per query. When ``None``, the search is
        unbounded, which finds the same closest point as any radius at least as long as the
        diagonal of the box enclosing the mesh and the query points.
    sign_mode
        ``"parity"`` (default) for ray-parity sign, ``"winding"`` for the generalized
        winding-number sign, ``"pseudonormal"`` for the side of the closest surface feature. See
        the note above.
    n_sample
        Perturbed rays for parity voting (off-triangle sign branch). ``"parity"`` only.
    perturbation_scale
        Uniform perturbation scale for parity rays. ``"parity"`` only.
    accuracy
        Barnes-Hut accuracy for the winding-number traversal: a node is expanded when the query
        point is within ``accuracy`` times the node's radius, so larger values are more accurate
        and slower. ``"winding"`` only; Warp's default is ``2.0``.
    winding_threshold
        Winding number above which a point counts as inside. ``"winding"`` only; ``0.5`` is the
        standard choice for a once-wound closed surface.
    mesh
        A ``wp.Mesh`` already built over ``vertices`` and ``faces``, to spare the clone and BVH
        build; the distances are the same up to rounding either way. With ``sign_mode="winding"``
        it must have been built with ``support_winding_number=True``; without that flag the winding
        builtin silently answers with ray parity, so such a mesh is refused.

    Returns
    -------
    wp.array[wp.float32]
        ``(m,)`` signed distances.

    Raises
    ------
    ValueError
        If ``sign_mode`` is not ``"parity"``, ``"winding"`` or ``"pseudonormal"``, or if ``mesh``
        is supplied with
        ``sign_mode="winding"`` but was built without ``support_winding_number=True``.
    RuntimeError
        If ``vertices``, ``faces``, ``points`` and ``mesh`` are not all on one device.

    See Also
    --------
    [`winding_number`][ordito.proximity.winding_number]
    [`contains_points`][ordito.ray.contains_points]

    Examples
    --------
    Negative inside a unit cube, positive outside; both sign modes agree on a closed mesh:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    points = wp.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=wp.vec3)
    signed = od.proximity.signed_distance_on_mesh(vertices, faces, points)
    print(signed.numpy().tolist())  # [-0.5, 1.0]
    winding = od.proximity.signed_distance_on_mesh(vertices, faces, points, sign_mode="winding")
    print(winding.numpy().tolist())  # [-0.5, 1.0]
    ```

    On an open surface only ``"pseudonormal"`` tells the two sides apart: a point above or below
    a flat square is ``+`` or ``-`` by the side its normals face:

    ```python
    import warp as wp

    import ordito as od

    vertices = wp.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=wp.vec3)
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    points = wp.array([[0.5, 0.5, 0.25], [0.5, 0.5, -0.25], [1.5, 0.5, -0.5]], dtype=wp.vec3)
    signed = od.proximity.signed_distance_on_mesh(vertices, faces, points, sign_mode="pseudonormal")
    print([round(float(d), 4) for d in signed.numpy()])  # [0.25, -0.25, -0.7071]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, points=points, mesh=mesh)
    if sign_mode not in ("parity", "winding", "pseudonormal"):
        raise ValueError(
            f"sign_mode must be 'parity', 'winding' or 'pseudonormal', got {sign_mode!r}"
        )

    device = vertices.device
    m = points.size
    n_faces = faces.size // 3
    if m == 0:
        return _launch.empty(0, dtype=wp.float32, device=device)
    if n_faces == 0:
        return _launch.full(m, float("inf"), dtype=wp.float32, device=device)
    if (
        mesh is None
        and sign_mode != "winding"
        and searches_face_runs(m, n_faces, device, sign=sign_mode)
    ):
        return signed_distance_in_runs(
            vertices,
            faces,
            points,
            math.inf if max_dist is None else max_dist,
            (n_sample, perturbation_scale) if sign_mode == "parity" else None,
        )
    if (
        sign_mode == "winding"
        and (mesh is None or m >= n_faces // _WINDING_SPLIT_HELD_FACES_PER_QUERY)
        and accuracy >= _WINDING_SPLIT_ACCURACY
        and wp.get_device(device).is_cuda
    ):
        mesh = None if mesh is None else _signed_distance_mesh(vertices, faces, sign_mode, mesh)
        return _signed_distance_by_winding(
            vertices, faces, points, max_dist, accuracy, winding_threshold, mesh
        )
    # The order is chosen before the mesh is built, so the read it may take waits on no build.
    order, spread = search_order_and_spread(points, n_faces)
    if max_dist is None:
        max_dist = math.inf
    out_distance = _launch.empty(m, dtype=wp.float32, device=device)
    lanes = _launch.walk_lanes(m, device, tree_items=spread)
    if sign_mode == "parity":
        if mesh is None:
            require_nonempty_mesh(faces, "signed_distance_on_mesh")
        inside = None
        if not wp.get_device(device).is_cuda or (
            m >= n_faces // _PARITY_SPLIT_FACES_PER_POINT_CUDA
            and (m >= _PARITY_SPLIT_POINTS_CUDA or m * n_faces >= _PARITY_SPLIT_PAIRS_CUDA)
        ):
            inside = inside_by_crossings(
                vertices, faces, points, n_sample, perturbation_scale, within_box=False
            )
        mesh, tree = searched_mesh(vertices, faces, mesh, m, in_place="signed")
        if mesh is not None and tree is None and wp.get_device(device).is_cuda:
            _launch.launch(
                kernel_proximity.signed_distance_on_mesh_in_place,
                dim=m * lanes,
                inputs=[
                    mesh.id,
                    points,
                    wp.float32(max_dist),
                    wp.int32(n_sample),
                    wp.float32(perturbation_scale),
                    inside,
                    order,
                    wp.int32(lanes),
                    out_distance,
                ],
                device=device,
            )
            return out_distance
        _launch.launch(
            kernel_proximity.signed_distance_on_mesh,
            dim=m * lanes,
            inputs=[
                mesh_id(mesh),
                tree,
                points,
                wp.float32(max_dist),
                wp.int32(n_sample),
                wp.float32(perturbation_scale),
                inside,
                order,
                wp.int32(lanes),
                out_distance,
            ],
            device=device,
        )
        return out_distance
    if sign_mode == "winding":
        mesh = _signed_distance_mesh(vertices, faces, sign_mode, mesh)
        _launch.launch(
            kernel_proximity.signed_distance_on_mesh_winding_in_place
            if wp.get_device(device).is_cuda
            else kernel_proximity.signed_distance_on_mesh_winding,
            dim=m * lanes,
            inputs=[
                mesh.id,
                points,
                wp.float32(max_dist),
                wp.float32(accuracy),
                wp.float32(winding_threshold),
                order,
                wp.int32(lanes),
                out_distance,
            ],
            device=device,
        )
        return out_distance
    if mesh is None:
        require_nonempty_mesh(faces, "signed_distance_on_mesh")
    mesh, tree = searched_mesh(vertices, faces, mesh, m, in_place="signed")
    in_place = mesh is not None and tree is None and wp.get_device(device).is_cuda
    _launch.launch(
        kernel_proximity.signed_distance_on_mesh_pseudonormal_in_place
        if in_place
        else kernel_proximity.signed_distance_on_mesh_pseudonormal,
        dim=m * lanes,
        inputs=[
            mesh_id(mesh),
            tree,
            points,
            wp.float32(max_dist),
            order,
            wp.int32(lanes),
            out_distance,
        ],
        device=device,
    )
    return out_distance


def _signed_distance_by_winding(  # cuda only
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    max_dist: float | None,
    accuracy: float,
    winding_threshold: float,
    mesh: wp.Mesh | None,
) -> wp.array[wp.float32]:
    """
    ``signed_distance_on_mesh(sign_mode="winding")`` with no solid-angle BVH where none is needed.

    The closest distances and the exact winding numbers are found apart. A
    point whose number lies within ``kernels/proximity.WINDING_DOUBT`` of the threshold takes Warp's
    answer.
    """
    device = vertices.device
    _closest, distance, face = closest_point_on_mesh(
        vertices, faces, points, max_dist=max_dist, mesh=mesh
    )
    winding = winding_number(vertices, faces, points)
    doubtful = _launch.empty(points.size, dtype=wp.int32, device=device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_proximity.sign_distance_by_winding,
        dim=points.size,
        inputs=[
            winding,
            face,
            wp.float32(winding_threshold),
            wp.float32(kernel_proximity.WINDING_DOUBT),
            distance,
            doubtful,
            count,
        ],
        device=device,
    )
    # Whether any point is in doubt decides whether Warp's tree is built at all.
    n_doubtful = int(read_scalar(count))
    if n_doubtful > 0:
        mesh = _signed_distance_mesh(vertices, faces, "winding", mesh)
        lanes = _launch.walk_lanes(n_doubtful, device)
        _launch.launch(
            kernel_proximity.signed_distance_on_mesh_winding,
            dim=n_doubtful * lanes,
            inputs=[
                mesh.id,
                points,
                wp.float32(math.inf if max_dist is None else max_dist),
                wp.float32(accuracy),
                wp.float32(winding_threshold),
                doubtful,
                wp.int32(lanes),
                distance,
            ],
            device=device,
        )
    return distance


def _signed_distance_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    sign_mode: Literal["parity", "winding"],
    mesh: wp.Mesh | None,
) -> wp.Mesh:
    """Return the ``wp.Mesh`` a signed-distance query runs on: ``mesh`` checked, or a new one."""
    if mesh is not None and sign_mode == "winding" and not mesh.support_winding_number:
        # Without the per-node solid-angle expansion the winding builtin silently degrades to ray
        # parity, so an unflagged mesh is refused; the parity mode accepts any mesh.
        raise ValueError(
            "sign_mode='winding' needs a mesh built with wp.Mesh(support_winding_number=True); "
            "the supplied mesh was not. Rebuild it with the flag, omit mesh=, or use "
            "sign_mode='parity'."
        )
    if mesh is None:
        require_nonempty_mesh(faces, "signed_distance_on_mesh")
        # The winding-number builtin silently degrades to ray parity unless the mesh carries the
        # per-node solid-angle expansion, so the flag is bound to sign_mode here rather than
        # exposed.
        # The mesh aliases the caller's buffers and is discarded here, so it needs no copy.
        mesh = wp.Mesh(
            points=vertices, indices=faces, support_winding_number=sign_mode == "winding"
        )
    return mesh


def signed_distance_grid(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    voxel_size: float | None = None,
    *,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    pad: int = 2,
    sign_mode: Literal["parity", "winding"] = "parity",
    mesh: wp.Mesh | None = None,
) -> tuple[odt.Array3dFloat32, tuple[wp.vec3, wp.vec3]]:
    """
    Sample the signed distance to a mesh on a regular lattice, as a field and the box it spans.

    The bridge from a surface to a **level set**, and the missing half of the implicit round trip:
    [`ordito.voxels.to_field`][ordito.voxels.to_field] already gives
    [`ordito.levelset.marching_cubes`][ordito.levelset.marching_cubes] an
    *occupancy* lattice, but occupancy is ``0`` or ``1`` and thresholding it at anything other than
    ``0.5`` does not move the surface anywhere. A distance field does, which is what makes
    ``marching_cubes(*signed_distance_grid(...), iso=d)`` an offset surface at distance ``d`` --
    see [`ordito.levelset.offset_mesh`][ordito.levelset.offset_mesh], the named entry point for
    it.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    voxel_size
        Lattice spacing, isotropic. ``None`` takes
        [`ordito.voxels.resolve_voxel_grid`][ordito.voxels.resolve_voxel_grid]'s default of 1 % of
        the bounding-box diagonal, which is this package's one definition of an unspecified grid.
    bounds
        ``(lower, upper)`` box to sample, **before** padding. ``None`` uses the mesh's own
        axis-aligned box, which is what an offset wants -- an inward offset needs no more, and an
        outward one needs ``pad`` to cover it.
    pad
        Cells of margin added on every side, so the lattice extends ``pad * voxel_size`` beyond the
        box. Two is enough for the surface itself to be enclosed; an **outward offset of ``d``
        needs ``pad >= d / voxel_size + 1``** or its level set is clipped by the lattice boundary.
    sign_mode
        How the sign is decided, forwarded to
        [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]: ``"parity"`` counts
        ray crossings, ``"winding"`` sums solid angles and is the one that survives a mesh with open
        rims.
    mesh
        A ``wp.Mesh`` already built over ``vertices`` and ``faces``, to spare the build. Forwarded
        as-is, so ``signed_distance_on_mesh``'s rule applies unchanged: with ``sign_mode="winding"``
        it must have been built with ``support_winding_number=True``.

    Returns
    -------
    field : odt.Array3dFloat32
        ``(nx, ny, nz)`` signed distances, negative inside. Exactly the first argument
        [`ordito.levelset.marching_cubes`][ordito.levelset.marching_cubes] takes.
    bounds : tuple[wp.vec3, wp.vec3]
        The ``(lower, upper)`` corners the lattice actually spans, padded and snapped so the spacing
        is exactly ``voxel_size`` on every axis. Pass it straight through as that function's
        ``bounds``.

    Raises
    ------
    ValueError
        If ``voxel_size`` is not positive, ``pad`` is negative, ``faces`` is empty, or ``mesh`` is
        supplied with ``sign_mode="winding"`` but was built without ``support_winding_number=True``.
    RuntimeError
        If ``vertices``, ``faces`` and ``mesh`` are not all on one device.

    Notes
    -----
    **The whole lattice is sampled, so size it deliberately**: the field costs
    ``4 * nx * ny * nz`` bytes and one closest-point query per sample, which is 16.7 M queries and
    67 MB at ``256 ** 3``. There is no narrow band, and that is deliberate rather than missing --
    ``signed_distance_on_mesh`` reports ``+max_dist`` for a query that finds no face within the
    limit, so a banded field would carry a **positive** value deep inside the solid and silently
    invert the level set. Reduce the resolution instead.

    The lattice is a *corner* lattice: ``field[0, 0, 0]`` sits exactly on the returned ``lower``.
    That is [`ordito.voxels.grid_points`][ordito.voxels.grid_points]'s convention and
    ``marching_cubes``'s, and it is **not** the voxel-centre convention the rest of
    [`ordito.voxels`][ordito.voxels] uses.

    See Also
    --------
    [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]
        The per-query form this samples, and where the sign conventions are documented.
    [`ordito.levelset.offset_mesh`][ordito.levelset.offset_mesh]
        What to call instead when the answer wanted is the offset surface rather than the field.
    [`ordito.voxels.to_field`][ordito.voxels.to_field]
        The occupancy lattice, when a binary inside test is all that is needed.

    Examples
    --------
    A unit cube sampled every ``0.25`` with two cells of margin spans ``[-1, 1]`` in 9 samples per
    axis, and the centre sample sits ``0.5`` inside. Its ``0.2`` level set is the cube offset
    outward, closed:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    field, bounds = od.proximity.signed_distance_grid(vertices, faces, voxel_size=0.25, pad=2)
    print(field.shape)  # (9, 9, 9)
    print(bounds[0])  # [-1.0, -1.0, -1.0]
    print(f"{field.numpy()[4, 4, 4]:.2f}")  # -0.50
    shell_vertices, shell_faces = od.levelset.marching_cubes(field, 0.2, bounds=bounds)
    print(od.validation.is_watertight(shell_vertices, shell_faces))  # True
    ```
    """
    require_same_device(vertices=vertices, faces=faces, mesh=mesh)
    if faces.size == 0:
        raise ValueError("signed_distance_grid needs at least one face")
    shape, box = signed_distance_lattice(vertices, voxel_size, bounds=bounds, pad=pad)
    if sign_mode not in ("parity", "winding"):
        raise ValueError(f"sign_mode must be 'parity' or 'winding', got {sign_mode!r}")
    if mesh is None:
        return mesh_lattice_signed_distance(vertices, faces, shape, box, sign_mode), box
    mesh = _signed_distance_mesh(vertices, faces, sign_mode, mesh)
    return lattice_signed_distance(mesh, shape, box, sign_mode), box


def signed_distance_lattice(
    vertices: wp.array[wp.vec3],
    voxel_size: float | None = None,
    *,
    bounds: tuple[wp.vec3, wp.vec3] | None = None,
    pad: int = 2,
) -> tuple[tuple[int, int, int], tuple[wp.vec3, wp.vec3]]:
    """
    Shape and bounds of the corner lattice a signed-distance grid samples, without sampling it.

    The lattice is exactly [`signed_distance_grid`][ordito.proximity.signed_distance_grid]'s,
    for a caller that evaluates the field somewhere other than on every node -- a sparse level-set
    extraction that queries only the cells near the surface, as
    [`ordito.levelset.offset_mesh`][ordito.levelset.offset_mesh] does on a large lattice -- and
    must land on exactly the nodes the dense field would have.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions; only their box is read, and only when ``bounds``
        is ``None`` or ``voxel_size`` is.
    voxel_size, bounds, pad
        As in [`signed_distance_grid`][ordito.proximity.signed_distance_grid].

    Returns
    -------
    shape : tuple[int, int, int]
        ``(nx, ny, nz)`` samples per axis, each at least 2.
    bounds : tuple[wp.vec3, wp.vec3]
        The ``(lower, upper)`` corners the lattice spans, padded and snapped so the spacing is
        exactly ``voxel_size`` on every axis.

    Raises
    ------
    ValueError
        If ``voxel_size`` is not positive or ``pad`` is negative.

    Examples
    --------
    The lattice of the [`signed_distance_grid`][ordito.proximity.signed_distance_grid] example,
    without sampling it:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    shape, (lower, upper) = od.proximity.signed_distance_lattice(vertices, voxel_size=0.25, pad=2)
    print(shape)  # (9, 9, 9)
    print(lower, upper)  # [-1.0, -1.0, -1.0] [1.0, 1.0, 1.0]
    ```
    """
    if pad < 0:
        raise ValueError("pad must be non-negative")
    spacing = voxel_size
    if bounds is None or voxel_size is None:
        # One box serves both the default spacing -- ``voxels.resolve_voxel_grid``'s default cell
        # -- and the default bounds.
        box = od.bounds.aabb(vertices)
        if spacing is None:
            spacing, _origin = od.voxels.resolve_voxel_grid(vertices, bounds=box)
        if bounds is None:
            bounds = box
    assert spacing is not None
    if spacing <= 0.0:
        raise ValueError(f"signed_distance_grid requires voxel_size > 0, got {spacing}")

    lower, upper = bounds
    margin = float(pad) * spacing
    lower = wp.vec3(*(component - margin for component in odt.vec3_floats(lower)))
    # Read back after the ``wp.vec3`` rounding, so the shape and the snapped corner use the
    # ``float32`` corner the grid is built on.
    low, high = odt.vec3_floats(lower), odt.vec3_floats(upper)
    # One sample per spacing, and at least the two marching cubes needs to have a cell at all.
    shape_x, shape_y, shape_z = (
        max(2, math.floor((high[axis] + margin - low[axis]) / spacing) + 1) for axis in range(3)
    )
    shape = (shape_x, shape_y, shape_z)
    snapped_upper = wp.vec3(*(low[axis] + (shape[axis] - 1) * spacing for axis in range(3)))
    return shape, (lower, snapped_upper)


def winding_number(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    tiled: bool = True,
) -> wp.array[wp.float32]:
    """
    Generalized winding number at each query point.

    Sums the signed solid angle subtended by each oriented triangle. For a
    closed, consistently oriented watertight mesh, interior points have
    winding number near ``1`` and exterior points near ``0``.

    The answer is the exact sum, not an approximation of it. Few queries on a small mesh are summed
    triangle by triangle. Otherwise the mesh is closed by strips running from its boundary edges
    to infinity, and the number is found as the signed crossings of one ray, a whole number, plus
    the solid angles of the strips. The cost is one pass over the faces and the queries times the
    boundary edges, whatever the mesh: closed, open, non-manifold, inconsistently wound, or with
    the vertices of its faces never merged. That path returns the same bits on every run.

    A point exactly on the surface is in the jump between two values and may get either; at a mesh
    vertex the faces that meet there add nothing.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` mesh vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index array.
    points
        ``(m,)`` query positions in space.
    tiled
        When ``True`` (default), find the numbers as above. The sum over the triangles then takes
        one thread per ``(query, face slice)``, each walking a strided slice of about
        [`ITEMS_PER_QUERY_SLICE`][ordito.proximity.ITEMS_PER_QUERY_SLICE] faces and adding it with
        one ``wp.atomic_add``, so that sum's order is nondeterministic and the result can differ in
        the last float32 digits between runs. When ``False``, each query thread loops over all
        faces serially -- orders of magnitude slower on large meshes, but the fixed left-to-right
        summation makes it the exact-sum reference.

    Returns
    -------
    wp.array[wp.float32]
        ``(m,)`` winding numbers.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``points`` are not all on one device.

    Examples
    --------
    About ``1`` at the centre of a closed sphere and about ``0`` outside it:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    points = wp.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=wp.vec3)
    winding = od.proximity.winding_number(vertices, faces, points)
    print(f"{winding.numpy()[0]:.3f}")  # 1.000
    print((winding.numpy() > 0.5).tolist())  # [True, False]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, points=points)
    device = points.device
    n_queries = points.size
    n_faces = faces.size // 3
    if n_queries == 0:
        return _launch.empty(0, dtype=wp.float32, device=device)
    if n_faces == 0:
        return _launch.zeros(n_queries, dtype=wp.float32, device=device)
    if tiled:
        on_cuda = wp.get_device(device).is_cuda
        from_pairs = _WINDING_RAYS_FROM_PAIRS_CUDA if on_cuda else _WINDING_RAYS_FROM_PAIRS_CPU
        if n_queries >= _WINDING_RAYS_FROM_QUERIES and n_queries * n_faces >= from_pairs:
            by_rays = _winding_number_by_rays(vertices, faces, points)
            if by_rays is not None:
                return by_rays

    out_winding = (
        _launch.zeros(n_queries, dtype=wp.float32, device=device)
        if tiled
        else _launch.empty(n_queries, dtype=wp.float32, device=device)
    )
    if tiled:
        n_face_slices = kernel_proximity.WINDING_NUMBER_TILED.slice_count(
            n_faces,
            n_queries,
            ITEMS_PER_QUERY_SLICE,
            min_slice=QUERY_SLICE_MIN,
            fill_threads=QUERY_SLICE_FILL_THREADS,
            device=cast("wp.Device", device),
        )
        kernel, dim = kernel_proximity.WINDING_NUMBER_TILED.launch_shape(n_queries, n_face_slices)
        _launch.launch(
            kernel,
            dim=dim,
            inputs=[
                vertices,
                faces,
                wp.int32(n_faces),
                wp.int32(n_face_slices),
                points,
                out_winding,
            ],
            device=device,
        )
    else:
        _launch.launch(
            kernel_proximity.winding_number,
            dim=n_queries,
            inputs=[vertices, faces, wp.int32(n_faces), points, out_winding],
            device=device,
        )
    return out_winding


def _winding_number_by_rays(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], points: wp.array[wp.vec3]
) -> wp.array[wp.float32] | None:
    """
    ``(m,)`` exact winding numbers by crossings and open edges (``kernels/algorithms/ray_winding``).

    ``None`` where a mesh has more open edges than faces, whose sum is the shorter: loose triangles.
    """
    device = wp.get_device(points.device)
    n_queries = points.size
    n_faces = faces.size // 3
    units, boxes, edges = ray_crossings(vertices, faces, points)
    n_edges = edges.size
    out_winding = _launch.empty(n_queries, dtype=wp.float32, device=device)
    slices = 0
    if n_edges > 0:
        table = _launch.zeros(1 << (4 * n_edges).bit_length(), dtype=wp.int64, device=device)
        open_count = _launch.zeros(1, dtype=wp.int32, device=device)
        start, end = _launch.carve(wp.vec3, [n_edges, n_edges], device)
        _launch.launch(
            kernel_ray_winding.tally_open_edges,
            dim=n_edges,
            inputs=[vertices, edges, table],
            device=device,
        )
        _launch.launch(
            kernel_ray_winding.keep_open_edges,
            dim=n_edges,
            inputs=[vertices, edges, table, open_count, start, end],
            device=device,
        )
        # Most of a mesh's edges listed is a mesh never welded or loose triangles, and only the
        # count of those that did not cancel tells which.
        if n_edges > n_faces and not is_deterministic():
            n_edges = int(read_scalar(open_count))
            if n_edges > n_faces:
                return None
        slices = 1
        if device.is_cuda:
            slices = max(1, min(n_edges // _RAY_STRIPS_PER_SLICE, _RAY_SLICE_THREADS // n_queries))
        _launch.launch(
            kernel_ray_winding.sum_open_strips,
            dim=(n_queries, slices),
            inputs=[start, end, open_count, wp.int32(slices), points, boxes, units, out_winding],
            device=device,
        )
    if slices != 1:
        _launch.launch(
            kernel_ray_winding.winding_turns,
            dim=n_queries,
            inputs=[units, points, out_winding],
            device=device,
        )
    return out_winding


def query_mesh_aabb_with_offsets(
    mesh: wp.Mesh,
    query_lower: wp.array[wp.vec3],
    query_upper: wp.array[wp.vec3],
    *,
    max_hits: int = 16,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Low-level mesh AABB query with per-query axis-aligned bounds.

    For each query primitive ``k``, tests intersection of ``[query_lower[k],
    query_upper[k]]`` against every triangle in ``mesh`` via ``wp.mesh_query_aabb``.
    At most ``max_hits`` candidate face indices are recorded per query.

    Any Warp mesh BVH answers it, whichever builder made the tree. When a query box holds more than
    ``max_hits`` triangles, which of them are kept follows the tree's traversal order, so two trees
    over the same mesh can keep different subsets.

    Parameters
    ----------
    mesh
        Target ``warp.Mesh``.
    query_lower
        ``(m,)`` lower corners of the query boxes, on the target device.
    query_upper
        ``(m,)`` upper corners of the query boxes.
    max_hits
        Maximum candidate faces recorded per query. Hits past this cap are dropped, so the
        result is a bounded sample rather than the full candidate set when a query straddles
        more than ``max_hits`` triangles.

    Returns
    -------
    candidate_indices_flat, offsets
        ``(n_hits,)`` candidate face indices and their ``(m + 1,)`` total-terminated ``offsets``,
        the prefix sum of per-query hit counts, ``n_hits == offsets[-1]``: query ``k`` owns
        ``candidate_indices_flat[offsets[k] : offsets[k + 1]]``. When ``m == 0`` the candidates are
        empty and ``offsets == [0]``.

    Raises
    ------
    ValueError
        If ``query_lower`` and ``query_upper`` have different lengths, or ``max_hits < 1``.
    RuntimeError
        If ``mesh``, ``query_lower`` and ``query_upper`` are not all on one device.

    Examples
    --------
    A small box around a corner of a unit cube overlaps the bounding boxes of the six triangles on
    the three sides meeting there; a box away from the cube overlaps none:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.box()
    mesh = wp.Mesh(points=vertices, indices=faces)
    lower = wp.array([[0.45, 0.45, 0.45], [2.0, 2.0, 2.0]], dtype=wp.vec3)
    upper = wp.array([[0.55, 0.55, 0.55], [3.0, 3.0, 3.0]], dtype=wp.vec3)
    candidates, offsets = od.proximity.query_mesh_aabb_with_offsets(mesh, lower, upper)
    print(offsets.numpy().tolist())  # [0, 6, 6]
    print(sorted(candidates.numpy().tolist()))  # [4, 6, 7, 9, 10, 11]
    ```
    """
    require_same_device(mesh=mesh, query_lower=query_lower, query_upper=query_upper)
    device = query_lower.device
    m = query_lower.size
    if query_upper.size != m:
        raise ValueError("query_lower and query_upper must have the same length")
    if max_hits < 1:
        raise ValueError("max_hits must be >= 1")

    if m == 0:
        return _launch.empty(0, dtype=wp.int32, device=device), _launch.zeros(
            1, dtype=wp.int32, device=device
        )

    # The counts are written behind the leading zero of the ``m + 1`` offsets buffer and scanned
    # there in place, so no separate count buffer is allocated; an all-zero count scans to all-zero
    # offsets, which is exactly what the empty case wants to return.
    offsets, hit_counts = offsets_buffer(m, device)
    lanes = _launch.walk_lanes(m, device)
    _launch.launch(
        kernel_proximity.query_mesh_aabb_count,
        dim=m * lanes,
        inputs=[query_lower, query_upper, mesh.id, wp.int32(max_hits), wp.int32(lanes), hit_counts],
        device=device,
    )
    # One 4-byte read of the total sizes the candidate buffer.
    total_hits = scan_count(hit_counts)
    if total_hits == 0:
        return _launch.empty(0, dtype=wp.int32, device=device), offsets

    candidate_indices_flat = _launch.empty(total_hits, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_proximity.query_mesh_aabb_neighbors,
        dim=m * lanes,
        inputs=[
            query_lower,
            query_upper,
            mesh.id,
            wp.int32(max_hits),
            offsets,
            wp.int32(lanes),
            candidate_indices_flat,
        ],
        device=device,
    )

    return candidate_indices_flat, offsets


def containing_faces_2d(
    vertices: wp.array[wp.vec2], faces: wp.array[wp.int32], points: wp.array[wp.vec2]
) -> wp.array[wp.int32]:
    """
    For each 2D query point, the triangle of a planar triangulation that contains it.

    Point location in the plane -- the primitive an inverse UV lookup needs, and the counterpart of
    [`ordito.texture`][]'s forward direction: ``remap_attribute_from_uv`` *samples an image* at a
    UV coordinate, where this answers which triangle of a UV atlas a coordinate falls in, and so
    which surface point it corresponds to. Pair it with
    [`points_to_barycentric`][ordito.triangles.points_to_barycentric] on the returned face to
    finish the inverse map.

    The triangulation must not overlap itself -- a UV atlas, a Delaunay triangulation, or the
    ``xy`` projection of a height field. Where triangles do overlap, each query gets one of the
    containing faces and which one is unspecified.

    Parameters
    ----------
    vertices
        ``(n_vertices,)`` planar vertex positions.
    faces
        ``(3 * n_faces,)`` flat triangle index buffer.
    points
        ``(m,)`` planar query positions.

    Returns
    -------
    wp.array[wp.int32]
        ``(m,)`` containing-triangle index per query on ``vertices.device``, or ``-1`` where the
        query lies outside the triangulation. A query exactly on a shared edge is inside *both* its
        triangles and which one is returned is not specified.

    Raises
    ------
    RuntimeError
        If ``vertices``, ``faces`` and ``points`` are not all on one device.

    Notes
    -----
    Two stages: a closest-point query against the triangulation lifted to the ``z = 0`` plane picks
    a candidate face -- sufficient because a point inside any triangle is at distance zero from it,
    so the *closest* triangle contains it whenever one does -- and a barycentric sign test on the
    query's own coordinates decides. That reuses the BVH ``wp.Mesh`` already builds, at the cost of
    one lifted ``wp.vec3`` copy of ``vertices``.

    The second stage is not redundant: deciding on the query radius alone misclassifies some
    queries, because an in-plane point's closest-point distance is not exactly zero in
    ``float32`` and no radius threshold separates every interior point from every exterior one.
    The barycentric test is much sharper, so the radius is only a search bound and there is no
    tolerance to tune.

    Building that BVH happens on every call, so a caller locating several point sets against the
    same triangulation pays for it each time -- there is no prebuilt-index entry point.

    See Also
    --------
    [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh]
    [`points_to_barycentric`][ordito.triangles.points_to_barycentric]
    [`remap_attribute_from_uv`][ordito.texture.remap_attribute_from_uv]

    Examples
    --------
    A unit square split along its diagonal into two triangles:

    ```python
    import warp as wp

    import ordito as od

    vertices = wp.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=wp.vec2)
    faces = wp.array([0, 1, 2, 0, 2, 3], dtype=wp.int32)
    points = wp.array([[0.8, 0.2], [0.2, 0.8], [2.0, 2.0]], dtype=wp.vec2)
    print(od.proximity.containing_faces_2d(vertices, faces, points).numpy().tolist())  # [0, 1, -1]
    ```
    """
    require_same_device(vertices=vertices, faces=faces, points=points)
    device = vertices.device
    m = points.size
    n_faces = faces.size // 3
    if m == 0:
        return _launch.empty(0, dtype=wp.int32, device=device)
    if n_faces == 0:
        return _launch.full(m, -1, dtype=wp.int32, device=device)

    # The search radius has to be in the triangulation's own units, so the kernel scales it off
    # the box the lifting launch reduces, on the device.
    lifted = _launch.empty(vertices.size, dtype=wp.vec3, device=device)
    corners = _launch.full(6, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_proximity.lift_vec2_and_bound,
        dim=kernel_reduce.chunks_1d(vertices.size),
        inputs=[vertices],
        outputs=[lifted, corners],
        device=device,
    )
    require_nonempty_mesh(faces, "containing_faces_2d")
    mesh, tree = searched_mesh(lifted, faces, None, m)
    out_face = _launch.empty(m, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_proximity.face_containing_point_2d,
        dim=m,
        inputs=[
            mesh_id(mesh),
            tree,
            vertices,
            faces,
            points,
            corners,
            _CONTAINMENT_SEARCH_SCALE,
            _CONTAINMENT_BARYCENTRIC_EPS,
            out_face,
        ],
        device=device,
    )
    return out_face
