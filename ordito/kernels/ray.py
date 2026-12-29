from collections.abc import Callable

import warp as wp

from ordito.kernels.algorithms.packed_tree import (
    packed_tree_face,
    packed_tree_hits,
    packed_tree_nearest,
)
from ordito.kernels.algorithms.wide_tree import wide_tree_hits, wide_tree_nearest
from ordito.kernels.array import append_slot, walk_item
from ordito.kernels.predicates import TieOperand, tie_edge_face

wp.set_module_options({"enable_backward": False})


# A ray's nearest hit ``(t, u, v, face)``, ``t`` negative when there is none and the face as the
# bits of the last component (``packed_tree.packed_tree_face``), and whether it hits at all: each
# over Warp's tree, through ``mesh_id``, and, through ``tree``, over the two layouts
# ``kernels/algorithms/packed_tree.py`` and ``wide_tree.py`` write; the other's arguments are
# unread. Every kernel below is built for the three (``by_tree``) and launched by the layout
# ``_common.ray_tree`` returns: the walks behind a branch in one body would cost it the registers of
# them all.


@wp.func
def nearest_hit(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.vec4:
    query = wp.mesh_query_ray(mesh_id, origin, direction, max_t)
    hit = wp.vec4(-1.0, 0.0, 0.0, 0.0)
    if query.result:
        hit = wp.vec4(query.t, query.u, query.v, wp.cast(query.face, wp.float32))
    return hit


@wp.func
def nearest_hit_packed_tree(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.vec4:
    return packed_tree_nearest(tree, origin, direction, max_t)


@wp.func
def nearest_hit_wide_tree(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.vec4:
    return wide_tree_nearest(tree, origin, direction, max_t)


@wp.func
def any_hit(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.bool:
    return wp.mesh_query_ray_anyhit(mesh_id, origin, direction, max_t)


@wp.func
def any_hit_packed_tree(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.bool:
    return packed_tree_hits(tree, origin, direction, max_t)


@wp.func
def any_hit_wide_tree(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.bool:
    return wide_tree_hits(tree, origin, direction, max_t)


NEAREST_HIT = (nearest_hit, nearest_hit_packed_tree, nearest_hit_wide_tree)
ANY_HIT = (any_hit, any_hit_packed_tree, any_hit_wide_tree)


def by_tree(
    name: str, build: Callable[[str, wp.Function], wp.Kernel], walks: tuple[wp.Function, ...]
) -> tuple[wp.Kernel, ...]:
    """Build a kernel for each of ``walks``, in the order of ``_common.ray_tree``'s layouts."""
    suffixes = ("", "_packed_tree", "_wide_tree")
    return tuple(build(name + s, walk) for s, walk in zip(suffixes, walks, strict=True))


@wp.func
def first_hit_record(
    cast_ray: wp.Function,
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
    both_ways: wp.bool,
) -> tuple[wp.vec3, wp.float32, wp.int32, wp.vec3]:
    # A ray's first hit: its location, its distance along the unit ray, the face (-1 on a miss)
    # and the hit's weights on that face's three corners in order (``mesh_eval_position``'s
    # ``(u, v, 1 - u - v)``); ``direction`` need not be unit length. A miss is the origin, an
    # infinite distance, ``-1`` and zero weights. With ``both_ways`` the ray is also cast along
    # ``-direction`` and the nearer hit wins, a backward one carrying a negative distance; a tie
    # keeps the forward hit.
    #
    # The face index carries the hit test -- every consumer reads it that way -- so there is no
    # separate hit flag to keep in step with it. The location is ``origin + t * direction``, the
    # same ``float32`` expression on both sides of the cast.
    #
    # The casts take their rays in index order. Taking them in the Hilbert order of their origins
    # (``_common.space_filling_order``, as the tree searches do) was measured over Warp's tree and
    # declined (2026-11-11, CUDA, the sort included): rays fired from a shell around the mesh lose
    # at every size (1.04-1.18x at 2**20 rays, 1.1-1.65x below), the ordered cast itself at par,
    # while rays leaving the surface gain from 2**18 (0.73-0.87x; 0.46-0.59x at 2**20). Telling the
    # two apart takes a sampled test and a readback, a host sync these casts do not otherwise make.
    unit_direction = wp.normalize(direction)
    location = origin
    distance = wp.float32(wp.inf)
    face = wp.int32(-1)
    weights = wp.vec3(0.0, 0.0, 0.0)
    hit = cast_ray(mesh_id, tree, origin, unit_direction, max_t)
    if hit[0] >= 0.0:
        location = origin + unit_direction * hit[0]
        distance = hit[0]
        face = packed_tree_face(hit)
        weights = wp.vec3(hit[1], hit[2], wp.float32(1.0) - hit[1] - hit[2])
    if both_ways:
        hit = cast_ray(mesh_id, tree, origin, -unit_direction, max_t)
        if hit[0] >= 0.0 and hit[0] < wp.abs(distance):
            location = origin - unit_direction * hit[0]
            distance = -hit[0]
            face = packed_tree_face(hit)
            weights = wp.vec3(hit[1], hit[2], wp.float32(1.0) - hit[1] - hit[2])
    return location, distance, face, weights


@wp.func
def longest_ray_distance(
    cast_ray: wp.Function,
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
    planar_tol: wp.float32,
) -> wp.float32:
    # ``direction`` need not be unit length; the offset walk below assumes a unit ray.
    #
    # The 64-step cap bounds how many hits inside ``planar_tol`` of the origin the walk will step
    # over before giving up, and exhausting it returns ``wp.inf`` -- i.e. reports the ray as
    # unobstructed when it is not. Reaching that needs 64 surfaces stacked within one
    # ``planar_tol`` band along one ray, which takes coincident or duplicated geometry rather
    # than a fine mesh; a caller who has that should dedupe (``repair.merge_vertices``) instead of
    # raising the cap, since every extra step is a full BVH descent for every ray in the launch.
    unit_direction = wp.normalize(direction)
    t_offset = wp.float32(0.0)
    cur_origin = origin
    for _i in range(64):
        remaining = max_t - t_offset
        if remaining <= wp.float32(0.0):
            break
        t = cast_ray(mesh_id, tree, cur_origin, unit_direction, remaining)[0]
        if t < 0.0:
            break
        dist = t_offset + t
        if dist > planar_tol:
            return dist
        t_offset = t_offset + t + planar_tol
        cur_origin = origin + unit_direction * t_offset
        if t_offset >= max_t:
            break
    return wp.inf


def _first_hits_kernel(name: str, cast_ray: wp.Function) -> wp.Kernel:
    """``ray.first_hits``: every ray's ``first_hit_record`` at its own index."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        both_ways: wp.bool,
        out_locations: wp.array[wp.vec3],
        out_distances: wp.array[wp.float32],
        out_faces: wp.array[wp.int32],
        out_barycentric: wp.array[wp.vec3],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        location, distance, face, weights = first_hit_record(
            cast_ray, mesh_id, tree, ray_origins[i], ray_directions[i], max_t, both_ways
        )
        out_locations[i] = location
        out_distances[i] = distance
        out_faces[i] = face
        out_barycentric[i] = weights

    return wp.kernel(cast_rays, name=name)


FIRST_HITS = by_tree("first_hits", _first_hits_kernel, NEAREST_HIT)


def _first_faces_kernel(name: str, cast_ray: wp.Function) -> wp.Kernel:
    """``ray.intersects_first``: the face each ray hits first, -1 on a miss."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        out_faces: wp.array[wp.int32],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        _location, _distance, face, _weights = first_hit_record(
            cast_ray, mesh_id, tree, ray_origins[i], ray_directions[i], max_t, False
        )
        out_faces[i] = face

    return wp.kernel(cast_rays, name=name)


FIRST_FACES = by_tree("first_faces", _first_faces_kernel, NEAREST_HIT)


# Single-pass compaction: each ray that hits claims one output slot, in arrival order (one
# atomic a warp, ``append_slot``); the deterministic setting takes ``first_hit_flags``.
def _first_hit_append_kernel(name: str, cast_ray: wp.Function) -> wp.Kernel:
    """``ray.intersects_location``'s hits, each in the next output slot."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        out_index_ray: wp.array[wp.int32],
        out_index_tri: wp.array[wp.int32],
        out_locations: wp.array[wp.vec3],
        out_count: wp.array[wp.int32],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        location, _distance, face, _weights = first_hit_record(
            cast_ray, mesh_id, tree, ray_origins[i], ray_directions[i], max_t, False
        )
        if face >= 0:
            slot = append_slot(out_count, 0)
            out_index_ray[slot] = i
            out_index_tri[slot] = face
            out_locations[slot] = location

    return wp.kernel(cast_rays, name=name)


FIRST_HIT_APPEND = by_tree("first_hit_append", _first_hit_append_kernel, NEAREST_HIT)


# Every ray's hit at its own index and a ``0`` / ``1`` hit flag, which the wrapper scans in
# place and ``compact_scanned_hits`` compacts in ascending ray order.
def _first_hit_flags_kernel(name: str, cast_ray: wp.Function) -> wp.Kernel:
    """``first_hit_append``'s ray-ordered form, for the deterministic setting."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        out_faces: wp.array[wp.int32],
        out_locations: wp.array[wp.vec3],
        out_flags: wp.array[wp.int32],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        location, _distance, face, _weights = first_hit_record(
            cast_ray, mesh_id, tree, ray_origins[i], ray_directions[i], max_t, False
        )
        out_faces[i] = face
        out_locations[i] = location
        out_flags[i] = wp.where(face >= 0, 1, 0)

    return wp.kernel(cast_rays, name=name)


FIRST_HIT_FLAGS = by_tree("first_hit_flags", _first_hit_flags_kernel, NEAREST_HIT)


@wp.kernel
def compact_scanned_hits(
    faces: wp.array[wp.int32],
    locations: wp.array[wp.vec3],
    inclusive: wp.array[wp.int32],
    out_index_ray: wp.array[wp.int32],
    out_index_tri: wp.array[wp.int32],
    out_locations: wp.array[wp.vec3],
) -> None:
    # The hits ``first_hit_flags`` wrote, at their rank in its scanned flags.
    i = wp.int32(wp.tid())
    face = faces[i]
    if face >= 0:
        slot = inclusive[i] - 1
        out_index_ray[slot] = i
        out_index_tri[slot] = face
        out_locations[slot] = locations[i]


def _any_hits_kernel(name: str, hits: wp.Function) -> wp.Kernel:
    """``ray.intersects_any``: whether each ray hits."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        out_hits: wp.array[wp.bool],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        direction = wp.normalize(ray_directions[i])
        out_hits[i] = hits(mesh_id, tree, ray_origins[i], direction, max_t)

    return wp.kernel(cast_rays, name=name)


ANY_HITS = by_tree("any_hits", _any_hits_kernel, ANY_HIT)


def _longest_rays_kernel(name: str, cast_ray: wp.Function) -> wp.Kernel:
    """``ray.longest_ray``: each ray's ``longest_ray_distance``."""

    def cast_rays(
        mesh_id: wp.uint64,
        tree: wp.array[wp.vec4],
        ray_origins: wp.array[wp.vec3],
        ray_directions: wp.array[wp.vec3],
        max_t: wp.float32,
        lanes: wp.int32,
        planar_tol: wp.float32,
        out_distances: wp.array[wp.float32],
    ) -> None:
        i = walk_item(wp.int32(wp.tid()), lanes)
        if i < 0:
            return
        out_distances[i] = longest_ray_distance(
            cast_ray, mesh_id, tree, ray_origins[i], ray_directions[i], max_t, planar_tol
        )

    return wp.kernel(cast_rays, name=name)


LONGEST_RAYS = by_tree("longest_rays", _longest_rays_kernel, NEAREST_HIT)


# -- segment casts (``Impl::RayCast``) -------------------------------------------------------------
# ``segment_hits``: Manifold's ``RayCast``, through ``predicates.tie_edge_face``. Its kernels
# build unfused, each in a module of its own (``fuse_fp`` is a module option), so every hit is
# Manifold's bit for bit.


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def segment_edge_mesh(
    origins: wp.array[wp.vec3],
    endpoints: wp.array[wp.vec3],
    out_positions: wp.array[wp.vec3d],
    out_faces: wp.array[wp.int32],
    out_mates: wp.array[wp.int32],
) -> None:
    # ``RayCast``'s one-edge mesh a segment: halfedge ``3 s`` runs origin -> endpoint, ``3 s + 1``
    # back, the third closes the storage.
    s = wp.int32(wp.tid())
    out_positions[2 * s] = wp.vec3d(origins[s])
    out_positions[2 * s + 1] = wp.vec3d(endpoints[s])
    out_faces[3 * s] = 2 * s
    out_faces[3 * s + 1] = 2 * s + 1
    out_faces[3 * s + 2] = 2 * s
    out_mates[3 * s] = 3 * s + 1
    out_mates[3 * s + 1] = 3 * s
    out_mates[3 * s + 2] = -1


@wp.func
def segment_direction(ray_pos: wp.array[wp.vec3d], s: wp.int32) -> wp.vec3:
    return wp.vec3(ray_pos[2 * s + 1]) - wp.vec3(ray_pos[2 * s])


# The ray walks' reach, in segment lengths: a little past the endpoint, so the walk's ``float32``
# rounding never drops a face the exact predicate would keep.
SEGMENT_REACH = wp.float32(1.0001)


# Each segment's hits are found in four passes, as ``boolean``'s edge crossings are: its ray walks
# the face tree twice, counting its candidate faces and then writing them;
# ``decide_segment_candidates`` decides each (segment, face) candidate in a thread of its own; and
# a thread a segment moves its hits into place in order along it. A thread a segment deciding its
# candidates in turn, once to count and again to write, cost the walks twice over (2026-11-21:
# 10.9 + 5.3 ms device time for 262 k random segments through a 328 k-face sphere).


@wp.kernel(enable_backward=False, module="unique")
def count_segment_candidates(
    ray_pos: wp.array[wp.vec3d], bvh_b: wp.uint64, out_counts: wp.array[wp.int32]
) -> None:
    # How many faces' boxes (padded past ``float32`` rounding) each segment passes through.
    s = wp.int32(wp.tid())
    query = wp.bvh_query_ray(bvh_b, wp.vec3(ray_pos[2 * s]), segment_direction(ray_pos, s))
    face = wp.int32(0)
    count = wp.int32(0)
    while wp.bvh_query_next(query, face, SEGMENT_REACH + wp.float32(0.0)):
        count += 1
    out_counts[s] = count


@wp.kernel(enable_backward=False, module="unique")
def write_segment_candidates(
    ray_pos: wp.array[wp.vec3d],
    bvh_b: wp.uint64,
    offsets: wp.array[wp.int32],
    out_segment: wp.array[wp.int32],
    out_face: wp.array[wp.int32],
) -> None:
    # The candidates ``count_segment_candidates`` counted, in the walk's order.
    s = wp.int32(wp.tid())
    slot = offsets[s]
    stop = offsets[s + 1]
    if slot == stop:
        return
    query = wp.bvh_query_ray(bvh_b, wp.vec3(ray_pos[2 * s]), segment_direction(ray_pos, s))
    face = wp.int32(0)
    while wp.bvh_query_next(query, face, SEGMENT_REACH + wp.float32(0.0)):
        if slot < stop:
            out_segment[slot] = s
            out_face[slot] = face
            slot += 1


@wp.kernel(enable_backward=False, module="unique", module_options={"fuse_fp": False})
def decide_segment_candidates(
    rays: TieOperand,
    mesh: TieOperand,
    tol: wp.float64,
    segments: wp.array[wp.int32],
    candidate_faces: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_parameters: wp.array[wp.float64],
    out_points: wp.array[wp.vec3d],
    out_signs: wp.array[wp.int32],
) -> None:
    # One (segment, face) candidate: whether the segment crosses the face, its parameter there in
    # [0, 1] along the segment's dominant axis, the crossing (``Kernel12`` of the segment's
    # forward halfedge, the segments still and the mesh moved, ``Moved::Still`` and
    # ``Moved::Queried``) and its sign, negative where the segment enters; the hit flag goes into
    # the unzeroed ``(n_candidates + 1,)`` offsets after their leading zero.
    c = wp.int32(wp.tid())
    if c == 0:
        out_offsets[0] = 0
    s = segments[c]
    x12, point = tie_edge_face(3 * s, candidate_faces[c], rays, mesh, tol, 1)
    hit = wp.bool(False)
    t = wp.float64(0.0)
    if x12 != 0 and wp.isfinite(point[0]):
        origin = rays.positions[2 * s]
        direction = rays.positions[2 * s + 1] - origin
        a = wp.vec3d(wp.abs(direction[0]), wp.abs(direction[1]), wp.abs(direction[2]))
        axis = wp.int32(2)
        if a[0] > a[1] and a[0] > a[2]:
            axis = wp.int32(0)
        elif a[1] > a[2]:
            axis = wp.int32(1)
        t = (point[axis] - origin[axis]) / direction[axis]
        hit = t >= wp.float64(0.0) and t <= wp.float64(1.0)
    out_offsets[c + 1] = wp.where(hit, 1, 0)
    out_parameters[c] = t
    out_points[c] = point
    out_signs[c] = x12


@wp.kernel(enable_backward=False, module="unique")
def write_segment_hits(
    candidate_offsets: wp.array[wp.int32],
    hit_offsets: wp.array[wp.int32],
    candidate_faces: wp.array[wp.int32],
    parameters: wp.array[wp.float64],
    points: wp.array[wp.vec3d],
    signs: wp.array[wp.int32],
    fnormal_b: wp.array[wp.vec3d],
    face_to_input: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_parameters: wp.array[wp.float64],
    out_points: wp.array[wp.vec3],
    out_normals: wp.array[wp.vec3],
    out_crossings: wp.array[wp.int32],
) -> None:
    # Each segment's hits in order along it, ties by the face's index in the solid (``RayCast``'s
    # internal triangle order): the face (as the caller numbered it), the parameter, the
    # crossing, the face's normal and the crossing's direction (+1 entering, ``-Kernel12``); and
    # its first hit's slot, a thread past the last segment writing the total.
    s = wp.int32(wp.tid())
    first_candidate = candidate_offsets[s]
    first = hit_offsets[first_candidate]
    out_offsets[s] = first
    if s == candidate_offsets.shape[0] - 1:
        return
    slot = first
    for c in range(first_candidate, candidate_offsets[s + 1]):
        if hit_offsets[c + 1] == hit_offsets[c]:
            continue
        face = candidate_faces[c]
        t = parameters[c]
        at = slot
        while at > first and (
            out_parameters[at - 1] > t
            or (out_parameters[at - 1] == t and candidate_faces[out_crossings[at - 1]] > face)
        ):
            out_faces[at] = out_faces[at - 1]
            out_parameters[at] = out_parameters[at - 1]
            out_points[at] = out_points[at - 1]
            out_normals[at] = out_normals[at - 1]
            out_crossings[at] = out_crossings[at - 1]
            at -= 1
        out_faces[at] = face_to_input[face]
        out_parameters[at] = t
        out_points[at] = wp.vec3(points[c])
        out_normals[at] = wp.vec3(fnormal_b[face])
        # The candidate, until every hit is placed: its solid face orders ties.
        out_crossings[at] = c
        slot += 1
    for k in range(first, slot):
        out_crossings[k] = wp.int32(0) - signs[out_crossings[k]]
