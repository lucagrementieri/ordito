import warp as wp

from ordito.constants import (
    FLOAT32_INF_CONSTANT,
    FLOAT64_INF_CONSTANT,
    TILE_1D,
    TOLERANCE_MERGE_CONSTANT,
    TWO_PI,
)
from ordito.kernels import triangles as kernel_triangles
from ordito.kernels.algorithms.box_runs import (
    RUN_ITEMS,
    RunGaps,
    RunLevels,
    climb_run_boxes,
    run_gap_sq,
    run_levels,
    warp_lane_of_min,
)
from ordito.kernels.algorithms.packed_tree import (
    NEAR_FACES,
    RAY_CROSSINGS,
    packed_tree_closest,
    packed_tree_closest_alone,
    packed_tree_face,
    packed_tree_near_faces,
    rounding_slack,
    searched_corner,
    searched_position,
)
from ordito.kernels.array import (
    CURVE_HILBERT,
    RegisterBlockedTable,
    append_slot,
    atomic_min_packed_box,
    atomic_min_unless_below,
    declare_block_dims,
    lattice_brick_node,
    lattice_holds,
    lattice_position,
    lift_vec2,
    morton_frame,
    ordered_item,
    point_curve_code,
    popcount32,
    to_vec3,
    to_vec3d,
    walk_item,
)
from ordito.kernels.halfedge import halfedge_destination, halfedge_endpoints
from ordito.kernels.neighbors import (
    MAX_SEARCH_ATTEMPTS,
    attempt_radius,
    bvh_nearest_point,
    next_search_radius,
    search_radius_bounds,
)
from ordito.kernels.predicates import (
    barycentric_2d,
    closest_point_on_segment,
    is_in_aabb,
    is_strictly_inside_aabb,
    point_triangle_offset,
    segment_aabb,
    triangle_aabb,
    triangle_area_vector,
    triangle_triangle_distance_sq,
    triangles_farther_than,
    vec3_equal,
    vector_angle,
)
from ordito.kernels.reduce import (
    block_chunk,
    block_sum,
    load_coherent_float,
    load_coherent_int,
    load_coherent_vec3,
    load_coherent_vec3d,
    load_coherent_vec4,
    minmax_vec3_chunk,
    thread_fence,
    warp_ballot,
    warp_lanes_sum_float32,
    warp_lowest_lane,
)

wp.set_module_options({"enable_backward": False})

# ``nearest_face_pairs`` publishes each thread's best squared distance so that every other can prune
# against it, loosened by this factor. Published exactly, the first thread to reach the minimum
# would prune the winning candidate of every face tied with it (the common case: each face around
# the vertex realising the closest approach), and which face comes back as ``face_a`` would follow
# the schedule rather than the lowest index. A few ``float32`` roundings suffice: every publication
# is a ``float64`` distance rounded once, and what is pruned is pruned by a lower bound that carries
# its own rounding. At 1e-4 the calls took 1.0-1.45x.
_GLOBAL_BEST_RELAX = wp.float32(1.0 + 4e-6)

# ...and a floor under that publication, for the one distance the relaxation cannot loosen: ``0``.
# The prune skips a candidate whose box gap is ``>=`` the limit, so once some thread publishes an
# exact zero every other thread's zero-gap candidates -- the crossings of every other face that
# touches the target -- are skipped, and which face comes back as ``face_a`` is whichever thread
# published first rather than the lowest index. The wrapper floors its seed at the same value for
# the same reason. Measured before the floor: CUDA returned a different ``face_a`` than the cpu
# device on overlapping pairs, and not always the same one twice.
_MIN_POSITIVE_FLOAT32 = wp.float32(1.1754943508222875e-38)

# ``mesh_to_mesh_distance``'s two running scalars, one ``float32`` buffer: the published squared
# distance every face prunes against, and the brute-force corner seed that caps the sampled queries.
# They stay on the device, so the walk is issued behind the sampling with no readback in between.
BEST_SQ_SLOT = wp.int32(0)
SEED_SQ_SLOT = wp.int32(1)


@wp.func
def publish_best_sq(global_best_sq: wp.array[wp.float32], distance_sq: wp.float32) -> None:
    # Publish a real squared distance between the surfaces into the running prune limit, relaxed by
    # ``_GLOBAL_BEST_RELAX`` and floored at ``_MIN_POSITIVE_FLOAT32`` for the reasons above. The
    # map is monotone in ``distance_sq``, so the minimum of the publications is the publication of
    # the minimum: the sampled bound phase seeds the limit with this rule too, one point at a time.
    # A read before the atomic (``atomic_min_unless_below``) is not worth it: the walkers publish
    # rarely enough that the slot does not contend.
    wp.atomic_min(
        global_best_sq,
        BEST_SQ_SLOT,
        wp.max(distance_sq * _GLOBAL_BEST_RELAX, _MIN_POSITIVE_FLOAT32),
    )


# The largest finite ``float32``'s bits.
_FLOAT32_MAX_BITS = wp.int32(0x7F7FFFFF)


@wp.func
def publish_crossing(global_best_sq: wp.array[wp.float32], f: wp.int32) -> None:
    # Publish that query face ``f`` touches the target, in the slot ``publish_best_sq`` writes: a
    # negative value, so it is under every distance, the more so the lower ``f`` is. The lowest such
    # face is the answer, so a face above it has nothing left to find.
    wp.atomic_min(
        global_best_sq, BEST_SQ_SLOT, wp.float32(0.0) - wp.cast(_FLOAT32_MAX_BITS - f, wp.float32)
    )


@wp.func
def shared_limit(global_best_sq: wp.array[wp.float32], f: wp.int32) -> wp.float32:
    # The squared distance published so far, as query face ``f``'s limit: ``0`` where a lower face
    # touches the target, which prunes everything, and the floor where a higher one does.
    #
    # From L2: another block's atomic leaves this SM's L1 line as it was, and a walk that never saw
    # the limit fall took up to 94x (12 faces, a block or two, against ``dragon``).
    limit = load_coherent_float(global_best_sq, BEST_SQ_SLOT)
    if limit < 0.0:
        crossing = _FLOAT32_MAX_BITS - wp.cast(wp.float32(0.0) - limit, wp.int32)
        limit = wp.where(crossing < f, wp.float32(0.0), _MIN_POSITIVE_FLOAT32)
    return limit


@wp.func
def closest_face_by(
    walk: wp.Function, mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.int32, wp.float32, wp.float32]:
    # ``closest_face`` with the walk of ``tree`` given.
    if tree:
        nearest = walk(tree, p, max_dist)
        if nearest[0] < 0.0:
            return wp.int32(-1), wp.float32(0.0), wp.float32(0.0)
        u = wp.float32(1.0) - nearest[1] - nearest[2]
        return packed_tree_face(nearest), u, nearest[1]
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    if query.result:
        return query.face, query.u, query.v
    return wp.int32(-1), wp.float32(0.0), wp.float32(0.0)


@wp.func
def closest_face(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.int32, wp.float32, wp.float32]:
    # The face closest to ``p`` within ``max_dist`` and its closest point's first two corner
    # weights (``mesh_eval_position``'s ``u`` and ``v``); face ``-1`` for a miss.
    #
    # Over ``tree``, the copy of the mesh's BVH ``_common.point_tree`` lays out for many queries, or
    # Warp's own walk where a caller passes ``None``: one answer either way, to the face named among
    # equally near ones. The choice is warp-uniform and free here, both walks in one kernel taking
    # the registers of the wider and the time of the one that runs; a ray's two are not
    # (``kernels/ray.py``).
    #
    # What a caller computes from the answer may still round an ulp apart between the two: the
    # compiler can copy it into both arms and fuse its products differently
    # (``signed_distance_on_mesh_pseudonormal`` does, in 2-4 % of distances).
    face, u, v = closest_face_by(packed_tree_closest, mesh_id, tree, p, max_dist)
    return face, u, v


@wp.func
def closest_face_alone(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> wp.int32:
    # ``closest_face``'s face, by ``packed_tree_closest_alone``.
    face, _u, _v = closest_face_by(packed_tree_closest_alone, mesh_id, tree, p, max_dist)
    return face


# What a lane without a query of its own asks ``closest_face`` for: a point near nothing, so that it
# is in the call to help with the other lanes' walks (``packed_tree_closest``).
# A function, since a vector constant cannot hold an infinity.
@wp.func
def no_point() -> wp.vec3:
    return wp.vec3(wp.inf, wp.inf, wp.inf)


@wp.func
def walk_row(order: wp.array[wp.int32], item: wp.int32) -> wp.int32:
    # ``ordered_item`` of a walk's item (``walk_item``), an idle lane's ``-1`` as it is.
    if item < 0:
        return item
    return ordered_item(order, item)


@wp.func
def query_point(
    points: wp.array[wp.vec3], order: wp.array[wp.int32], item: wp.int32
) -> tuple[wp.vec3, wp.int32]:
    # The point searched for by walk ``item`` (``walk_item``) and its row, in ``order`` (index order
    # for ``None``); ``no_point`` and ``-1`` for an idle lane.
    row = walk_row(order, item)
    if row < 0:
        return no_point(), row
    return points[row], row


@wp.func
def closest_point_query_barycentric(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32, wp.vec3]:
    # One point's closest point on the mesh, its distance, the face carrying it and the point's
    # weights on that face's three corners in order (``mesh_eval_position``'s
    # ``(u, v, 1 - u - v)``); a miss returns the query point, ``max_dist``, ``-1`` and zero
    # weights, so the sentinel convention lives in one place.
    #
    # Named rather than left inline in the kernel below because ``registration``'s ICP loop fuses
    # this query with the passes that consume its answer, and a cross-reference in prose is a
    # claim only a shared function can keep true.
    face, u, v = closest_face(mesh_id, tree, p, max_dist)
    if face >= 0:
        closest = searched_position(mesh_id, tree, face, u, v)
        return closest, wp.length(p - closest), face, wp.vec3(u, v, wp.float32(1.0) - u - v)
    return p, max_dist, wp.int32(-1), wp.vec3(0.0, 0.0, 0.0)


@wp.func
def closest_point_query(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32]:
    # ``closest_point_query_barycentric`` without the weights, for the callers that read only
    # the point, its distance and its face.
    closest, distance, face, _weights = closest_point_query_barycentric(mesh_id, tree, p, max_dist)
    return closest, distance, face


@wp.func
def closest_point_query_within_barycentric(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, bound: wp.float32, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32, wp.vec3]:
    # ``closest_point_query_barycentric`` at ``max_dist``, asked first within ``bound``: the
    # caller's estimate of the distance (a surface point known to be that near, with slack for a
    # box distance rounding above a face distance). Warp seeds its pruning with the bound, so a far
    # sibling the nearest-first descent would push and re-test later is never pushed. A hit is the
    # unbounded query's answer bit for bit (pruning skips only nodes farther than the running best,
    # and the visit order does not depend on it); a miss asks again at ``max_dist``.
    closest = p
    distance = max_dist
    face = wp.int32(-1)
    weights = wp.vec3(0.0, 0.0, 0.0)
    if bound < max_dist:
        closest, distance, face, weights = closest_point_query_barycentric(mesh_id, tree, p, bound)
    if face < 0:
        closest, distance, face, weights = closest_point_query_barycentric(
            mesh_id, tree, p, max_dist
        )
    return closest, distance, face, weights


@wp.func
def closest_point_query_within(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, bound: wp.float32, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32]:
    # ``closest_point_query_within_barycentric`` without the weights.
    closest, distance, face, _weights = closest_point_query_within_barycentric(
        mesh_id, tree, p, bound, max_dist
    )
    return closest, distance, face


# One query in this many, in search order, is answered first and seeds the bound of the others in
# its run (``closest_face_seeds``, ``_common.closest_face_seeds``).
#
# 2026-12-27, CUDA, the query launches alone, seeded / plain, a mesh against its copy: 5 % of the
# diagonal off, lucy 0.79x (547 -> 432 ms a direction), dragon subdivided to 7.0 M vertices 0.84x,
# to 1.7 M 1.09x, dragon 1.31x; 1 % off, lucy 0.98x; a copy 1e-3 of the diagonal off, lucy 1.07x
# (59 -> 63 ms); 4 M queries uniform in the box 0.78-0.86x at every mesh size, 1 M 0.92-1.13x. The
# ceiling, each query bounded by its own answer, is 0.67-0.89x: a seed is worth a launch only where
# the search is long, hence the gate. Strides of 32 and 128 are at par with 64. Declined as the
# seed: the neighbour's distance plus the step to it, 0.92x on lucy at best; a bound carried from
# query to query in one thread, 1.11-1.44x on lucy. The CPU is at 0.97-1.06x either way.
CLOSEST_FACE_SEED_STRIDE = 64

# Slack of a seed's bound: relative, and in units of the largest coordinate's rounding. Without the
# second up to 7 queries in 10 000 missed their bound and searched twice; with it none did.
_SEED_SLACK = wp.float32(1.0001)
_SEED_SLACK_COORDINATE = wp.float32(4.8e-7)


@wp.func
def face_bound(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], face: wp.int32, p: wp.vec3
) -> wp.float32:
    # An upper bound on ``p``'s distance to the mesh: its distance to a point of ``face``, with
    # slack; infinite for a negative face. Any point of the face bounds the answer, so the nearest
    # one is only approximated: the plane's barycentric projection, clamped into the face.
    if face < 0:
        return wp.float32(wp.inf)
    a = searched_corner(mesh_id, tree, 3 * face)
    ab = searched_corner(mesh_id, tree, 3 * face + 1) - a
    ac = searched_corner(mesh_id, tree, 3 * face + 2) - a
    ap = p - a
    d_bb = wp.dot(ab, ab)
    d_bc = wp.dot(ab, ac)
    d_cc = wp.dot(ac, ac)
    d_b = wp.dot(ab, ap)
    d_c = wp.dot(ac, ap)
    determinant = wp.max(d_bb * d_cc - d_bc * d_bc, wp.float32(1e-30))
    v = wp.clamp((d_cc * d_b - d_bc * d_c) / determinant, 0.0, 1.0)
    w = wp.clamp((d_bb * d_c - d_bc * d_b) / determinant, 0.0, 1.0)
    offset = ap - (ab * v + ac * w) / wp.max(v + w, 1.0)
    return wp.length(offset) * _SEED_SLACK + wp.max(wp.abs(p)) * _SEED_SLACK_COORDINATE


@wp.func
def seed_bound(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    seeds: wp.array[wp.int32],
    slot: wp.int32,
    p: wp.vec3,
) -> wp.float32:
    # ``face_bound`` of the seed face at ``slot``, infinite when there are no seeds.
    if seeds.shape[0] == 0:
        return wp.float32(wp.inf)
    return face_bound(mesh_id, tree, seeds[slot], p)


@wp.func
def face_offset_d(mesh_id: wp.uint64, face: wp.int32, p: wp.vec3d) -> wp.vec3d:
    # ``p`` minus its closest point on one mesh face, in ``float64``.
    corner = face * 3
    a = wp.vec3d(wp.mesh_get_point(mesh_id, corner))
    b = wp.vec3d(wp.mesh_get_point(mesh_id, corner + 1))
    c = wp.vec3d(wp.mesh_get_point(mesh_id, corner + 2))
    return point_triangle_offset(p, a, b, c)


# Reads of a ``wp.Bvh``'s nodes, which no Warp builtin exposes (``warp/native/bvh.h``): a node's box
# corner (``side`` 0 lower, 1 upper), its two packed indices (a leaf's range ``[first, second)`` in
# ``primitive_indices``, an internal node's two children), its leaf bit, the primitive at a
# position of ``primitive_indices`` and the root node. The layout is Warp's: re-probe these at every
# Warp upgrade. A walk from the root needs no node count, and none is read: ``max_nodes`` is the
# ``2n - 1`` capacity every builder allocates, and ``num_nodes`` is whatever the native stack held
# on a CUDA LBVH, whose builder never writes it.
_BVH_NODE_BOUND = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
const wp::BVHPackedNodeHalf* half = side == 0 ? bvh.node_lowers : bvh.node_uppers;
const wp::BVHPackedNodeHalf n = wp::bvh_load_node(half, node);
return wp::vec3(n.x, n.y, n.z);
"""
_BVH_NODE_INDEX = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
const wp::BVHPackedNodeHalf* half = side == 0 ? bvh.node_lowers : bvh.node_uppers;
const wp::BVHPackedNodeHalf n = wp::bvh_load_node(half, node);
return (int)n.i;
"""
_BVH_NODE_IS_LEAF = "return (int)wp::bvh_load_node(((wp::BVH*)bvh_id)->node_lowers, node).b;"
_BVH_PRIMITIVE = "return ((wp::BVH*)bvh_id)->primitive_indices[position];"
_BVH_ROOT = "return *((wp::BVH*)bvh_id)->root;"


@wp.func_native(_BVH_NODE_BOUND)
def bvh_node_bound(bvh_id: wp.uint64, node: wp.int32, side: wp.int32) -> wp.vec3: ...


@wp.func_native(_BVH_NODE_INDEX)
def bvh_node_index(bvh_id: wp.uint64, node: wp.int32, side: wp.int32) -> wp.int32: ...


@wp.func_native(_BVH_NODE_IS_LEAF)
def bvh_node_is_leaf(bvh_id: wp.uint64, node: wp.int32) -> wp.int32: ...


@wp.func_native(_BVH_PRIMITIVE)
def bvh_primitive(bvh_id: wp.uint64, position: wp.int32) -> wp.int32: ...


@wp.func_native(_BVH_ROOT)
def bvh_root(bvh_id: wp.uint64) -> wp.int32: ...


# ``nearest_offset_within``'s walk over a mesh's ``wp.Bvh``, in place of ``wp.bvh_query_sphere``.
# The tree's arrays are read through addresses taken once: read through the id at every node, a
# node's load waits on a load of its array's address (the walk 1.05-1.07x). Slot 0 is
# ``node_lowers``, 1 ``node_uppers``, 2 ``primitive_indices``, 3 ``item_lowers``, 4
# ``item_uppers``. The layout is Warp's (``warp/native/bvh.h``): re-probe at every upgrade.
_BVH_BALL_ARRAY = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
if (slot == 0) return (uint64_t)bvh.node_lowers;
if (slot == 1) return (uint64_t)bvh.node_uppers;
if (slot == 2) return (uint64_t)bvh.primitive_indices;
if (slot == 3) return (uint64_t)bvh.item_lowers;
return (uint64_t)bvh.item_uppers;
"""


@wp.func_native(_BVH_BALL_ARRAY)
def bvh_ball_array(bvh_id: wp.uint64, slot: wp.int32) -> wp.uint64: ...


# One child of a ball walk, tested where its parent is popped: ``(-1 - first, end)`` for a leaf
# meeting the ball (primitives ``[first, end)`` of ``primitive_indices``), ``(left, right)`` for an
# internal node meeting it, and a negative second entry for a miss. ``radius_sq`` and the
# sphere-box test are ``wp.bvh_query_sphere``'s own, so the walk reaches the same leaves in the
# same order.
_BVH_BALL_CHILD = """
const wp::BVHPackedNodeHalf lower = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)lowers, node);
const wp::BVHPackedNodeHalf upper = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)uppers, node);
if (!wp::intersect_sphere_aabb(center, radius_sq, wp::vec3(lower.x, lower.y, lower.z),
                               wp::vec3(upper.x, upper.y, upper.z)))
    return wp::vec2i(0, -1);
if (lower.b)
    return wp::vec2i(-1 - (int)lower.i, (int)upper.i);
return wp::vec2i((int)lower.i, (int)upper.i);
"""


@wp.func_native(_BVH_BALL_CHILD)
def bvh_ball_child(
    lowers: wp.uint64, uppers: wp.uint64, node: wp.int32, center: wp.vec3, radius_sq: wp.float32
) -> wp.vec2i: ...


# The primitive at ``slot`` of a leaf meeting the ball, or -1 where its own box misses the ball:
# ``wp.bvh_query_sphere``'s item test, skipped as it is for a leaf of one primitive (whose box is
# the leaf's).
_BVH_BALL_PRIMITIVE = """
const int primitive = wp::bvh_load_int((const int*)primitives, slot);
if (single)
    return primitive;
if (!wp::intersect_sphere_aabb(center, radius_sq, ((const wp::vec3*)item_lowers)[primitive],
                               ((const wp::vec3*)item_uppers)[primitive]))
    return -1;
return primitive;
"""


@wp.func_native(_BVH_BALL_PRIMITIVE)
def bvh_ball_primitive(
    primitives: wp.uint64,
    item_lowers: wp.uint64,
    item_uppers: wp.uint64,
    slot: wp.int32,
    single: wp.bool,
    center: wp.vec3,
    radius_sq: wp.float32,
) -> wp.int32: ...


# ``nearest_offset_within``'s node stack, Warp's ``BVH_QUERY_STACK_SIZE``: a pop pushes at most
# two hits, so the stack never holds more than the tree's depth plus one. In Warp's block-shared
# layout instead (``__shared__``, a lane's entries strided by the block), the walk ran 1.00-1.05x.
BallWalkStack = wp.types.vector(length=32, dtype=wp.int32)

# The least squared distance ``nearest_offset_within`` shrinks its ball to: the smallest normal
# ``float32``, below which the ``float32`` bound on the distance loses its relative precision.
SHRINK_MIN_SQ = wp.float32(1.1754943508222875e-38)


@wp.func
def nearest_offset_within(
    mesh_id: wp.uint64, p: wp.vec3d, radius: wp.float64, best: wp.vec3d
) -> wp.vec3d:
    # The shortest of ``best`` and ``p``'s exact ``float64`` offsets to every face within
    # ``radius`` of it: the closest point's offset once some point of the mesh is known within
    # ``radius``. Every face that near meets the ball of that radius about ``p``, grown by a
    # relative ``1e-6`` to cover its own rounding to ``float32``; a tie keeps the earlier offset.
    # The ball's walk over the mesh's tree, not a box's: the same faces nearest (2026-11-10).
    # Against the box seeded by the last face: ``icp(method="pyvista")`` 0.89-0.92x on the
    # spheres, 0.75-0.85x on bunny, 0.50-0.52x on dragon. Keeping that face seed with the ball (a
    # face table and one more face evaluation, a ball never looser) bought 1.02x on dragon and
    # lost 1.01-1.04x on the small meshes, so ``registration`` seeds with the last point.
    #
    # The walk is ``wp.bvh_query_sphere``'s, in its order (right subtree first), shortened twice
    # (2026-11-13). A popped node tests both children with their two loads issued together, so a
    # child that misses costs no step of the chain, where Warp pops it and loads it first. And the
    # ball shrinks to each nearer offset found (``float32``, its margin covering the ``float64``
    # one's), so it prunes what cannot replace the best. Neither skips a face as near as the best
    # so far, and the order is unchanged, so the offset is Warp's walk's bit for bit. The loop
    # leaves its traversal with one candidate a lane, as Warp's iterator does, so a warp's lanes
    # evaluate their ``float64`` faces together: evaluated inside the traversal step instead, the
    # walk took 1.6-2.1x the one it replaced. CUDA new/old, ``icp(method="pyvista")``: spheres
    # 0.89-0.94x, bunny 0.88-0.92x, dragon 0.69x, happy_buddha 0.67x; CPU 0.8-0.93x.
    # ``signed_distance_level_set``'s ``float64`` band 0.91x on bunny, 0.87x on dragon.
    # Declined: the nearer child first (ICP 1.01-1.03x but ``sphere_med`` 0.98x: its balls are
    # already tight), and carrying the next child in registers rather than through the stack (the
    # walk 1.03-1.04x).
    best_sq = wp.length_sq(best)
    extent = wp.max(wp.abs(p[0]), wp.max(wp.abs(p[1]), wp.abs(p[2])))
    margin = wp.float64(1e-6) * (radius + extent)
    margin_far = wp.float32(1.01e-6) * wp.float32(extent)
    bvh = wp.mesh_get_bvh(mesh_id)
    center = wp.vec3(p)
    r = wp.max(wp.float32(radius + margin), wp.float32(0.0))
    r_sq = r * r
    lowers = bvh_ball_array(bvh, 0)
    uppers = bvh_ball_array(bvh, 1)
    primitives = bvh_ball_array(bvh, 2)
    item_lowers = bvh_ball_array(bvh, 3)
    item_uppers = bvh_ball_array(bvh, 4)
    firsts = BallWalkStack()
    seconds = BallWalkStack()
    count = wp.int32(0)
    root = bvh_ball_child(lowers, uppers, bvh_root(bvh), center, r_sq)
    if root[1] >= 0:
        firsts[0] = root[0]
        seconds[0] = root[1]
        count = wp.int32(1)
    cursor = wp.int32(0)
    end = wp.int32(0)
    single = wp.bool(False)
    while True:
        face = wp.int32(-1)
        while face < 0 and (cursor < end or count > 0):
            if cursor < end:
                face = bvh_ball_primitive(
                    primitives, item_lowers, item_uppers, cursor, single, center, r_sq
                )
                cursor += 1
            else:
                count -= 1
                first = firsts[count]
                second = seconds[count]
                if first < 0:
                    cursor = -1 - first
                    end = second
                    single = end - cursor == wp.int32(1)
                else:
                    left = bvh_ball_child(lowers, uppers, first, center, r_sq)
                    right = bvh_ball_child(lowers, uppers, second, center, r_sq)
                    if left[1] >= 0:
                        firsts[count] = left[0]
                        seconds[count] = left[1]
                        count += 1
                    if right[1] >= 0:
                        firsts[count] = right[0]
                        seconds[count] = right[1]
                        count += 1
        if face < 0:
            break
        offset = face_offset_d(mesh_id, face, p)
        offset_sq = wp.length_sq(offset)
        if offset_sq < best_sq:
            best = offset
            best_sq = offset_sq
            if wp.float32(best_sq) >= SHRINK_MIN_SQ:
                shrunk = wp.sqrt(wp.float32(best_sq)) * wp.float32(1.000002) + margin_far
                r_sq = wp.min(r_sq, shrunk * shrunk)
    return best


@wp.func
def closest_offset_d(mesh_id: wp.uint64, face: wp.int32, p: wp.vec3d) -> wp.vec3d:
    # ``p`` minus its exact closest point on the mesh, in ``float64``, from ``face``, the face a
    # ``float32`` query of ``p`` answered (``closest_point_query``). That query is not exact: its
    # face can be one whose true distance is a few 1e-5 longer, on a needle. So the face only
    # bounds the answer, and ``nearest_offset_within`` searches the ball it bounds. Shared by
    # ``registration``'s landmark matches and ``levelset``'s ``float64`` lattice band.
    best = face_offset_d(mesh_id, face, p)
    return nearest_offset_within(mesh_id, p, wp.length(best), best)


@wp.func
def nearest_offset_listed(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3d, radius: wp.float64
) -> wp.vec3d:
    # ``nearest_offset_within`` with no offset known, over ``tree`` (``_common.point_tree``): the
    # faces that may be nearest come from one ``float32`` walk that a warp's lanes share
    # (``packed_tree_near_faces``), and only they are measured in ``float64``. A list that is full
    # or not enough leaves the ball it has to the walk above.
    q = wp.vec3(p)
    best = wp.vec3d(FLOAT64_INF_CONSTANT)
    slack = rounding_slack(q, wp.float32(radius))
    near = packed_tree_near_faces(tree, q, wp.float32(radius) + slack, wp.float32(2.0) * slack)
    if not wp.isfinite(q):
        return best
    for k in range(NEAR_FACES):
        if near[k] < 0:
            break
        offset = face_offset_d(mesh_id, near[k], p)
        if wp.length_sq(offset) < wp.length_sq(best):
            best = offset
    over = wp.float32(wp.length(best)) - wp.cast(near[NEAR_FACES + 1], wp.float32)
    if near[NEAR_FACES] >= 0 and over <= slack:
        return best
    return nearest_offset_within(mesh_id, p, radius, best)


# The point searches here take their queries in ``_common.search_order``'s Hilbert order
# (2026-11-11, CUDA dragon, uniformly scattered queries in the mesh box, new/old): at 1 M queries,
# where the order is always taken, ``signed_distance_on_mesh`` 0.62x (parity) and 0.53x (winding),
# ``normals_at_closest_faces`` 0.69x, ``closest_point_on_edges`` 0.82x; at 300 k, where the sampled
# test takes it, the signed distances 0.73-0.92x but the normals 1.05-1.12x and the edges
# 1.14-1.17x, so on CUDA those two take an order only from the always-gate
# (``_common.search_order(sampled_on_cuda=False)``); scan-ordered queries, which the test
# declines, at par.
# CPU (bunny, 300 k, the test's gate) scattered 0.75-0.84x for all four, scan order at par.
# Answers bit-identical: a query's search does not depend on which thread runs it.
SAMPLED_ORDER_ON_CUDA = False


@wp.kernel
def closest_point_on_mesh(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    seeds: wp.array[wp.int32],
    out_closest: wp.array[wp.vec3],
    out_distance: wp.array[wp.float32],
    out_face: wp.array[wp.int32],
    out_barycentric: wp.array[wp.vec3],
) -> None:
    # Thread ``t`` answers point ``order[t]`` (``_common.search_order``; point ``t`` without one),
    # within the bound of its run's seed (``closest_face_seeds``) when ``seeds`` has any.
    # ``out_barycentric`` is written only when it holds a row per point (``None`` otherwise).
    tid = walk_item(wp.int32(wp.tid()), lanes)
    p, i = query_point(points, order, tid)
    bound = wp.float32(wp.inf)
    if tid >= 0:
        bound = seed_bound(mesh_id, tree, seeds, tid // CLOSEST_FACE_SEED_STRIDE, p)
    closest, distance, face, weights = closest_point_query_within_barycentric(
        mesh_id, tree, p, bound, max_dist
    )
    if tid < 0:
        return
    out_closest[i] = closest
    out_distance[i] = distance
    out_face[i] = face
    if out_barycentric.shape[0] > 0:
        out_barycentric[i] = weights


# A tree over a mesh for a few searches, built in a tenth to a half of a ``wp.Mesh``'s time: the
# faces in Hilbert order (``face_curve_keys``) cut into runs of ``RUN_FACES``, the runs into runs of
# as many, and so on until one is left, each with its box. There is no hierarchy to build, only
# boxes to take, and a node's ``RUN_FACES`` children lie side by side, so a warp tests them all at
# once: ``closest_face_in_runs`` visits a few tens to a few hundred nodes where a thread's walk of
# the binary tree visits thousands one after the other, and the longest of those held the launch.
RUN_FACES = RUN_ITEMS

# A mesh of no more faces than this keeps its faces in index order: its runs' boxes overlap more,
# and the keys, the sort and the box they need cost more than that.
RUN_ORDER_FACES_FROM = 1 << 10


@wp.func_native("return wp::closest_point_to_triangle(a, b, c, p);")
def closest_point_weights(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3) -> wp.vec2: ...


@wp.kernel
def face_run_boxes(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    tickets: wp.array[wp.int32],
    out_lowers: wp.array[wp.vec3],
    out_uppers: wp.array[wp.vec3],
) -> None:
    # The box of each run of faces, then of every run above it: the last of a node's children to
    # draw its ticket (``tickets`` is zeroed) takes the box of them all and climbs on, as in
    # ``winding_tree_nodes``.
    k = wp.int32(wp.tid())
    n_faces = faces.shape[0] // 3
    lower = wp.vec3(FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT)
    upper = -lower
    for position in range(RUN_FACES * k, wp.min(RUN_FACES * (k + 1), n_faces)):
        a, b, c = kernel_triangles.face_vertices(vertices, faces, ordered_item(order, position))
        face_lower, face_upper = triangle_aabb(a, b, c)
        lower = wp.min(lower, face_lower)
        upper = wp.max(upper, face_upper)
    climb_run_boxes(k, n_faces, lower, upper, tickets, out_lowers, out_uppers)


@wp.func
def is_skipped_sliver(a: wp.vec3, b: wp.vec3, c: wp.vec3) -> wp.bool:
    # Whether ``wp.mesh_query_point_no_sign`` passes over triangle ``abc``: its closest point is not
    # to be trusted in ``float32``. A face of no area is one (``0 / 0`` compares false).
    edges_sq = wp.length_sq(b - a) + wp.length_sq(c - a) + wp.length_sq(c - b)
    return not wp.length(wp.cross(b - a, c - a)) / edges_sq >= wp.float32(1e-6)


@wp.func
def weighted_corner_sum(a: wp.vec3, b: wp.vec3, c: wp.vec3, w: wp.vec2) -> wp.vec3:
    # ``mesh_eval_position``'s sum.
    return w[0] * a + w[1] * b + (wp.float32(1.0) - w[0] - w[1]) * c


@wp.func
def closest_face_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    p: wp.vec3,
    max_dist: wp.float32,
) -> wp.int32:
    # The face nearest ``p`` and nearer than ``max_dist``, or -1, to every lane of a whole warp that
    # calls it for one ``p`` (CUDA only). Depth first, the nearest box of a node first: a lane
    # holds the squared gap from ``p`` to its own child of every node on the path (infinite once
    # visited), so the path is all the stack there is. Of faces at one distance the first visited
    # stands, the same one every run. Slivers are passed over as ``wp.mesh_query_point_no_sign``
    # does.
    n_faces = faces.shape[0] // 3
    firsts, counts, top = run_levels(n_faces)
    gaps = RunGaps()
    nodes = RunLevels()
    best = max_dist * max_dist
    winner = wp.int32(-1)
    level = top + 0
    node = wp.int32(0)
    gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    # A query that is not a number is near nothing; every box's gap to it would read zero.
    if lane < counts[level] and wp.isfinite(p):
        gap = run_gap_sq(lowers, uppers, firsts[level] + lane, p)
    while True:
        nearest, nearest_lane = warp_lane_of_min(gap)
        if not nearest < best:
            level += 1
            if level > top:
                break
            gap = gaps[level]
            node = nodes[level]
            continue
        if lane == nearest_lane:
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
        child = RUN_FACES * node + nearest_lane
        slot = RUN_FACES * child + lane
        if level == 0:
            distance_sq = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < n_faces:
                a, b, c = kernel_triangles.face_vertices(vertices, faces, ordered_item(order, slot))
                if not is_skipped_sliver(a, b, c):
                    w = closest_point_weights(a, b, c, p)
                    distance_sq = wp.length_sq(weighted_corner_sum(a, b, c, w) - p)
            nearest, nearest_lane = warp_lane_of_min(distance_sq)
            if nearest < best:
                best = nearest
                winner = RUN_FACES * child + nearest_lane
        else:
            gaps[level] = gap
            nodes[level] = node
            level -= 1
            node = child
            gap = FLOAT32_INF_CONSTANT + wp.float32(0.0)
            if slot < counts[level]:
                gap = run_gap_sq(lowers, uppers, firsts[level] + slot, p)
    if winner < 0:
        return winner
    return ordered_item(order, winner)


@wp.kernel
def closest_point_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    out_distance: wp.array[wp.float32],
    out_face: wp.array[wp.int32],
    out_closest: wp.array[wp.vec3],
    out_barycentric: wp.array[wp.vec3],
) -> None:
    # ``closest_point_on_mesh`` over ``face_run_boxes``' tree, a warp a point (CUDA only).
    # ``out_closest`` and ``out_barycentric`` are written only when they hold a row per point.
    tid = wp.int32(wp.tid())
    lane = tid % RUN_FACES
    i = tid // RUN_FACES
    p = points[i]
    face = closest_face_in_runs(vertices, faces, order, lowers, uppers, lane, p, max_dist)
    if lane != 0:
        return
    closest = p
    distance = max_dist
    weights = wp.vec3(0.0, 0.0, 0.0)
    if face >= 0:
        a, b, c = kernel_triangles.face_vertices(vertices, faces, face)
        w = closest_point_weights(a, b, c, p)
        closest = weighted_corner_sum(a, b, c, w)
        distance = wp.length(p - closest)
        weights = wp.vec3(w[0], w[1], wp.float32(1.0) - w[0] - w[1])
    out_distance[i] = distance
    out_face[i] = face
    if out_closest.shape[0] > 0:
        out_closest[i] = closest
    if out_barycentric.shape[0] > 0:
        out_barycentric[i] = weights


@wp.func
def pair_query(
    first_mesh: wp.uint64,
    first_tree: wp.array[wp.vec4],
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
    second_tree: wp.array[wp.vec4],
    second_points: wp.array[wp.vec3],
    first_order: wp.array[wp.int32],
    second_order: wp.array[wp.int32],
    item: wp.int32,
) -> tuple[wp.uint64, wp.array[wp.vec4], wp.vec3, wp.int32]:
    # Item ``item`` of a pair's concatenated queries, as ``(mesh, tree, point, row)``: an item below
    # ``first_points``' length queries ``first_mesh`` and the rest query ``second_mesh``, each side
    # in its ``_common.search_order`` (index order for ``None``) and over its ``closest_face`` tree.
    n_first = first_points.shape[0]
    if item < n_first:
        row = ordered_item(first_order, item)
        return first_mesh, first_tree, first_points[row], row
    i = ordered_item(second_order, item - n_first)
    return second_mesh, second_tree, second_points[i], n_first + i


@wp.func
def seed_slot(n_first: wp.int32, item: wp.int32) -> wp.int32:
    # The slot of ``closest_face_seeds`` seeding item ``item`` of ``pair_query``: the second side's
    # runs start at its own first item, after the first side's.
    if item < n_first:
        return item // CLOSEST_FACE_SEED_STRIDE
    first_seeds = (n_first + CLOSEST_FACE_SEED_STRIDE - 1) // CLOSEST_FACE_SEED_STRIDE
    return first_seeds + (item - n_first) // CLOSEST_FACE_SEED_STRIDE


@wp.kernel
def closest_face_seeds(
    first_mesh: wp.uint64,
    first_tree: wp.array[wp.vec4],
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
    second_tree: wp.array[wp.vec4],
    second_points: wp.array[wp.vec3],
    first_order: wp.array[wp.int32],
    second_order: wp.array[wp.int32],
    max_dist: wp.float32,
    out_face: wp.array[wp.int32],
) -> None:
    # The closest face of each ``CLOSEST_FACE_SEED_STRIDE``-th query of each side of ``pair_query``,
    # the first side's seeds before the second's: what ``seed_bound`` bounds the other queries of
    # the run by. A launch over the first side's seeds alone never reads the second.
    tid = wp.int32(wp.tid())
    n_first = first_points.shape[0]
    first_seeds = seed_slot(n_first, n_first)
    item = tid * CLOSEST_FACE_SEED_STRIDE
    if tid >= first_seeds:
        item = n_first + (tid - first_seeds) * CLOSEST_FACE_SEED_STRIDE
    mesh_id, tree, p, _row = pair_query(
        first_mesh, first_tree, first_points, second_mesh, second_tree, second_points, first_order,
        second_order, item,
    )  # fmt: skip
    face, _u, _v = closest_face(mesh_id, tree, p, max_dist)
    out_face[tid] = face


@wp.kernel
def closest_faces_both_ways(
    first_mesh: wp.uint64,
    first_tree: wp.array[wp.vec4],
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
    second_tree: wp.array[wp.vec4],
    second_points: wp.array[wp.vec3],
    first_order: wp.array[wp.int32],
    second_order: wp.array[wp.int32],
    seeds: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
    out_face: wp.array[wp.int32],
) -> None:
    # Two unbounded ``closest_point_on_mesh`` queries in one launch, for a pair of meshes measured
    # against each other (``metrics``' mesh-to-mesh distances): thread ``t`` answers item ``t`` of
    # ``pair_query``, writing one concatenated row of distances and closest faces. The closest
    # point itself is not stored; the values are ``closest_point_on_mesh``'s, bounded by a seed
    # (``closest_face_seeds``) as there when ``seeds`` has any.
    #
    # Declined (2026-11-09, CUDA, the benchmark pair of a mesh and its copy 5 % of the diagonal
    # off, build plus query against the default LBVH at its default leaf): leaf size 1, 0.90-0.93x
    # to bunny but 1.17x on dragon (leaf 2 1.04x, leaf 8 1.06x there); the ``sah`` and ``median``
    # builders query 0.84-0.87x on dragon but build 400x slower, cuBQL 0.79-0.93x for a build
    # 23-115x; queries in Hilbert order 1.06-1.31x on bunny and dragon (0.74x on lucy only, before
    # paying for the order); 32- or 64-lane blocks for the few thousand queries of a small pair,
    # 0.85-0.88x on sphere_small but 0.99-1.18x from bunny_decimated up, a size gate and a second
    # module build for the smallest meshes alone.
    # An idle lane takes the side of its group's query, whose walk it may help with.
    thread = wp.int32(wp.tid())
    idle = walk_item(thread, lanes) < 0
    tid = thread // lanes
    mesh_id, tree, p, row = pair_query(
        first_mesh, first_tree, first_points, second_mesh, second_tree, second_points, first_order,
        second_order, tid,
    )  # fmt: skip
    bound = wp.float32(wp.inf)
    if idle:
        p = no_point()
    else:
        bound = seed_bound(mesh_id, tree, seeds, seed_slot(first_points.shape[0], tid), p)
    _closest, distance, face = closest_point_query_within(
        mesh_id, tree, p, bound, wp.float32(wp.inf)
    )
    if idle:
        return
    out_distance[row] = distance
    out_face[row] = face


@wp.kernel
def closest_faces_and_nearest_points(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    points_tree: wp.uint64,
    vertices: wp.array[wp.vec3],
    points_order: wp.array[wp.int32],
    vertices_order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
    out_index: wp.array[wp.int32],
) -> None:
    # A cloud and a mesh measured against each other in one launch (``metrics``' symmetric
    # point-to-mesh distances): thread ``t`` below ``points``' length runs
    # ``closest_faces_both_ways``' query of ``mesh_id`` (built over ``vertices``) and writes the
    # closest face, the rest run ``neighbors.nearest_points_both_ways``' descent of
    # ``points_tree`` (built over ``points``) for a vertex and write the nearest point. The two
    # searches are those kernels' own; this one differs only in pairing one of each. Each side's
    # rows are taken in its ``_common.search_order`` (index order for ``None``).
    thread = wp.int32(wp.tid())
    idle = walk_item(thread, lanes) < 0
    tid = thread // lanes
    n_points = points.shape[0]
    if idle and tid >= n_points:
        return
    index = wp.int32(-1)
    distance = wp.float32(0.0)
    row = wp.int32(0)
    if tid < n_points:
        p, row = query_point(points, points_order, wp.where(idle, -1, tid))
        _closest, distance, index = closest_point_query(mesh_id, tree, p, wp.float32(wp.inf))
        if idle:
            return
    else:
        i = ordered_item(vertices_order, tid - n_points)
        index, distance = bvh_nearest_point(points_tree, points, vertices[i], wp.float32(wp.inf))
        row = n_points + i
    out_distance[row] = distance
    out_index[row] = index


@wp.kernel
def edge_bounds_and_scene_box(
    vertices: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    queries: wp.array[wp.vec3],
    n_query_chunks: wp.int32,
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
    out_corners: wp.array[wp.float32],
) -> None:
    # ``closest_point_on_edges``' two inputs in one launch: ``edges.edge_aabb_bounds`` from the
    # leading ``len(out_lower)`` threads (no thread when the caller holds the BVH and passes
    # length-zero bounds), then ``reduce.minmax_vec3_pair_chunked``'s two boxes, ``vertices`` into
    # box 0 and the first ``n_query_chunks`` chunks of ``queries`` into box 1, of the twelve
    # ``out_corners`` slots seeded ``inf``.
    t = wp.int32(wp.tid())
    n_edges = out_lower.shape[0]
    vertex_chunks = (vertices.shape[0] + TILE_1D - 1) // TILE_1D
    if t < n_edges:
        lower, upper = segment_aabb(vertices[edges[t, 0]], vertices[edges[t, 1]])
        out_lower[t] = lower
        out_upper[t] = upper
    elif t < n_edges + vertex_chunks:
        minmax_vec3_chunk(vertices, t - n_edges, out_corners, wp.int32(0))
    elif t < n_edges + vertex_chunks + n_query_chunks:
        minmax_vec3_chunk(queries, t - n_edges - vertex_chunks, out_corners, wp.int32(1))


# Leaf size of the BVH ``proximity.closest_point_on_edges`` builds over its edges' boxes, per
# device. Against the ``bvh_from_bounds`` default of 4, call time, CUDA leaf 8: 0.87-0.96x from
# 41 k edges up (scrambled dragon 0.87-0.90x), 1.01-1.04x at 7.7 k, so CUDA takes it from
# ``EDGE_BVH_WIDE_LEAF_MIN_EDGES``; leaf 16 0.83-0.88x on dragon but 1.04x at 7.7 k. CPU leaf 16:
# 0.82-0.87x at every size (leaf 8 0.92-0.98x).
EDGE_BVH_LEAF_SIZE_CUDA = 8
EDGE_BVH_LEAF_SIZE_CPU = 16
EDGE_BVH_WIDE_LEAF_MIN_EDGES = 1 << 15


# The distance from ``q`` to the nearest edge of the edge-box tree ``bvh_id`` within ``max_dist``
# (``max_dist`` itself when none is nearer): ``neighbors.bvh_nearest_index``'s descent, nearer
# child first and a subtree pruned once its box is no nearer than the best so far, with the point
# test replaced by a clamped projection onto each edge. Native, so its rounding may differ from
# ``closest_point_on_segment``'s by a few ulps: ``closest_point_on_edges`` reads it only as the
# seed of its deepening loop, padded (``edge_seed_radius``), never as the answer. The stack is
# Warp's ``BVH_QUERY_STACK_SIZE``, as in ``bvh_nearest_index``: no Warp builder
# puts an internal node below depth 31.
_BVH_NEAREST_EDGE_DISTANCE = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
int stack[BVH_QUERY_STACK_SIZE];
stack[0] = *bvh.root;
int count = 1;
float best_sq = max_dist * max_dist;
while (count) {
    const int node = stack[--count];
    const wp::BVHPackedNodeHalf lower = wp::bvh_load_node(bvh.node_lowers, node);
    const wp::BVHPackedNodeHalf upper = wp::bvh_load_node(bvh.node_uppers, node);
    if (wp::distance_to_aabb_sq(q, wp::vec3(lower.x, lower.y, lower.z),
                                wp::vec3(upper.x, upper.y, upper.z)) >= best_sq)
        continue;
    const int left = lower.i;
    const int right = upper.i;
    if (lower.b) {
        for (int slot = left; slot < right; slot++) {
            const int item = wp::bvh_load_int(bvh.primitive_indices, slot);
            const wp::vec3 a = wp::index(vertices, wp::index(edges, item, 0));
            const wp::vec3 b = wp::index(vertices, wp::index(edges, item, 1));
            const wp::vec3 ab = b - a;
            const float length_sq = wp::max(wp::dot(ab, ab), 1.0e-30f);
            const float t = wp::clamp(wp::dot(q - a, ab) / length_sq, 0.0f, 1.0f);
            const float d = wp::length_sq(q - (a + ab * t));
            if (d < best_sq)
                best_sq = d;
        }
    } else {
        const wp::BVHPackedNodeHalf left_lower = wp::bvh_load_node(bvh.node_lowers, left);
        const wp::BVHPackedNodeHalf left_upper = wp::bvh_load_node(bvh.node_uppers, left);
        const wp::BVHPackedNodeHalf right_lower = wp::bvh_load_node(bvh.node_lowers, right);
        const wp::BVHPackedNodeHalf right_upper = wp::bvh_load_node(bvh.node_uppers, right);
        const float left_sq = wp::distance_to_aabb_sq(
            q, wp::vec3(left_lower.x, left_lower.y, left_lower.z),
            wp::vec3(left_upper.x, left_upper.y, left_upper.z));
        const float right_sq = wp::distance_to_aabb_sq(
            q, wp::vec3(right_lower.x, right_lower.y, right_lower.z),
            wp::vec3(right_upper.x, right_upper.y, right_upper.z));
        const bool left_nearer = left_sq < right_sq;
        const float far_sq = left_nearer ? right_sq : left_sq;
        const float near_sq = left_nearer ? left_sq : right_sq;
        if (far_sq < best_sq)
            stack[count++] = left_nearer ? right : left;
        if (near_sq < best_sq)
            stack[count++] = left_nearer ? left : right;
    }
}
return wp::sqrt(best_sq);
"""


@wp.func_native(_BVH_NEAREST_EDGE_DISTANCE)
def bvh_nearest_edge_distance(
    bvh_id: wp.uint64,
    vertices: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    q: wp.vec3,
    max_dist: wp.float32,
) -> wp.float32: ...


@wp.func
def edge_seed_radius(
    bvh_id: wp.uint64,
    vertices: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    q: wp.vec3,
    max_bound: wp.vec3,
    min_bound: wp.vec3,
    max_dist: wp.float32,
    fallback: wp.float32,
) -> wp.float32:
    # ``closest_point_on_edges``' first radius: the descent's nearest-edge distance, grown by a
    # relative margin and one at the coordinates' scale, so the edge it found -- whose closest point
    # the loop's own ``closest_point_on_segment`` rounds a few ulps elsewhere -- lies inside the
    # first ball and that scan certifies. ``fallback`` (the caller's old seed) when the bound is
    # not a number.
    bound = bvh_nearest_edge_distance(bvh_id, vertices, edges, q, max_dist)
    if not (bound >= wp.float32(0.0)):
        return fallback
    scale = wp.max(wp.max(wp.max(wp.abs(q)), wp.max(wp.abs(max_bound))), wp.max(wp.abs(min_bound)))
    return bound + wp.float32(1.0e-5) * (bound + scale)


@wp.kernel
def closest_point_on_edges(
    vertices: wp.array[wp.vec3],
    edges: wp.array2d[wp.int32],
    queries: wp.array[wp.vec3],
    bvh_id: wp.uint64,
    corners: wp.array[wp.float32],
    derive_limit: wp.int32,
    caller_max_dist: wp.float32,
    caller_initial_radius: wp.float32,
    initial_radius_scale: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_closest: wp.array[wp.vec3],
    out_distance: wp.array[wp.float32],
    out_edge: wp.array[wp.int32],
) -> None:
    # The wireframe counterpart of ``closest_point_on_mesh``, and the reason it is a hand-written
    # traversal rather than a ``wp.mesh_query_point_no_sign`` over degenerate triangles: that query
    # **rejects** a zero-area triangle outright, on both devices, so that shortcut answers nothing
    # at all rather than answering approximately.
    #
    # 1.17's ``wp.mesh_query_sphere`` *does* handle them -- it falls back to a closest-point-on-
    # longest-edge test. It is still not the shortcut, for two reasons: it answers "which faces meet
    # this ball", not "which point is nearest", so the deepening loop and the
    # ``closest_point_on_segment`` narrow phase below both stay; and reaching it would mean carrying
    # a ``wp.Mesh`` of degenerate triangles in place of the ``wp.Bvh`` over edge bounds, which is
    # the same broad phase through a heavier object. What 1.17 did buy this kernel is the sphere
    # query on the BVH it already has, below.
    #
    # Iterative deepening, sharing ``search_radius_bounds`` / ``attempt_radius`` /
    # ``next_search_radius`` with the k-NN kernels next door: a scan of the **ball** of radius
    # ``r`` about ``q`` enumerates every edge whose *closest point* is within ``r`` -- that point is
    # then inside the ball, so the edge's AABB contains it and therefore overlaps the ball -- which
    # is what makes ``best <= r`` a proof
    # of exactness rather than a heuristic. The enumeration was the bounding cube until Warp 1.17
    # supplied ``wp.bvh_query_sphere``; the proof above is the same either way, and the ball is 6/pi
    # ~ 1.91x less volume to walk. The cube was re-timed after Warp 1.18 slowed the sphere walk: it
    # wins only at the largest meshes (1.04-1.09x at ``happy_buddha`` / ``lucy``), ties at
    # ``dragon`` and loses 0.76x at ``bunny_decimated``, too small and too mixed for a size gate.
    # Unlike the point BVH next door this still needs its narrow phase,
    # because an edge's bounds are not degenerate -- a sphere may overlap the AABB of an edge whose
    # closest point lies outside it.
    #
    # ``corners`` is ``minmax_vec3_pair_chunked``'s two-box buffer (box 0 the vertices, box 1 the
    # queries, upper corners negated), read here rather than on the host so the call needs no
    # readback. The vertex box bounds the complete search radius. ``derive_limit`` means the caller
    # gave no limit: it is then the diagonal of the union of both boxes, which no query's nearest
    # edge exceeds, so it only seeds the first radius (``initial_radius_scale`` of it); otherwise
    # the caller's limit and seed are used as given.
    # Thread ``t`` answers query ``order[t]`` (``_common.search_order``).
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    tid = ordered_item(order, item)
    q = queries[tid]

    min_bound = wp.vec3(corners[0], corners[1], corners[2])
    max_bound = wp.vec3(-corners[3], -corners[4], -corners[5])
    max_dist = caller_max_dist
    initial_radius = caller_initial_radius
    if derive_limit != 0:
        union_lower = wp.min(min_bound, wp.vec3(corners[6], corners[7], corners[8]))
        union_upper = wp.max(max_bound, wp.vec3(-corners[9], -corners[10], -corners[11]))
        max_dist = wp.length(union_upper - union_lower)
        initial_radius = initial_radius_scale * max_dist
    # The first radius is the nearest edge's distance from a pruned descent of the same tree
    # (``edge_seed_radius``), so the first scan usually certifies; the deepening below stays the
    # proof and the answer.
    initial_radius = edge_seed_radius(
        bvh_id, vertices, edges, q, max_bound, min_bound, max_dist, initial_radius
    )
    r_hard, r = search_radius_bounds(q, min_bound, max_bound, max_dist, initial_radius)
    best_distance = FLOAT32_INF_CONSTANT
    best_edge = wp.int32(-1)
    best_point = q
    for attempt in range(MAX_SEARCH_ATTEMPTS):
        r = attempt_radius(attempt, r, r_hard)
        query = wp.bvh_query_sphere(bvh_id, q, r)
        edge_index = wp.int32(0)
        while wp.bvh_query_next(query, edge_index):
            candidate = closest_point_on_segment(
                vertices[edges[edge_index, 0]], vertices[edges[edge_index, 1]], q
            )
            d = wp.length(candidate - q)
            # Acceptance is ``d <= max_dist``; ``r`` bounds only the enumeration.
            if d < best_distance and d <= max_dist:
                best_distance = d
                best_edge = edge_index
                best_point = candidate
        r = next_search_radius(best_distance, r, r_hard)
        if r < 0.0:
            break  # certified exact, or the scan was already complete

    if best_edge < 0:
        # Miss convention copied from ``closest_point_on_mesh`` above, so the two agree.
        out_closest[tid] = q
        out_distance[tid] = max_dist
        out_edge[tid] = wp.int32(-1)
    else:
        out_closest[tid] = best_point
        out_distance[tid] = best_distance
        out_edge[tid] = best_edge


# Relative slack on the seeded ``max_dist`` of the sampled closest-point queries below. The seed is
# a corner-to-corner distance, so the sample point it was measured from has its own closest point
# *within* it -- but at the boundary, and ``mesh_query_point_no_sign`` reports distances a few
# times 1e-5 off an exact oracle. The slack keeps that point a hit.
_SEED_RELAX = wp.float32(1.0 + 1e-4)

# Slices the target sample is split into by ``sampled_corner_gap_sq``'s second grid dimension.
SEED_SLICES = 32


@wp.func
def sampled_corner(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], stride: wp.int32, k: wp.int32
) -> wp.vec3:
    # The ``k``-th point of a strided face sample: the first corner of face ``k * stride``. A face
    # corner rather than a vertex, because a vertex no face references is not a point of the
    # surface, and the upper bound these points feed has to be a distance between surfaces.
    return vertices[faces[3 * k * stride]]


@wp.kernel
def sampled_corner_gap_sq(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    query_stride: wp.int32,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_stride: wp.int32,
    n_target_samples: wp.int32,
    out_bounds: wp.array[wp.float32],
) -> None:
    # Brute force over two small corner samples: the smallest squared distance between a sample
    # point of the query surface and one of the target surface, into ``out_bounds[SEED_SQ_SLOT]``.
    # Both are surface points, so it is an upper bound on the surfaces' distance -- a loose one,
    # but it is only the ``max_dist`` that lets ``sampled_corner_distance_min`` stop a far query
    # early instead of walking the BVH.
    #
    # ``dim=(slices, query samples)``: the query sample is the lane index, so every lane of a warp
    # reads the same target sample at each step and the load broadcasts; the slices split the
    # target samples so the launch is not a thousand threads each walking a thousand points. The
    # minimum is order-free, so the result does not depend on the split.
    s, i = wp.tid()
    p = sampled_corner(query_vertices, query_faces, query_stride, i)
    best = FLOAT32_INF_CONSTANT
    for j in range(s, n_target_samples, SEED_SLICES):
        q = sampled_corner(target_vertices, target_faces, target_stride, j)
        best = wp.min(best, wp.length_sq(p - q))
    atomic_min_unless_below(out_bounds, SEED_SQ_SLOT, best)


@wp.kernel
def sampled_corner_distance_min(
    target_mesh: wp.uint64,
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    query_stride: wp.int32,
    out_bounds: wp.array[wp.float32],
) -> None:
    # The smallest distance from a sample point of the query surface to the target, published as the
    # limit the pair walk starts from (``publish_best_sq``) with no host round trip. ``max_dist`` is
    # ``sampled_corner_gap_sq``'s seed, so a point farther than it is a miss that stops near the top
    # of the BVH; the seed's own query point is a sample here too, and the first thread publishes
    # the seed, a distance between two surface points like the rest.
    #
    # The query names a face and the distance to it is formed again in ``float64``: the query's own
    # is a few 1e-5 off, and a limit below the answer prunes the pair that achieves it.
    k = wp.int32(wp.tid())
    seed_sq = out_bounds[SEED_SQ_SLOT]
    if k == 0:
        publish_best_sq(out_bounds, seed_sq)
    p = sampled_corner(query_vertices, query_faces, query_stride, k)
    query = wp.mesh_query_point_no_sign(target_mesh, p, wp.sqrt(seed_sq) * _SEED_RELAX)
    if query.result:
        offset = face_offset_d(target_mesh, query.face, wp.vec3d(p))
        publish_best_sq(out_bounds, wp.float32(wp.length_sq(offset)))


# The squared gap between the box ``[lower, upper]`` and node ``node``'s, a lower bound on the
# distance between anything the two hold: zero where they overlap.
_BVH_GAP = """
const wp::BVHPackedNodeHalf lo = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)lowers, node);
const wp::BVHPackedNodeHalf hi = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)uppers, node);
const float x = wp::max(wp::max(lo.x - upper[0], lower[0] - hi.x), 0.f);
const float y = wp::max(wp::max(lo.y - upper[1], lower[1] - hi.y), 0.f);
const float z = wp::max(wp::max(lo.z - upper[2], lower[2] - hi.z), 0.f);
"""


@wp.func_native(_BVH_GAP + "return x * x + y * y + z * z;")
def bvh_node_gap_sq(
    lowers: wp.uint64, uppers: wp.uint64, node: wp.int32, lower: wp.vec3, upper: wp.vec3
) -> wp.float32: ...


# ``bvh_ball_child`` with that gap in place of the ball: the node's two indices, encoded as there,
# or a negative second entry where the gap is ``limit_sq`` or more.
@wp.func_native(
    _BVH_GAP
    + """
if (x * x + y * y + z * z >= limit_sq)
    return wp::vec2i(0, -1);
if (lo.b)
    return wp::vec2i(-1 - (int)lo.i, (int)hi.i);
return wp::vec2i((int)lo.i, (int)hi.i);
"""
)
def bvh_gap_child(
    lowers: wp.uint64,
    uppers: wp.uint64,
    node: wp.int32,
    lower: wp.vec3,
    upper: wp.vec3,
    limit_sq: wp.float32,
) -> wp.vec2i: ...


# The primitive at ``slot`` of a leaf, or -1 where its own box is ``limit_sq`` or more away.
@wp.func_native("""
const int primitive = wp::bvh_load_int((const int*)primitives, slot);
const wp::vec3 lo = ((const wp::vec3*)item_lowers)[primitive];
const wp::vec3 hi = ((const wp::vec3*)item_uppers)[primitive];
const float x = wp::max(wp::max(lo[0] - upper[0], lower[0] - hi[0]), 0.f);
const float y = wp::max(wp::max(lo[1] - upper[1], lower[1] - hi[1]), 0.f);
const float z = wp::max(wp::max(lo[2] - upper[2], lower[2] - hi[2]), 0.f);
return x * x + y * y + z * z >= limit_sq ? -1 : primitive;
""")
def bvh_gap_primitive(
    primitives: wp.uint64,
    item_lowers: wp.uint64,
    item_uppers: wp.uint64,
    slot: wp.int32,
    lower: wp.vec3,
    upper: wp.vec3,
    limit_sq: wp.float32,
) -> wp.int32: ...


@wp.kernel
def nearest_face_pairs(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_mesh: wp.uint64,
    lanes: wp.int32,
    bounds: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
) -> None:
    # The target face nearest each query face and their exact squared distance, where that beats
    # every distance known so far; ``inf`` and -1 for a face pruned whole, as all but a few are. The
    # smallest entry is the meshes' distance.
    #
    # One walk of the target's tree a face, near child first, that leaves a subtree once the gap
    # between its box and the face's reaches the limit: the smaller of this face's best and the
    # least distance any thread has published (``shared_limit``, read again at every candidate; at
    # every node it cost 1.05-1.25x). Reading a stale limit only costs work, so the answer does not
    # depend on the arrival order; the gap is a lower bound, and the published limit is loose by
    # ``_GLOBAL_BEST_RELAX`` so that faces tied for the minimum all report it. A candidate goes
    # through ``triangles_farther_than`` in ``float32`` before the ``float64`` distance.
    #
    # ``nearest_offset_within``'s loop, with a box in place of the ball and the near child on top:
    # the stack's registers keep the two from sharing it as a ``@wp.func``.
    #
    # This replaced a walk of every face whose box meets the query's grown by the limit, capped at
    # 64 candidates a thread, with a block a straggler for the rest (2026-12-28, CUDA, new/old):
    # overlapping copies 0.22-0.46x, nested ones 0.09-0.6x (``lucy`` at 1.0001 3430 -> 500 ms),
    # apart 0.2-0.95x, a large triangle against ``lucy`` 4250 -> 29 ms. Stopping the faces above
    # one that touches is 0.09-0.7x of that on overlapping copies, a warp a face 0.65-0.87x on
    # overlapping queries of 1 000-20 000 faces and 1.0-1.1x on short walks. The filter is worth
    # up to 5.7x of it on copies apart, the near child first up to 8x on few query faces, whose
    # samples bound little.
    f = walk_item(wp.int32(wp.tid()), lanes)
    if f < 0:
        return
    a0, a1, a2 = kernel_triangles.face_vertices(query_vertices, query_faces, f)
    lower, upper = triangle_aabb(a0, a1, a2)
    bvh = wp.mesh_get_bvh(target_mesh)
    lowers = bvh_ball_array(bvh, 0)
    uppers = bvh_ball_array(bvh, 1)
    primitives = bvh_ball_array(bvh, 2)
    item_lowers = bvh_ball_array(bvh, 3)
    item_uppers = bvh_ball_array(bvh, 4)
    firsts = BallWalkStack()
    seconds = BallWalkStack()
    best = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    witness = wp.int32(-1)
    limit = shared_limit(bounds, f)
    count = wp.int32(0)
    root = bvh_gap_child(lowers, uppers, bvh_root(bvh), lower, upper, limit)
    if root[1] >= 0:
        firsts[0] = root[0]
        seconds[0] = root[1]
        count = wp.int32(1)
    cursor = wp.int32(0)
    end = wp.int32(0)
    while True:
        face = wp.int32(-1)
        while face < 0 and (cursor < end or count > 0):
            if cursor < end:
                face = bvh_gap_primitive(
                    primitives, item_lowers, item_uppers, cursor, lower, upper, limit
                )
                cursor += 1
            else:
                count -= 1
                first = firsts[count]
                second = seconds[count]
                if first < 0:
                    cursor = -1 - first
                    end = second
                else:
                    nearer_first = bvh_node_gap_sq(
                        lowers, uppers, first, lower, upper
                    ) < bvh_node_gap_sq(lowers, uppers, second, lower, upper)
                    far = bvh_gap_child(
                        lowers, uppers, wp.where(nearer_first, second, first), lower, upper, limit
                    )
                    near = bvh_gap_child(
                        lowers, uppers, wp.where(nearer_first, first, second), lower, upper, limit
                    )
                    if far[1] >= 0:
                        firsts[count] = far[0]
                        seconds[count] = far[1]
                        count += 1
                    if near[1] >= 0:
                        firsts[count] = near[0]
                        seconds[count] = near[1]
                        count += 1
        if face < 0:
            break
        b0, b1, b2 = kernel_triangles.face_vertices(target_vertices, target_faces, face)
        if not triangles_farther_than(a0, a1, a2, b0, b1, b2, limit):
            distance_sq = triangle_triangle_distance_sq(a0, a1, a2, b0, b1, b2)
            if distance_sq < best:
                best = distance_sq
                witness = face
                if distance_sq == 0.0:
                    publish_crossing(bounds, f)
                else:
                    publish_best_sq(bounds, distance_sq)
        limit = wp.min(best, shared_limit(bounds, f))
    out_distance_sq[f] = best
    out_witness[f] = witness


@wp.func
def closest_face_or_first(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> wp.int32:
    # The face closest to ``p``, or face 0 on a miss -- the wrapper's documented convention, which
    # also keeps a table read in range. Shared by the two ``normals_at_closest_faces*`` kernels.
    #
    # Only the face index is wanted, so this stops at the query -- no ``mesh_eval_position`` and no
    # distance.
    face, _u, _v = closest_face(mesh_id, tree, p, max_dist)
    return wp.max(face, wp.int32(0))


@wp.kernel
def normals_at_closest_faces(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    face_normals: wp.array[wp.vec3],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_normals: wp.array[wp.vec3],
) -> None:
    # The normal of the face closest to each point, gathered from a caller's table in the same
    # thread that found the face. ``normals_at_closest_faces_computed`` is the no-table variant.
    # Thread ``t`` answers point ``order[t]`` (``_common.search_order``), as in every point query
    # here.
    item = walk_item(wp.int32(wp.tid()), lanes)
    p, i = query_point(points, order, item)
    face = closest_face_or_first(mesh_id, tree, p, max_dist)
    if i >= 0:
        out_normals[i] = face_normals[face]


@wp.func
def closest_face_normal(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    p: wp.vec3,
    max_dist: wp.float32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
) -> wp.vec3:
    # The normal of ``p``'s closest face (``closest_face_or_first``), formed from its corners by the
    # same ``face_normals_and_area`` the per-face table is built with, so the value is the table's
    # entry. Shared by ``normals_at_closest_faces_computed`` and
    # ``visibility.tangent_sphere_setup``.
    face = closest_face_or_first(mesh_id, tree, p, max_dist)
    normal, _area = kernel_triangles.face_normals_and_area(vertices, faces, face)
    return normal


@wp.kernel
def normals_at_closest_faces_computed(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_normals: wp.array[wp.vec3],
) -> None:
    # ``normals_at_closest_faces`` with the hit face's normal formed in the thread
    # (``closest_face_normal``). The two kernels differ only in where the normal comes from: a
    # whole-mesh table costs a launch and two face-sized buffers the queries read a few entries of.
    item = walk_item(wp.int32(wp.tid()), lanes)
    p, i = query_point(points, order, item)
    normal = closest_face_normal(mesh_id, tree, p, max_dist, vertices, faces)
    if i >= 0:
        out_normals[i] = normal


@wp.func
def signed_distance_to(p: wp.vec3, closest: wp.vec3, sign: wp.float32) -> wp.float32:
    # The tail every signed-distance kernel shares once it has the closest point: within the merge
    # tolerance of the surface the distance stays positive (the sign is not meaningful there), and
    # everywhere else it takes ``sign``. A miss is the caller's, which reports its cutoff.
    dist = wp.length(p - closest)
    if dist <= TOLERANCE_MERGE_CONSTANT:
        return dist
    return sign * dist


# Warp's ``mesh_query_inside_parity`` (the vote ``mesh_query_point_sign_parity`` casts after its
# closest-point search), returning as soon as the majority is decided. Its directions are the same
# expression over the same ``rand_init(42)`` stream, so every ray it casts is Warp's; the rays it
# skips could not change the vote. Native because the three ``randf`` draws of a direction are one
# C++ expression, whose argument order a Python spelling would not reproduce.
_PARITY_DIRECTION = """
    do {
        dir = wp::vec3(1.f, 1.f, 1.f)
            + wp::vec3(
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale),
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale),
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale)
              );
    } while (wp::length_sq(dir) < 1e-8f);
"""
_INSIDE_PARITY_VOTE = """
uint32_t rand_state = wp::rand_init(42);
int vote = 0;
for (int i = 0; i < n_sample; ++i) {
    wp::vec3 dir;
DIRECTION
    if (count(dir) % 2)
        vote++;
    if (vote * 2 >= n_sample)
        return true;
    if ((vote + n_sample - 1 - i) * 2 < n_sample)
        return false;
}
return vote * 2 >= n_sample;
""".replace("DIRECTION", _PARITY_DIRECTION)


@wp.func_native(
    """
const auto count = [&](const wp::vec3& direction) {
    return wp::mesh_query_ray_count_intersections(mesh_id, point, direction);
};
"""
    + _INSIDE_PARITY_VOTE
)
def inside_parity_vote_by_mesh(
    mesh_id: wp.uint64, point: wp.vec3, n_sample: wp.int32, perturbation_scale: wp.float32
) -> wp.bool: ...


@wp.func_native(
    """
const auto count = [&](const wp::vec3& direction) {
const wp::vec3& origin = point;
const float max_t = FLT_MAX;
"""
    + RAY_CROSSINGS
    + "};\n"
    + _INSIDE_PARITY_VOTE
)
def inside_parity_vote_by_tree(
    tree: wp.array[wp.vec4], point: wp.vec3, n_sample: wp.int32, perturbation_scale: wp.float32
) -> wp.bool: ...


@wp.func
def inside_parity_vote(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    point: wp.vec3,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
) -> wp.bool:
    # Over ``tree`` as ``closest_face`` searches it, or Warp's own for ``None``: one vote.
    #
    # 2026-12-28, RTX 5090, the vote alone, by the tree / by Warp's, 500 to 1 M points in the box or
    # a hundredth of the extent off the surface, ``sphere_small`` to ``lucy``: 0.41-0.76x, no vote
    # differing. The boxes are ``closest_face``'s, not widened as a ray's are elsewhere: no
    # component of a vote's direction is zero.
    if tree:
        return inside_parity_vote_by_tree(tree, point, n_sample, perturbation_scale)
    return inside_parity_vote_by_mesh(mesh_id, point, n_sample, perturbation_scale)


# The direction of that vote's ray ``sample``.
@wp.func_native(f"""
uint32_t rand_state = wp::rand_init(42);
wp::vec3 dir;
for (int i = 0; i <= sample; ++i) {{
{_PARITY_DIRECTION}
}}
return dir;
""")
def parity_direction(sample: wp.int32, perturbation_scale: wp.float32) -> wp.vec3: ...


# Whether the ray from ``p`` along ``dir`` crosses triangle ``abc``, as
# ``wp.mesh_query_ray_count_intersections`` counts it.
@wp.func_native("""
float t, u, v, sign;
wp::vec3* const normal = nullptr;
return wp::intersect_ray_tri_woop(p, direction, a, b, c, t, u, v, sign, normal) && t >= 0.f;
""")
def ray_crosses_triangle(
    p: wp.vec3, direction: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3
) -> wp.bool: ...


# Whether it meets a box, as that count tests a node.
@wp.func_native("""
float t;
const wp::vec3 rcp_dir(1.f / direction[0], 1.f / direction[1], 1.f / direction[2]);
return wp::intersect_ray_aabb_robust(p, direction, rcp_dir, lower, upper, t);
""")
def ray_meets_box(p: wp.vec3, direction: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> wp.bool: ...


@wp.func
def boxes_meet(a_lower: wp.vec3, a_upper: wp.vec3, lower: wp.vec3, upper: wp.vec3) -> wp.bool:
    return wp.min(a_upper - lower) >= wp.float32(0.0) and wp.min(upper - a_lower) >= wp.float32(0.0)


@wp.func
def run_box_ballot(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    first: wp.int32,
    count: wp.int32,
    slot: wp.int32,
    meets: wp.Function,
    q0: wp.vec3,
    q1: wp.vec3,
) -> wp.int32:
    # The lanes whose box ``slot`` of a level of ``count`` is there and ``meets(q0, q1, box)``.
    hit = wp.bool(False)
    if slot < count:
        hit = meets(q0, q1, lowers[first + slot], uppers[first + slot])
    return warp_ballot(-1, wp.where(hit, 1, 0))


@wp.func
def next_run_met(
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    firsts: RunLevels,
    counts: RunLevels,
    lane: wp.int32,
    meets: wp.Function,
    q0: wp.vec3,
    q1: wp.vec3,
    top: wp.int32,
    level: wp.ref[wp.int32],
    masks: wp.ref[RunLevels],
    nodes: wp.ref[RunLevels],
) -> wp.int32:
    # The next run of faces whose box ``meets`` the query ``(q0, q1)``, to every lane of a warp
    # walking ``face_run_boxes``' tree together, or -1 past the last. The walk is depth first, a
    # node's children still to visit a bit each in ``masks``; the caller starts it at ``level``
    # ``top`` with ``masks[top]`` that level's ``run_box_ballot`` and ``nodes[top]`` 0.
    while level <= top:
        mask = masks[level]
        if mask == 0:
            level += 1
            continue
        child = RUN_FACES * nodes[level] + warp_lowest_lane(mask)
        masks[level] = mask & (mask - 1)
        if level == 0:
            return child
        level -= 1
        nodes[level] = child
        masks[level] = run_box_ballot(
            lowers, uppers, firsts[level], counts[level], RUN_FACES * child + lane, meets, q0, q1
        )
    return wp.int32(-1)


@wp.func
def inside_parity_vote_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    p: wp.vec3,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
) -> wp.bool:
    # ``inside_parity_vote`` over ``face_run_boxes``' tree, to every lane of a warp casting each ray
    # together: the same rays, tests and early end, so the same vote.
    n_faces = faces.shape[0] // 3
    firsts, counts, top = run_levels(n_faces)
    vote = wp.int32(0)
    for sample in range(n_sample):
        direction = parity_direction(sample, perturbation_scale)
        masks = RunLevels()
        nodes = RunLevels()
        level = top + 0
        masks[level] = run_box_ballot(
            lowers, uppers, firsts[level], counts[level], lane, ray_meets_box, p, direction
        )
        crossings = wp.int32(0)
        while True:
            run = next_run_met(
                lowers,
                uppers,
                firsts,
                counts,
                lane,
                ray_meets_box,
                p,
                direction,
                top,
                level,
                masks,
                nodes,
            )
            if run < 0:
                break
            slot = RUN_FACES * run + lane
            crosses = wp.bool(False)
            if slot < n_faces:
                a, b, c = kernel_triangles.face_vertices(vertices, faces, ordered_item(order, slot))
                crosses = ray_crosses_triangle(p, direction, a, b, c)
            crossings += popcount32(wp.uint32(warp_ballot(-1, wp.where(crosses, 1, 0))))
        vote += crossings % 2
        if vote * 2 >= n_sample:
            return True
        if (vote + n_sample - 1 - sample) * 2 < n_sample:
            return False
    return vote * 2 >= n_sample


@wp.func
def signed_distance_parity(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    p: wp.vec3,
    max_dist: wp.float32,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
) -> wp.float32:
    # The ray-parity head: the shared tail over an unsigned query, then the vote where the tail
    # keeps a sign (a hit outside the merge band). Read by the point kernel and the lattice kernel,
    # which differ only in where ``p`` comes from. ``mesh_query_point_sign_parity`` searches the
    # closest face exactly as ``mesh_query_point_no_sign`` does and then votes on every hit; the
    # vote decides nothing on a miss or inside the band, and stops once its majority is decided.
    face, u, v = closest_face(mesh_id, tree, p, max_dist)
    if face < 0:
        return max_dist
    distance = signed_distance_to(p, searched_position(mesh_id, tree, face, u, v), wp.float32(1.0))
    if distance > TOLERANCE_MERGE_CONSTANT:
        if inside_parity_vote(mesh_id, tree, p, n_sample, perturbation_scale):
            return -distance
    return distance


@wp.kernel
def signed_distance_on_mesh(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    item = walk_item(wp.int32(wp.tid()), lanes)
    p, i = query_point(points, order, item)
    distance = signed_distance_parity(mesh_id, tree, p, max_dist, n_sample, perturbation_scale)
    if i >= 0:
        out_distance[i] = distance


@wp.func
def nearest_distance_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    p: wp.vec3,
    max_dist: wp.float32,
) -> tuple[wp.float32, wp.int32]:
    """``closest_face_in_runs``' distance and face; ``max_dist`` and ``-1`` where none is nearer."""
    face = closest_face_in_runs(vertices, faces, order, lowers, uppers, lane, p, max_dist)
    distance = max_dist
    if face >= 0:
        a, b, c = kernel_triangles.face_vertices(vertices, faces, face)
        distance = wp.length(p - weighted_corner_sum(a, b, c, closest_point_weights(a, b, c, p)))
    return distance, face


@wp.kernel(enable_backward=False)
def signed_distance_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
    out_distance: wp.array[wp.float32],
) -> None:
    # ``signed_distance_on_mesh`` over ``face_run_boxes``' tree, a warp a point (CUDA only).
    tid = wp.int32(wp.tid())
    lane = tid % RUN_FACES
    i = tid // RUN_FACES
    p = points[i]
    distance, face = nearest_distance_in_runs(
        vertices, faces, order, lowers, uppers, lane, p, max_dist
    )
    if face >= 0 and distance > TOLERANCE_MERGE_CONSTANT:
        if inside_parity_vote_in_runs(
            vertices, faces, order, lowers, uppers, lane, p, n_sample, perturbation_scale
        ):
            distance = -distance
    if lane == 0:
        out_distance[i] = distance


# The lattice kernels' sampling parameters, ``signed_distance_on_mesh``'s defaults, so a lattice
# field equals that function at the stored nodes.
PARITY_SAMPLES = wp.int32(5)
PARITY_PERTURBATION = wp.float32(0.1)
WINDING_ACCURACY = wp.float32(2.0)
WINDING_THRESHOLD = wp.float32(0.5)

# Nodes along each axis of the lattice cells ``closest_face_lattice_seeds`` answers one node of.
LATTICE_SEED_STRIDE = 4


@wp.kernel
def closest_face_lattice_seeds(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    lower: wp.vec3,
    step: wp.vec3,
    shape: wp.vec3i,
    lanes: wp.int32,
    out_face: wp.array3d[wp.int32],
) -> None:
    # The closest face of the middle node of each ``LATTICE_SEED_STRIDE``-cubed cell of a lattice:
    # what ``lattice_seed_bound`` bounds the cell's other nodes by.
    a, b, lane = wp.tid()
    c = walk_item(lane, lanes)
    half = LATTICE_SEED_STRIDE // 2
    p = no_point()
    if c >= 0:
        p = lattice_position(
            lower,
            step,
            wp.min(a * LATTICE_SEED_STRIDE + half, shape[0] - 1),
            wp.min(b * LATTICE_SEED_STRIDE + half, shape[1] - 1),
            wp.min(c * LATTICE_SEED_STRIDE + half, shape[2] - 1),
        )
    face, _u, _v = closest_face(mesh_id, tree, p, FLOAT32_INF_CONSTANT)
    if c >= 0:
        out_face[a, b, c] = face


@wp.func
def lattice_seed_bound(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    seeds: wp.array3d[wp.int32],
    node: wp.vec3i,
    p: wp.vec3,
) -> wp.float32:
    # ``seed_bound`` of a lattice node ``p`` by its cell's seed face; infinite without seeds.
    if seeds.shape[0] == 0:
        return FLOAT32_INF_CONSTANT
    return face_bound(
        mesh_id,
        tree,
        seeds[
            node[0] // LATTICE_SEED_STRIDE,
            node[1] // LATTICE_SEED_STRIDE,
            node[2] // LATTICE_SEED_STRIDE,
        ],
        p,
    )


@wp.func
def lattice_walk_point(
    i: wp.int32,
    j: wp.int32,
    k: wp.int32,
    slot: wp.int32,
    lower: wp.vec3,
    step: wp.vec3,
    field: wp.array3d[wp.float32],
) -> tuple[wp.vec3, wp.vec3i, wp.bool]:
    # The position of node ``slot`` of brick ``(i, j, k)``, the node, and whether ``field`` holds
    # it: ``no_point`` where it does not, and for an idle lane (a negative ``slot``).
    if slot >= 0:
        node = lattice_brick_node(i, j, k, slot)
        if lattice_holds(field, node):
            return lattice_position(lower, step, node[0], node[1], node[2]), node, True
    return no_point(), wp.vec3i(0, 0, 0), False


@wp.kernel
def signed_distance_on_lattice(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    lower: wp.vec3,
    step: wp.vec3,
    seeds: wp.array3d[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # ``signed_distance_on_mesh`` with each query point formed in the thread from its lattice node,
    # by the ``lattice_position`` that ``voxels.lattice_points`` stores, so no position buffer is
    # materialised and the value is the stored node's. The nodes come by bricks
    # (``lattice_brick_node``), each search bounded by its cell's seed where there are ``seeds``;
    # a node whose bound missed asks again without one. The vote's parameters are constants, so its
    # directions fold (as arguments they cost 1.1-1.2x).
    bi, bj, bk, lane = wp.tid()
    p, node, holds = lattice_walk_point(
        bi, bj, bk, walk_item(lane, lanes), lower, step, out_distance
    )
    bound = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    if holds:
        bound = lattice_seed_bound(mesh_id, tree, seeds, node, p)
    # The loop runs once, and a second time on a missed bound.
    distance = bound
    searching = wp.bool(True)
    while searching:
        distance = signed_distance_parity(
            mesh_id, tree, p, bound, PARITY_SAMPLES, PARITY_PERTURBATION
        )
        searching = distance == bound and bound < FLOAT32_INF_CONSTANT
        bound = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    if holds:
        out_distance[node[0], node[1], node[2]] = distance


@wp.func
def signed_distance_winding(
    mesh_id: wp.uint64,
    p: wp.vec3,
    max_dist: wp.float32,
    accuracy: wp.float32,
    winding_threshold: wp.float32,
) -> wp.float32:
    # Only the sign differs from ``signed_distance_parity``; the closest-point and tolerance-band
    # handling is the shared ``signed_distance_to``. ``mesh_id`` MUST come from a
    # ``wp.Mesh`` built with ``support_winding_number=True`` -- otherwise this builtin silently
    # falls back to ray parity (warp/native/mesh.h:1348).
    query = wp.mesh_query_point_sign_winding_number(
        mesh_id, p, max_dist, accuracy, winding_threshold
    )
    if not query.result:
        return max_dist
    closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
    return signed_distance_to(p, closest, query.sign)


@wp.kernel
def signed_distance_on_mesh_winding(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    accuracy: wp.float32,
    winding_threshold: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    i = ordered_item(order, item)
    out_distance[i] = signed_distance_winding(
        mesh_id, points[i], max_dist, accuracy, winding_threshold
    )


# A point whose exact winding number is within this of the threshold takes the sign of Warp's
# Barnes-Hut one, which can differ only there. Its error at an accuracy of 2, over 13 million points
# near and off five meshes (one a soup, 3 million of the points about the 1/2 level; 2026-12-29):
# none past 0.02, 688 past 0.01, all on ``happy_buddha``, and none of those near 1/2.
WINDING_DOUBT = 0.02


@wp.kernel
def sign_distance_by_winding(
    winding: wp.array[wp.float32],
    face: wp.array[wp.int32],
    winding_threshold: wp.float32,
    doubt: wp.float32,
    distance: wp.array[wp.float32],
    out_doubtful: wp.array[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # ``signed_distance_winding``'s sign put on closest distances (``face`` is ``-1`` where the
    # search found none) from exact winding numbers. A point whose number is within ``doubt`` of the
    # threshold is listed instead, for that function: its number is an approximation, and only there
    # can the two signs differ.
    i = wp.int32(wp.tid())
    d = distance[i]
    if face[i] < 0 or d <= TOLERANCE_MERGE_CONSTANT:
        return
    if wp.abs(winding[i] - winding_threshold) <= doubt:
        out_doubtful[append_slot(out_count, 0)] = i
    elif winding[i] > winding_threshold:
        distance[i] = -d


@wp.kernel
def signed_distance_on_lattice_winding(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    lower: wp.vec3,
    step: wp.vec3,
    seeds: wp.array3d[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # ``signed_distance_on_lattice`` with the winding head, which reads no ``tree``.
    bi, bj, bk, lane = wp.tid()
    slot = walk_item(lane, lanes)
    if slot < 0:
        return
    node = lattice_brick_node(bi, bj, bk, slot)
    if not lattice_holds(out_distance, node):
        return
    p = lattice_position(lower, step, node[0], node[1], node[2])
    bound = lattice_seed_bound(mesh_id, tree, seeds, node, p)
    # The loop runs once, and a second time on a missed bound.
    distance = bound
    searching = wp.bool(True)
    while searching:
        distance = signed_distance_winding(mesh_id, p, bound, WINDING_ACCURACY, WINDING_THRESHOLD)
        searching = distance == bound and bound < FLOAT32_INF_CONSTANT
        bound = FLOAT32_INF_CONSTANT + wp.float32(0.0)
    out_distance[node[0], node[1], node[2]] = distance


# Barycentric weight at or below which a closest point is taken to lie on the face's edge or
# corner rather than inside it. ``wp.mesh_query_point_no_sign`` reports a closest point in an
# edge or corner region with the other weights exactly zero, except that a point on the edge
# opposite corner 0 can carry an ulp of weight there (``1 - v - w`` in ``float32``); 1e-6 is well
# above that and harmless below it: a point inside a face this near an edge or corner has its
# offset along the face normal, which every pseudonormal containing that face's normal signs the
# same way unless the surface folds back on itself there.
PSEUDONORMAL_FEATURE_WEIGHT = wp.float32(1.0e-6)


@wp.func
def closest_feature(weights: wp.vec3) -> tuple[wp.int32, wp.int32]:
    # The feature of a face its closest point lies on, given that point's corner weights: the two
    # corners of an edge, one corner twice for a vertex, -1 twice for the face's inside.
    zero0 = weights[0] <= PSEUDONORMAL_FEATURE_WEIGHT
    zero1 = weights[1] <= PSEUDONORMAL_FEATURE_WEIGHT
    zero2 = weights[2] <= PSEUDONORMAL_FEATURE_WEIGHT
    n_zero = wp.where(zero0, 1, 0) + wp.where(zero1, 1, 0) + wp.where(zero2, 1, 0)
    if n_zero == 0:
        return -1, -1
    if n_zero >= 2:
        corner = wp.where(zero0, wp.where(zero1, 2, 1), 0)
        return corner, corner
    missing = wp.where(zero0, 0, wp.where(zero1, 1, 2))
    return (missing + 1) % 3, (missing + 2) % 3


@wp.func
def feature_normal_term(
    q0: wp.vec3, q1: wp.vec3, q2: wp.vec3, point_a: wp.vec3, point_b: wp.vec3, is_vertex: wp.bool
) -> wp.vec3:
    # What face ``(q0, q1, q2)`` adds to the pseudonormal of the feature from ``point_a`` to
    # ``point_b``: its unit normal, times its angle there at a vertex, or zero when its corners do
    # not include both.
    a0 = vec3_equal(q0, point_a)
    a1 = vec3_equal(q1, point_a)
    a2 = vec3_equal(q2, point_a)
    has_b = vec3_equal(q0, point_b) or vec3_equal(q1, point_b) or vec3_equal(q2, point_b)
    if not ((a0 or a1 or a2) and has_b):
        return wp.vec3(0.0, 0.0, 0.0)
    unit = wp.normalize(triangle_area_vector(q0, q1, q2))
    weight = wp.float32(1.0)
    if is_vertex:
        # The face's angle at the shared vertex, between its two edges leaving it.
        at = wp.where(a0, q0, wp.where(a1, q1, q2))
        ahead = wp.where(a0, q1, wp.where(a1, q2, q0))
        behind = wp.where(a0, q2, wp.where(a1, q0, q1))
        weight = vector_angle(ahead - at, behind - at)
    return weight * unit


@wp.func
def closest_feature_pseudonormal(mesh_id: wp.uint64, face: wp.int32, weights: wp.vec3) -> wp.vec3:
    # The angle-weighted pseudonormal (Baerentzen & Aanaes 2005) of the feature of ``face`` its
    # closest point lies on, given that point's corner weights: the face's own unit normal inside
    # it; the sum of the unit normals of every face sharing the edge on an edge; on a corner, the
    # sum over the faces sharing that vertex of each unit normal times the face's angle there.
    # These are libigl's ``signed_distance`` pseudonormals (uniform edge weights, angle vertex
    # weights) on a welded mesh. Unnormalized: only its sign against an offset is read.
    #
    # The faces sharing the feature are found by position, not by a distance tolerance: an AABB
    # query over the feature's own bounds (the vertex, or the edge's box) visits every face whose
    # bounds contain it, and a face counts when its corners include the feature's end positions
    # exactly. On a welded mesh that is libigl's index test; across an unwelded seam (two vertices
    # at one position) it still sees the whole fan, where an index test sees one side of the seam
    # and signs by half a pseudonormal. A non-manifold edge sums all its faces, a boundary edge or
    # vertex only those it has, and no precomputed adjacency is needed.
    corner = face * 3
    first, second = closest_feature(weights)
    if first < 0:
        return wp.normalize(
            triangle_area_vector(
                wp.mesh_get_point(mesh_id, corner),
                wp.mesh_get_point(mesh_id, corner + 1),
                wp.mesh_get_point(mesh_id, corner + 2),
            )
        )
    point_a = wp.mesh_get_point(mesh_id, corner + first)
    point_b = wp.mesh_get_point(mesh_id, corner + second)
    normal = wp.vec3(0.0, 0.0, 0.0)
    query = wp.mesh_query_aabb(mesh_id, wp.min(point_a, point_b), wp.max(point_a, point_b))
    other = wp.int32(0)
    while wp.mesh_query_next(query, other):
        base = other * 3
        q0 = wp.mesh_get_point(mesh_id, base)
        q1 = wp.mesh_get_point(mesh_id, base + 1)
        q2 = wp.mesh_get_point(mesh_id, base + 2)
        normal = normal + feature_normal_term(q0, q1, q2, point_a, point_b, first == second)
    return normal


@wp.kernel
def signed_distance_on_mesh_pseudonormal(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    # ``signed_distance_on_mesh`` with the pseudonormal head: the shared tail over an unsigned
    # query, then negative where the offset from the closest point runs against the closest
    # feature's pseudonormal (``closest_feature_pseudonormal``). libigl's rule: a zero dot product
    # is outside.
    item = walk_item(wp.int32(wp.tid()), lanes)
    p, i = query_point(points, order, item)
    face, u, v = closest_face(mesh_id, tree, p, max_dist)
    if i < 0:
        return
    distance = max_dist
    if face >= 0:
        closest = searched_position(mesh_id, tree, face, u, v)
        distance = signed_distance_to(p, closest, wp.float32(1.0))
        if distance > TOLERANCE_MERGE_CONSTANT:
            weights = wp.vec3(u, v, wp.float32(1.0) - u - v)
            normal = closest_feature_pseudonormal(mesh_id, face, weights)
            if wp.dot(p - closest, normal) < wp.float32(0.0):
                distance = -distance
    out_distance[i] = distance


@wp.func
def closest_feature_pseudonormal_in_runs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    lane: wp.int32,
    face: wp.int32,
    weights: wp.vec3,
) -> wp.vec3:
    # ``closest_feature_pseudonormal`` over ``face_run_boxes``' tree, to every lane of a warp.
    a, b, c = kernel_triangles.face_vertices(vertices, faces, face)
    first, second = closest_feature(weights)
    if first < 0:
        return wp.normalize(triangle_area_vector(a, b, c))
    point_a = wp.where(first == 0, a, wp.where(first == 1, b, c))
    point_b = wp.where(second == 0, a, wp.where(second == 1, b, c))
    lower = wp.min(point_a, point_b)
    upper = wp.max(point_a, point_b)
    n_faces = faces.shape[0] // 3
    firsts, counts, top = run_levels(n_faces)
    masks = RunLevels()
    nodes = RunLevels()
    level = top + 0
    masks[level] = run_box_ballot(
        lowers, uppers, firsts[level], counts[level], lane, boxes_meet, lower, upper
    )
    normal = wp.vec3(0.0, 0.0, 0.0)
    while True:
        run = next_run_met(
            lowers, uppers, firsts, counts, lane, boxes_meet, lower, upper, top, level, masks, nodes
        )
        if run < 0:
            break
        slot = RUN_FACES * run + lane
        if slot < n_faces:
            q0, q1, q2 = kernel_triangles.face_vertices(vertices, faces, ordered_item(order, slot))
            normal = normal + feature_normal_term(q0, q1, q2, point_a, point_b, first == second)
    return wp.vec3(
        warp_lanes_sum_float32(-1, normal[0]),
        warp_lanes_sum_float32(-1, normal[1]),
        warp_lanes_sum_float32(-1, normal[2]),
    )


@wp.kernel(enable_backward=False)
def signed_distance_in_runs_pseudonormal(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    lowers: wp.array[wp.vec3],
    uppers: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    out_distance: wp.array[wp.float32],
) -> None:
    # ``signed_distance_on_mesh_pseudonormal`` over ``face_run_boxes``' tree, a warp a point (CUDA
    # only).
    tid = wp.int32(wp.tid())
    lane = tid % RUN_FACES
    i = tid // RUN_FACES
    p = points[i]
    face = closest_face_in_runs(vertices, faces, order, lowers, uppers, lane, p, max_dist)
    distance = max_dist
    if face >= 0:
        a, b, c = kernel_triangles.face_vertices(vertices, faces, face)
        w = closest_point_weights(a, b, c, p)
        offset = p - weighted_corner_sum(a, b, c, w)
        distance = wp.length(offset)
        if distance > TOLERANCE_MERGE_CONSTANT:
            normal = closest_feature_pseudonormal_in_runs(
                vertices,
                faces,
                order,
                lowers,
                uppers,
                lane,
                face,
                wp.vec3(w[0], w[1], wp.float32(1.0) - w[0] - w[1]),
            )
            if wp.dot(offset, normal) < wp.float32(0.0):
                distance = -distance
    if lane == 0:
        out_distance[i] = distance


def signed_distance_lattice_kernel(sign_mode: str) -> wp.Kernel:
    """Return the lattice kernel of ``sign_mode`` (``"parity"`` or ``"winding"``)."""
    return (
        signed_distance_on_lattice_winding if sign_mode == "winding" else signed_distance_on_lattice
    )


@wp.func
def solid_angle_terms(
    v0: wp.vec3, vl0: wp.float32, b: wp.vec3, c: wp.vec3, p: wp.vec3
) -> tuple[wp.float32, wp.float32]:
    """
    ``(y, x)`` with ``atan2(y, x)`` half the solid angle of triangle ``(p + v0, b, c)`` at ``p``.

    The first corner arrives already relative to ``p``, with its length, so a fan of triangles
    sharing that corner (``winding_number_tree``'s caps) computes it once per fan.
    """
    v1 = b - p
    v2 = c - p
    vl1 = wp.length(v1)
    vl2 = wp.length(v2)
    # det([v0; v1; v2]) as the scalar triple product — cheaper than materializing the matrix.
    detf = wp.dot(v0, wp.cross(v1, v2))
    dp0 = wp.dot(v1, v2)
    dp1 = wp.dot(v2, v0)
    dp2 = wp.dot(v0, v1)
    denom = vl0 * vl1 * vl2 + dp0 * vl0 + dp1 * vl1 + dp2 * vl2
    return detf, denom


@wp.func
def solid_angle(a: wp.vec3, b: wp.vec3, c: wp.vec3, p: wp.vec3) -> wp.float32:
    """Signed solid angle subtended by triangle (a, b, c) at point p (``igl::solid_angle``)."""
    v0 = a - p
    detf, denom = solid_angle_terms(v0, wp.length(v0), b, c, p)
    return wp.atan2(detf, denom) / TWO_PI


@wp.kernel
def winding_number(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    n_faces: wp.int32,
    query_points: wp.array[wp.vec3],
    out_winding: wp.array[wp.float32],
) -> None:
    q = wp.int32(wp.tid())
    p = query_points[q]
    w = wp.float32(0.0)
    for f in range(n_faces):
        v0, v1, v2 = kernel_triangles.face_vertices(vertices, faces, f)
        w = w + solid_angle(v0, v1, v2, p)
    out_winding[q] = w


# Queries one ``winding_number_tiled`` thread may sum together; a launch takes the widest
# ``RegisterBlockedTable.launch_shape`` allows, as ``kernels/points.hull_support_extremes`` does.
WINDING_WIDTHS = (4, 2, 1)


def _winding_number_tiled_kernel(width: int) -> wp.Kernel:
    """Build ``winding_number_tiled`` over ``width`` queries per thread."""
    points_t = wp.types.matrix(shape=(width, 3), dtype=wp.float32)
    totals_t = wp.types.vector(length=width, dtype=wp.float32)

    def winding_number_tiled(
        vertices: wp.array[wp.vec3],
        faces: wp.array[wp.int32],
        n_faces: wp.int32,
        n_slices: wp.int32,
        query_points: wp.array[wp.vec3],
        out_winding: wp.array[wp.float32],
    ) -> None:
        # One thread per (query block, face slice): each walks a strided slice of the face list for
        # ``width`` queries at once and commits one atomic per query. A face's three vertices are
        # gathered once for the whole block, which is what the walk is bound by; each query keeps
        # its own running sum in the same face order, so the per-thread totals are the one-query
        # form's bit for bit.
        #
        # Lane-free because the threads partition the **outer** work -- the face list -- rather than
        # a sequence one block owns, so there is no `wp.block_dim()` to stride by; on the CPU
        # device, where `wp.launch_tiled` runs one lane per block through Warp 1.20, that lane would
        # cover `1/block_dim` of the slice. See
        # `face_to_mesh_distance_tiled` above for the other side of the rule.
        #
        # **The block-per-query rewrite was measured here and declined.** It looked like the
        # strongest candidate in the tree -- the query dimension is already the outer one and the
        # walk covers every face -- and the gain evaporates as the grid fills: a real win on a small
        # mesh with few queries, and nothing at all once the query count is large. A gain that
        # shrinks with the input is a decline, and the reason is that this
        # grid is `n_queries x n_face_slices` and already wide; see
        # `kernels/points.py::hull_support_extremes` for the same trade measured to an outright
        # loss.
        #
        # Note this is *not* why `winding_number` above exists -- that is the public `tiled=False`
        # exact-sum reference, with its own benchmark group, and no conversion here would retire it.
        b, j = wp.tid()
        n_queries = query_points.shape[0]
        q0 = b * width
        # A slot past the last query repeats it; only the commit below skips it.
        p = points_t()
        for d in range(width):
            p[d] = query_points[wp.min(q0 + d, n_queries - 1)]
        total = totals_t()
        for face_idx in range(j, n_faces, n_slices):
            v0, v1, v2 = kernel_triangles.face_vertices(vertices, faces, face_idx)
            for d in range(width):
                total[d] = total[d] + solid_angle(v0, v1, v2, p[d])
        for d in range(width):
            if q0 + d < n_queries:
                wp.atomic_add(out_winding, q0 + d, total[d])

    return wp.kernel(winding_number_tiled, name=f"winding_number_tiled_{width}")


WINDING_NUMBER_TILED = RegisterBlockedTable(
    "winding_number_tiled", _winding_number_tiled_kernel, WINDING_WIDTHS
)


# ---------------------------------------------------------------------------------------------
# Exact hierarchical winding number (``proximity.winding_number`` above the size gate)
#
# Jacobson, Kavan and Sorkine-Hornung (2013): a patch ``S`` of the mesh and a fan ``C`` closing its
# boundary (one triangle ``(apex, a, b)`` per boundary halfedge ``a -> b``) form a closed 2-chain,
# whose winding number is an integer and is 0 at any point outside a convex region holding both.
# So outside that region ``w_S(q) = sum Omega(apex, a, b) / 4 pi`` over the boundary halfedges --
# exactly, with no expansion and no accuracy parameter -- and it costs the patch's *perimeter*
# rather than its area. The chain algebra holds for any soup: a halfedge whose partner is missing,
# runs the same way, or shares a non-manifold edge simply stays on the boundary (its fan triangle
# is still exact; a cancelling pair only saves work).
#
# The patches are the nodes of an implicit complete binary tree over the faces sorted by the Morton
# code of their centroid: heap numbering (root 1, children ``2k`` and ``2k + 1``), ``n_leaves`` a
# power of two, leaf ``j`` at node ``n_leaves + j`` holding sorted faces ``[j * L, (j + 1) * L)``,
# every node a contiguous face range. A node's region is its box intersected with four diagonal
# slabs (a 14-DOP), and its apex is the mean of its face corners, which lies inside both.
# A node keeps a cap only when its perimeter is below its face count; otherwise it is summed face
# by face, which is cheaper and equally exact. Leaves never keep one.
#
# A query descends only into nodes whose region contains it, so per query the work is the caps of
# the siblings along its path plus the leaves it lands in -- about the square root of the face
# count (2.1 k solid angles per query on a 16 k-face mesh, 17.5 k on 0.87 M faces, 53 k on 28 M,
# where the direct sum pays the face count). Measured:
#
# - **Per query it is compute-bound at the direct sum's own rate** (~2e11 solid angles a second),
#   so the gain is the work ratio. Reading caps as vertex-index pairs instead of stored positions
#   (a third of the memory) was 0.30x; accumulating the angles as a complex product to drop the
#   ``atan2`` was 0.81x.
# - **The 14-DOP test is 1.24-1.25x over the box alone**; leaf size is flat from 4 to 32 faces (32
#   stores the fewest cap edges); a 128-lane block is 1.23x over 32 lanes; Morton-sorting the
#   queries is 1.04-1.08x and not done. **The faces are in Hilbert order** (``face_curve_keys``):
#   against Morton, build and walk, 1.14 / 1.24x on ``bunny`` (10 k / 100 k queries), 1.19 / 1.35x
#   on ``dragon``, 1.21 / 1.44x on ``happy_buddha``, and the worst error against a float64 sum fell
#   from 3.9e-5 to 6.9e-6 (shorter patch boundaries, fewer caps a query). Taking
#   ``signed_distance_on_mesh(sign_mode="winding")``'s sign from this hierarchy instead of Warp's
#   order-2 walk is declined: a bare closest-point query plus this walk, before any wrapper, is
#   1.03-1.22x on ``bunny`` but 0.78x on ``dragon`` at 100 k queries, and Warp's sign agreed with
#   the exact one at all of 99 k ``offset_mesh`` lattice nodes on ``dragon``.
# - **A Barnes-Hut far field on top of the caps buys nothing** (Barill et al. 2018, order 1 and 2,
#   beta 2-8): the siblings a query is outside of touch its own node, so they are never well
#   separated, and forcing more expansions makes a block walk thousands of nodes serially (3-30x
#   slower). Warp's own order-2 walk (``wp::mesh_query_winding_number``, reachable only through
#   ``wp.func_native``) needs its accuracy at 8 for a 1.8e-5 error and is slower than this at 6.
# - **One block per query cell of a lattice (lanes over queries, the walk testing the cell's box)
#   was 16x slower** than one block per query on ``offset_mesh``'s dragon lattice.


# Faces per leaf. The cost is flat from 4 to 32; 32 keeps the fewest caps (a leaf is summed face by
# face anyway, and a node of a few leaves rarely has a perimeter below its face count).
WINDING_TREE_LEAF_FACES = 32
# The size gate in ``proximity.winding_number``: the hierarchy once both ``n_queries`` and
# ``n_queries * n_faces`` reach these, the tiled direct sum below. The build costs about a face's
# worth of work per face plus a fixed few tenths of a millisecond on CUDA, the direct sum a fixed
# cost per pair, so the crossover is a pair count with a query floor for meshes large enough that
# the build alone outweighs a few queries. Swept build + walk against the tiled sum (2026-10-06):
# CUDA level at 2.7e8 pairs on 16 k faces (0.98x), 2.6x / 1.3x / 1.5x at 2.2-2.8e8 pairs on 69 k /
# 0.87 M / 1.1 M faces, losing below 7e7 (0.3-0.9x); on 28 M faces 0.68x at 64 queries and 2.6x at
# 256. The CPU device's direct sum is two orders slower per pair and its build no slower per face,
# so its gate is far lower: 1.3-3.0x from 6.5e4 pairs at 64 queries on 320-5 k faces, 0.94x at 16
# queries.
#
# Since the build shortened (2026-12-29, near queries, tiled / hierarchy), level at 0.8-1.1e8 pairs
# on 35 k to 0.33 M faces, 2e8 on 0.87 M and past 1.6e8 on a soup of 20 k; at this gate 1.7-2.0x
# at 2 048 queries on 69 k and 82 k faces, 2.2x and 4.2x at as many on 0.16 M and 0.33 M.
WINDING_TREE_FROM_PAIRS_CUDA = 1 << 27
WINDING_TREE_FROM_QUERIES_CUDA = 128
WINDING_TREE_FROM_PAIRS_CPU = 1 << 16
WINDING_TREE_FROM_QUERIES_CPU = 32
# Lanes per query block: they split each node's cap edges and faces, striding by
# ``wp.block_dim()``. Swept build + walk at 16 / 32 / 64 / 128 lanes: 32 is best on 69 k faces
# (1.13x over 64 at 10 k queries, 1.50x at 100 k) and within 1.07x of the best (64) on 0.87-1.1 M
# faces; 128 lost to both everywhere but 28 M faces (1.01x). It is also the block width this module
# already launches with, so it adds no compiled variant of the module.
WINDING_TREE_BLOCK_DIM = 32
# Every ``atan2`` term is added as an integer multiple of ``2**-bits`` radians (the walk's
# ``fixed_point_scale`` is ``2**bits``), so the sum is the same whichever lane adds which term in
# whichever order: the cap edges are placed by atomic cursors, and the result is still
# bit-reproducible. A float32 term of magnitude at least ``2**(23 - bits)`` scales to an exact
# integer, so only smaller terms round, by at most half a unit. A query sums at most ``n_faces``
# terms -- a node contributes its cap only when that is shorter than its face list -- each at most
# ``pi < 4`` in magnitude, so ``bits = 61 - ceil(log2(n_faces))`` keeps the 64-bit total from
# overflowing; ``WINDING_FIXED_POINT_MAX_BITS`` caps it where no float32 term needs more.
WINDING_FIXED_POINT_MAX_BITS = 40
# Relative growth of a node's region before a query counts as outside it: the apex is rounded to
# float32, so it may sit an ulp outside a region it lies on the face of, and the identity needs it
# inside. Growing the region only sends a query down one more level.
WINDING_REGION_GROWTH = wp.float32(1.0e-6)


@wp.func
def diagonal_slabs(p: wp.vec3) -> wp.vec4:
    # Coordinates along the four body diagonals: with the box's three axes, a 14-DOP.
    return wp.vec4(p[0] + p[1] + p[2], p[0] + p[1] - p[2], p[0] - p[1] + p[2], -p[0] + p[1] + p[2])


@wp.kernel
def face_curve_keys(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    corners: wp.array[wp.float32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # dim == n_faces: the Hilbert code of each face centroid over the vertices' box, and the
    # face's own index, into the radix sort's double-width buffers. ``corners`` is
    # ``kernel_reduce.minmax_vec3_chunked``'s ``[lower, -upper]``, read here so no readback sits
    # between the reduction and the sort; ``kernels/array.point_curve_code`` keys every point
    # (``_common.space_filling_order``) on the same lattice. A Hilbert run is a more compact patch
    # than a Morton one, so the tree's nodes have shorter boundaries (fewer cap edges per query;
    # see the measurements above).
    f = wp.int32(wp.tid())
    lower, inv_extent = morton_frame(corners)
    a, b, c = kernel_triangles.face_vertices(vertices, faces, f)
    out_keys[f] = point_curve_code((a + b + c) / 3.0, lower, inv_extent, CURVE_HILBERT)
    out_order[f] = f


@wp.kernel
def winding_sorted_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    order: wp.array[wp.int32],
    out_corners: wp.array[wp.vec3],
    out_rank: wp.array[wp.int32],
) -> None:
    # dim == n_faces: the corners of the ``i``-th face in Hilbert order, three to a face, so a
    # node's faces are one contiguous run of positions, and each face's position in that order.
    i = wp.int32(wp.tid())
    f = order[i]
    a, b, c = kernel_triangles.face_vertices(vertices, faces, f)
    out_corners[3 * i] = a
    out_corners[3 * i + 1] = b
    out_corners[3 * i + 2] = c
    out_rank[f] = i


@wp.kernel
def winding_tree_nodes(
    corners: wp.array[wp.vec3],
    leaf_faces: wp.int32,
    n_leaves: wp.int32,
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
    out_slab_lower: wp.array[wp.vec4],
    out_slab_upper: wp.array[wp.vec4],
    out_corner_sum: wp.array[wp.vec3d],
    out_count: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
    tickets: wp.array[wp.int32],
) -> None:
    # dim == n_leaves: leaf ``j`` (node ``n_leaves + j``) over its sorted faces, then every node
    # above it. Past each node the thread takes a ticket on the parent, and the second of the two
    # children to arrive merges the parent from its own node and its sibling's (read from L2, past
    # this SM's L1) and climbs on; the first stops. ``tickets`` arrives zeroed and leaves zeroed
    # (the second arrival clears the slot), so the caller lends it the cursors ``fill_cap_edges``
    # needs zeroed.
    #
    # The merge is order-free -- min, max, an exact integer count and a two-term ``float64`` sum
    # per node, each taken left child first -- so the nodes are the bits a launch a level gave;
    # those launches were ten of dragon's nineteen. A thread a leaf, not a block: a block a leaf
    # with lane 0 forming it from corners its lanes had just gathered ran lucy's 875 k leaves
    # 5.3x slower than the gather and leaf launches it fused (22.9 against 4.3 ms), its few
    # resident blocks walking few leaves at once.
    j = wp.int32(wp.tid())
    n_faces = corners.shape[0] // 3
    start = wp.min(j * leaf_faces, n_faces)
    end = wp.min(start + leaf_faces, n_faces)
    # The leaf's box, the 14-DOP's diagonal slabs and the ``float64`` corner sum of its sorted
    # faces, corner by corner in that order. A padding leaf past the last face gets an empty
    # region.
    lower = wp.vec3(FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT)
    upper = -lower
    slab_lower = wp.vec4(
        FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT, FLOAT32_INF_CONSTANT
    )
    slab_upper = -slab_lower
    corner_sum = wp.vec3d()
    for t in range(3 * start, 3 * end):
        p = corners[t]
        lower = wp.min(lower, p)
        upper = wp.max(upper, p)
        d = diagonal_slabs(p)
        slab_lower = wp.min(slab_lower, d)
        slab_upper = wp.max(slab_upper, d)
        corner_sum = corner_sum + to_vec3d(p)
    count = end - start
    first = start
    k = n_leaves + j
    while True:
        out_lower[k] = lower
        out_upper[k] = upper
        out_slab_lower[k] = slab_lower
        out_slab_upper[k] = slab_upper
        out_corner_sum[k] = corner_sum
        out_count[k] = count
        out_first[k] = first
        if k == 1:
            return
        parent = k >> 1
        thread_fence()
        if wp.atomic_add(tickets, parent, 1) == 0:
            return
        thread_fence()
        tickets[parent] = 0
        sibling = k ^ 1
        sibling_lower = load_coherent_vec3(out_lower, sibling)
        sibling_upper = load_coherent_vec3(out_upper, sibling)
        sibling_slab_lower = load_coherent_vec4(out_slab_lower, sibling)
        sibling_slab_upper = load_coherent_vec4(out_slab_upper, sibling)
        sibling_corner_sum = load_coherent_vec3d(out_corner_sum, sibling)
        sibling_count = load_coherent_int(out_count, sibling)
        if (k & 1) == 0:
            lower = wp.min(lower, sibling_lower)
            upper = wp.max(upper, sibling_upper)
            slab_lower = wp.min(slab_lower, sibling_slab_lower)
            slab_upper = wp.max(slab_upper, sibling_slab_upper)
            corner_sum = corner_sum + sibling_corner_sum
            count = count + sibling_count
        else:
            lower = wp.min(sibling_lower, lower)
            upper = wp.max(sibling_upper, upper)
            slab_lower = wp.min(sibling_slab_lower, slab_lower)
            slab_upper = wp.max(sibling_slab_upper, slab_upper)
            corner_sum = sibling_corner_sum + corner_sum
            count = sibling_count + count
            first = load_coherent_int(out_first, sibling)
        k = parent


@wp.func
def halfedge_cap_levels(
    h: wp.int32,
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    leaf_faces: wp.int32,
    depth: wp.int32,
) -> tuple[wp.int32, wp.int32]:
    # Halfedge ``h``'s leaf, and the shallowest tree level at which it lies on a node's boundary:
    # it does at every level from there down to the leaves. It cancels against its mate inside
    # every node holding both faces, i.e. down to their leaves' lowest common ancestor, whose
    # level is ``depth`` minus the bit length of the two leaf indices' xor -- but only when the
    # mate runs the other way. A boundary edge, a same-way pair and a non-manifold edge
    # (``mates[h] < 0`` or a mate that does not reverse ``h``) never cancel: always correct, a
    # cancelled pair only saves work. ``count_cap_edges`` and ``fill_cap_edges`` must agree
    # halfedge by halfedge, hence one function.
    f = h // 3
    leaf = rank[f] // leaf_faces
    first_level = wp.int32(0)
    mate = mates[h]
    if mate >= 0:
        if faces[mate] == halfedge_destination(faces, h):
            x = leaf ^ (rank[mate // 3] // leaf_faces)
            bits = wp.int32(0)
            while x > 0:
                x = x >> 1
                bits += 1
            first_level = depth - bits + 1
    return leaf, first_level


@wp.kernel
def count_cap_edges(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    leaf_faces: wp.int32,
    depth: wp.int32,
    out_perimeter: wp.array[wp.int32],
) -> None:
    # dim == 3 * n_faces: each halfedge adds itself to the perimeter of every internal node (levels
    # below ``depth``) on whose boundary it lies. ``out_perimeter`` is zeroed by the caller.
    #
    # Declined (2026-11-11): this kernel and ``fill_cap_edges`` taking their halfedges in the
    # faces' sorted order (``order[t // 3]``, the leaf from the position, no ``rank`` read) put a
    # warp's per-node atomics on the same few nodes: lucy count 1.63 -> 3.44 ms, fill 3.28 -> 4.91
    # ms, dragon count 1.4x; warp peer pre-sums of the count (``warp_peer_lanes``) took dragon
    # 0.88x but lucy still 1.44x.
    h = wp.int32(wp.tid())
    leaf, first_level = halfedge_cap_levels(h, faces, mates, rank, leaf_faces, depth)
    for level in range(first_level, depth):
        wp.atomic_add(out_perimeter, ((1 << depth) + leaf) >> (depth - level), 1)


@wp.func
def keeps_cap(
    k: wp.int32, n_leaves: wp.int32, perimeter: wp.array[wp.int32], count: wp.array[wp.int32]
) -> wp.bool:
    # Does node ``k`` keep a cap? Internal nodes only, and only when the cap is cheaper than the
    # node's faces. The offsets, the fill and the walk all ask this, so it is one function.
    return k >= 1 and k < n_leaves and perimeter[k] < count[k]


@wp.kernel
def cap_edge_counts(
    n_leaves: wp.int32,
    perimeter: wp.array[wp.int32],
    count: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # dim == 2 * n_leaves: node ``k``'s cap size into ``out_offsets[k + 1]`` (0 for a node without a
    # cap) and the leading 0, for an in-place inclusive scan into the ``n + 1`` offsets.
    k = wp.int32(wp.tid())
    size = wp.int32(0)
    if keeps_cap(k, n_leaves, perimeter, count):
        size = perimeter[k]
    out_offsets[k + 1] = size
    if k == 0:
        out_offsets[0] = 0


@wp.kernel
def fill_cap_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    rank: wp.array[wp.int32],
    leaf_faces: wp.int32,
    depth: wp.int32,
    perimeter: wp.array[wp.int32],
    count: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    out_cap_start: wp.array[wp.vec3],
    out_cap_end: wp.array[wp.vec3],
    out_fill: wp.array[wp.int32],
) -> None:
    # dim == 3 * n_faces: ``count_cap_edges`` again, writing each halfedge's endpoints into the cap
    # of every node that keeps one. ``out_fill`` is a zeroed per-node cursor, so the order inside a
    # cap varies run to run; the walk's fixed-point sum does not see it.
    #
    # Declined (2026-11-11): the count leaving each halfedge's first level in the mates' slot for
    # this pass to read instead of the mate, its face and its rank. Lucy count 1.60 -> 1.76 ms
    # (the store) and this pass 3.28 -> 3.47-3.56 ms (its rank load then waits on the level).
    h = wp.int32(wp.tid())
    leaf, first_level = halfedge_cap_levels(h, faces, mates, rank, leaf_faces, depth)
    n_leaves = wp.int32(1) << depth
    if first_level < depth:
        u, v = halfedge_endpoints(faces, h)
        a = vertices[u]
        b = vertices[v]
        for level in range(first_level, depth):
            k = (n_leaves + leaf) >> (depth - level)
            if keeps_cap(k, n_leaves, perimeter, count):
                slot = offsets[k] + wp.atomic_add(out_fill, k, 1)
                out_cap_start[slot] = a
                out_cap_end[slot] = b


@wp.func
def outside_node_region(
    q: wp.vec3,
    slabs: wp.vec4,
    lower: wp.vec3,
    upper: wp.vec3,
    slab_lower: wp.vec4,
    slab_upper: wp.vec4,
) -> wp.bool:
    # Is ``q`` outside the node's 14-DOP, grown by ``WINDING_REGION_GROWTH`` of its coordinates'
    # magnitude? A ``nan`` query reports outside (every comparison is false), and its fan sum is
    # ``nan`` like the direct sum's.
    scale = wp.max(
        wp.max(wp.abs(lower[0]), wp.abs(upper[0])),
        wp.max(
            wp.max(wp.abs(lower[1]), wp.abs(upper[1])), wp.max(wp.abs(lower[2]), wp.abs(upper[2]))
        ),
    )
    grow = WINDING_REGION_GROWTH * scale
    box_grow = wp.vec3(grow, grow, grow)
    slab_grow = 3.0 * wp.vec4(grow, grow, grow, grow)
    if not is_in_aabb(q, lower - box_grow, upper + box_grow):
        return True
    lo = slab_lower - slab_grow
    hi = slab_upper + slab_grow
    return not (
        slabs[0] >= lo[0]
        and slabs[0] <= hi[0]
        and slabs[1] >= lo[1]
        and slabs[1] <= hi[1]
        and slabs[2] >= lo[2]
        and slabs[2] <= hi[2]
        and slabs[3] >= lo[3]
        and slabs[3] <= hi[3]
    )


@wp.func
def fixed_point_angle(detf: wp.float32, denom: wp.float32, scale: wp.float32) -> wp.int64:
    return wp.int64(wp.round(wp.atan2(detf, denom) * scale))


@wp.kernel
def winding_number_tree(
    corners: wp.array[wp.vec3],
    n_leaves: wp.int32,
    lower: wp.array[wp.vec3],
    upper: wp.array[wp.vec3],
    slab_lower: wp.array[wp.vec4],
    slab_upper: wp.array[wp.vec4],
    corner_sum: wp.array[wp.vec3d],
    count: wp.array[wp.int32],
    first: wp.array[wp.int32],
    perimeter: wp.array[wp.int32],
    cap_offsets: wp.array[wp.int32],
    cap_start: wp.array[wp.vec3],
    cap_end: wp.array[wp.vec3],
    fixed_point_scale: wp.float32,
    fixed_point_to_turns: wp.float64,
    query_points: wp.array[wp.vec3],
    out_winding: wp.array[wp.float32],
) -> None:
    # One block per query (``launch_tiled``, dim == n_queries). Every lane walks the whole tree --
    # the same branches, since they share the query -- and the lanes split each node's cap edges or
    # faces, striding by ``wp.block_dim()`` (one lane on the CPU device, which
    # then covers them all). The walk is stackless: descend to ``2k``; past a finished node climb
    # while it is a right child, then step to its sibling; the root finishing ends it.
    q_index, lane = wp.tid()
    block = wp.block_dim()
    q = query_points[q_index]
    slabs = diagonal_slabs(q)
    total = wp.int64(0)
    k = wp.int32(1)
    while True:
        c = count[k]
        descend = False
        if c > 0:
            outside = outside_node_region(
                q, slabs, lower[k], upper[k], slab_lower[k], slab_upper[k]
            )
            if outside and keeps_cap(k, n_leaves, perimeter, count):
                apex = to_vec3(corner_sum[k] / wp.float64(3 * c))
                v0 = apex - q
                vl0 = wp.length(v0)
                for t in range(cap_offsets[k] + lane, cap_offsets[k + 1], block):
                    detf, denom = solid_angle_terms(v0, vl0, cap_start[t], cap_end[t], q)
                    total += fixed_point_angle(detf, denom, fixed_point_scale)
            elif outside or k >= n_leaves:
                start = first[k]
                for t in range(start + lane, start + c, block):
                    c0, c1, c2 = kernel_triangles.corner_triple(corners, t)
                    v0 = c0 - q
                    detf, denom = solid_angle_terms(v0, wp.length(v0), c1, c2, q)
                    total += fixed_point_angle(detf, denom, fixed_point_scale)
            else:
                descend = True
        if descend:
            k = 2 * k
        else:
            while (k & 1) == 1 and k > 1:
                k = k >> 1
            if k == 1:
                break
            k = k + 1
    block_total = block_sum(total)
    if lane == 0:
        out_winding[q_index] = wp.float32(wp.float64(block_total) * fixed_point_to_turns)


@wp.func
def mesh_aabb_collect(
    mesh_id: wp.uint64,
    lower: wp.vec3,
    upper: wp.vec3,
    max_hits: wp.int32,
    write: wp.bool,
    base: wp.int32,
    out_indices: wp.array[wp.int32],
) -> wp.int32:
    # Count (``write=False``) or emit at ``base`` (``write=True``) up to ``max_hits`` face hits.
    query = wp.mesh_query_aabb(mesh_id, lower, upper)
    face_idx = wp.int32(0)
    c = wp.int32(0)
    # ``wp.mesh_query_next`` is the canonical iterator from Warp 1.17 -- it advances an AABB query
    # and a sphere query alike, and ``wp.mesh_query_aabb_next`` survives only as its alias.
    #
    # The cap is checked *first*: this is a genuine short-circuit (the codegen'd C++ ``&&``), so
    # once ``c`` reaches ``max_hits`` the loop stops asking the BVH for another candidate instead of
    # advancing the traversal one more step only to discard what it finds.
    while c < max_hits and wp.mesh_query_next(query, face_idx):
        if write:
            out_indices[base + c] = face_idx
        c = c + 1
    return c


@wp.kernel
def query_mesh_aabb_count(
    query_lower: wp.array[wp.vec3],
    query_upper: wp.array[wp.vec3],
    mesh_id: wp.uint64,
    max_hits: wp.int32,
    lanes: wp.int32,
    out_counts: wp.array[wp.int32],
) -> None:
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    out_counts[tid] = mesh_aabb_collect(
        mesh_id,
        query_lower[tid],
        query_upper[tid],
        max_hits,
        wp.bool(False),
        wp.int32(0),
        out_counts,
    )


@wp.kernel
def query_mesh_aabb_neighbors(
    query_lower: wp.array[wp.vec3],
    query_upper: wp.array[wp.vec3],
    mesh_id: wp.uint64,
    max_hits: wp.int32,
    offsets: wp.array[wp.int32],
    lanes: wp.int32,
    out_indices: wp.array[wp.int32],
) -> None:
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    mesh_aabb_collect(
        mesh_id,
        query_lower[tid],
        query_upper[tid],
        max_hits,
        wp.bool(True),
        offsets[tid],
        out_indices,
    )


@wp.kernel
def lift_vec2_and_bound(
    vertices: wp.array[wp.vec2], out_lifted: wp.array[wp.vec3], out_corners: wp.array[wp.float32]
) -> None:
    # ``containing_faces_2d``'s setup in one launch: each 2D vertex lifted to ``z = 0`` (the mesh
    # ``face_containing_point_2d`` queries) and folded into the packed box ``out_corners`` that
    # sizes its search radius. ``minmax_vec3_chunked``'s shape -- one thread per ``TILE_1D``
    # vertices, launched at ``reduce.chunks_1d``, ``out_corners`` seeded ``inf`` -- over the lifted
    # points it writes, so the box is the one that kernel read off them.
    offset, count = block_chunk(vertices.shape[0], wp.int32(wp.tid()), TILE_1D)
    if count <= 0:
        return
    lower = lift_vec2(vertices[offset], wp.float32(0.0))
    upper = lower
    out_lifted[offset] = lower
    for k in range(1, count):
        p = lift_vec2(vertices[offset + k], wp.float32(0.0))
        out_lifted[offset + k] = p
        lower = wp.min(lower, p)
        upper = wp.max(upper, p)
    atomic_min_packed_box(out_corners, wp.int32(0), lower, upper)


@wp.kernel
def face_containing_point_2d(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    vertices: wp.array[wp.vec2],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec2],
    corners: wp.array[wp.float32],
    search_scale: wp.float32,
    barycentric_epsilon: wp.float32,
    out_face: wp.array[wp.int32],
) -> None:
    # Point location in a 2D triangulation: a closest-point query against the same triangulation
    # lifted to ``z = 0`` picks the *candidate* face, and a barycentric sign test decides.
    #
    # The candidate is sufficient rather than merely plausible: a point inside some triangle is at
    # distance zero from it, so the closest triangle is a containing one whenever any exists.
    #
    # The two-stage form is not redundant. Accepting on the query radius alone misclassifies a
    # fraction of a percent of random queries -- the closest-point distance for an in-plane point is
    # not exactly zero in float32, so a radius tight enough to reject points just outside the
    # triangulation also rejects points just inside it, and **no radius separates the two**. The
    # barycentric test is a sign test on the query's own coordinates, orders of magnitude sharper,
    # so the radius only has to be loose enough to find the candidate.
    #
    # An unbounded query returns the identical answer (a query farther than the radius from every
    # face has a barycentric coordinate far below ``-barycentric_epsilon``), and it was measured and
    # declined: the radius prunes the descent of every query landing outside, so dropping it, and
    # with it the reduction and readback that size it, is 2.4x at 40 000 queries on CUDA but
    # 1.1-1.2x slower at a million, and 1.2-2.3x slower at every size on the CPU.
    #
    # The radius is ``search_scale`` times the triangulation's box diagonal, read from
    # ``lift_vec2_and_bound``'s ``corners`` (upper corner negated) in the thread rather than on the
    # host, so sizing it costs no readback. Since the answer does not depend on the radius beyond
    # its being loose enough, its float32 rounding here is immaterial.
    tid = wp.int32(wp.tid())
    p = points[tid]
    out_face[tid] = wp.int32(-1)
    extent = wp.vec3(-corners[3] - corners[0], -corners[4] - corners[1], -corners[5] - corners[2])
    search_radius = search_scale * wp.length(extent)
    face, _u, _v = closest_face(mesh_id, tree, lift_vec2(p, wp.float32(0.0)), search_radius)
    if face < 0:
        return

    c0, c1, c2 = kernel_triangles.face_vertices(vertices, faces, face)
    barycentric = barycentric_2d(c0, c1, c2, p)
    if wp.min(barycentric[0], wp.min(barycentric[1], barycentric[2])) >= -barycentric_epsilon:
        out_face[tid] = face


@wp.func
def box_diagonal_d(corners: wp.array[wp.float32], box: wp.int32) -> wp.float64:
    # Diagonal of packed box ``box`` of a ``minmax_vec3_chunked`` corner buffer (upper corner
    # negated), in ``float64``: the differences and squares of ``float32`` corners are exact there.
    base = 6 * box
    total = wp.float64(0.0)
    for axis in range(3):
        extent = wp.float64(-corners[base + 3 + axis]) - wp.float64(corners[base + axis])
        total += extent * extent
    return wp.sqrt(total)


@wp.kernel
def contains_points_sign_parity(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    points: wp.array[wp.vec3],
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
    lanes: wp.int32,
    out_contains: wp.array[wp.bool],
) -> None:
    # The mesh's box is its BVH root's bound, the exact box of its faces' corners on every
    # builder (CPU; CUDA SAH, median and LBVH): a point outside it is outside the mesh. A point
    # inside takes the parity vote alone. ``mesh_query_point_sign_parity`` first searches the
    # closest face within the box diagonal, which for a point strictly inside the box is any
    # non-sliver face, so its ``result`` held for every mesh with one and its search (most of the
    # tree for a point deep inside a round body) bought nothing.
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    p = points[tid]
    bvh = wp.mesh_get_bvh(mesh_id)
    root = bvh_root(bvh)
    if not is_strictly_inside_aabb(p, bvh_node_bound(bvh, root, 0), bvh_node_bound(bvh, root, 1)):
        out_contains[tid] = False
        return
    out_contains[tid] = inside_parity_vote(mesh_id, tree, p, n_sample, perturbation_scale)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (WINDING_TREE_BLOCK_DIM,))


_declare_block_dims()
