import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT, TILE_1D, TOLERANCE_MERGE_CONSTANT, TWO_PI
from ordito.kernels import triangles as kernel_triangles
from ordito.kernels.array import (
    CURVE_HILBERT,
    RegisterBlockedTable,
    atomic_min_packed_box,
    atomic_min_unless_below,
    declare_block_dims,
    lattice_position,
    lift_vec2,
    morton_frame,
    ordered_item,
    point_curve_code,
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
    aabbs_meet,
    barycentric_2d,
    closest_point_on_segment,
    is_in_aabb,
    is_strictly_inside_aabb,
    point_triangle_offset,
    segment_aabb,
    triangle_aabb,
    triangle_area_vector,
    triangle_triangle_distance_sq,
    vec3_equal,
    vector_angle,
)
from ordito.kernels.reduce import (
    block_argmin,
    block_chunk,
    block_max,
    block_sum,
    load_coherent_int,
    load_coherent_vec3,
    load_coherent_vec3d,
    load_coherent_vec4,
    minmax_vec3_chunk,
    thread_fence,
)

wp.set_module_options({"enable_backward": False})

# ``face_to_mesh_distance`` / ``_tiled`` publish each thread's own best distance into
# ``global_best_sq`` so other threads can prune against it (see the wrapper's seeding comment for
# why this needs a bound rather than a tight one). Publishing the *exact* value has the same
# bound-is-the-answer failure the wrapper's seed epsilon already guards against, one level down and
# across threads rather than across the two passes: whenever two distinct query faces genuinely tie
# for the global minimum -- the documented common case, e.g. every face around the vertex realising
# the closest approach -- and both have a tight (corner-touching) AABB against the target, the first
# thread to publish the exact minimum prunes the *other* tied thread's own winning candidate before
# it reaches the leaf test, leaving that thread's ``out_distance_sq`` at ``inf``. The reported
# distance is still correct (the surviving thread found it too), but the documented "``face_a`` is
# the lowest index on a tie" guarantee silently depends on scheduling order. The same relative
# margin the wrapper's seed uses keeps every publication just loose enough that a tied thread's own
# tight bound is never pruned by another thread's, at a prune strength cost too small to measure.
_GLOBAL_BEST_RELAX = wp.float32(1.0 + 1e-4)

# ...and a floor under that publication, for the one distance the relaxation cannot loosen: ``0``.
# The prune skips a candidate whose box gap is ``>=`` the limit, so once some thread publishes an
# exact zero every other thread's zero-gap candidates -- the crossings of every other face that
# touches the target -- are skipped, and which face comes back as ``face_a`` is whichever thread
# published first rather than the lowest index. The wrapper floors its seed at the same value for
# the same reason. Measured before the floor: CUDA returned a different ``face_a`` than the cpu
# device on overlapping pairs, and not always the same one twice.
_MIN_POSITIVE_FLOAT32 = wp.float32(1.1754943508222875e-38)

# ``mesh_to_mesh_distance``'s three running scalars, one ``float32`` buffer: the published global
# best squared distance every walker prunes against (slot 0, which ``update_nearest_face_pair``
# reads), the brute-force corner seed that caps the sampled bound queries, and the sampled upper
# bound itself, which grows every query face's broad-phase box. The bound stays on the device, so
# the walk is issued behind the sampling with no readback in between.
BEST_SQ_SLOT = wp.int32(0)
SEED_SQ_SLOT = wp.int32(1)
UPPER_BOUND_SLOT = wp.int32(2)


@wp.func
def publish_best_sq(global_best_sq: wp.array[wp.float32], distance_sq: wp.float32) -> None:
    # Publish a real squared distance between the surfaces into the running prune limit, relaxed by
    # ``_GLOBAL_BEST_RELAX`` and floored at ``_MIN_POSITIVE_FLOAT32`` for the reasons above. The
    # map is monotone in ``distance_sq``, so the minimum of the publications is the publication of
    # the minimum: the sampled bound phase seeds the limit with this rule too, one point at a time.
    # A read before the atomic (``atomic_min_unless_below``) measured 1.00x on dragon
    # ``mesh_to_mesh_distance``: the walkers publish rarely enough that the slot does not contend.
    wp.atomic_min(
        global_best_sq,
        BEST_SQ_SLOT,
        wp.max(distance_sq * _GLOBAL_BEST_RELAX, _MIN_POSITIVE_FLOAT32),
    )


@wp.func
def closest_point_query_barycentric(
    mesh_id: wp.uint64, p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32, wp.vec3]:
    # One point's closest point on the mesh, its distance, the face carrying it and the point's
    # weights on that face's three corners in order (``mesh_eval_position``'s
    # ``(u, v, 1 - u - v)``); a miss returns the query point, ``max_dist``, ``-1`` and zero
    # weights, so the sentinel convention lives in one place.
    #
    # Named rather than left inline in the kernel below because ``registration``'s ICP loop fuses
    # this query with the passes that consume its answer, and a cross-reference in prose is a
    # claim only a shared function can keep true.
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    if query.result:
        closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
        weights = wp.vec3(query.u, query.v, wp.float32(1.0) - query.u - query.v)
        return closest, wp.length(p - closest), query.face, weights
    return p, max_dist, wp.int32(-1), wp.vec3(0.0, 0.0, 0.0)


@wp.func
def closest_point_query(
    mesh_id: wp.uint64, p: wp.vec3, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32]:
    # ``closest_point_query_barycentric`` without the weights, for the callers that read only
    # the point, its distance and its face.
    closest, distance, face, _weights = closest_point_query_barycentric(mesh_id, p, max_dist)
    return closest, distance, face


@wp.func
def closest_point_query_within_barycentric(
    mesh_id: wp.uint64, p: wp.vec3, bound: wp.float32, max_dist: wp.float32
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
        closest, distance, face, weights = closest_point_query_barycentric(mesh_id, p, bound)
    if face < 0:
        closest, distance, face, weights = closest_point_query_barycentric(mesh_id, p, max_dist)
    return closest, distance, face, weights


@wp.func
def closest_point_query_within(
    mesh_id: wp.uint64, p: wp.vec3, bound: wp.float32, max_dist: wp.float32
) -> tuple[wp.vec3, wp.float32, wp.int32]:
    # ``closest_point_query_within_barycentric`` without the weights.
    closest, distance, face, _weights = closest_point_query_within_barycentric(
        mesh_id, p, bound, max_dist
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
def seed_bound(
    mesh_id: wp.uint64, seeds: wp.array[wp.int32], slot: wp.int32, p: wp.vec3
) -> wp.float32:
    # An upper bound on ``p``'s distance to the mesh: its distance to a point of the seed face,
    # with slack; infinite when there is no seed. Any point of the face bounds the answer, so the
    # nearest one is only approximated: the plane's barycentric projection, clamped into the face.
    if seeds.shape[0] == 0:
        return wp.float32(wp.inf)
    face = seeds[slot]
    if face < 0:
        return wp.float32(wp.inf)
    a = wp.mesh_get_point(mesh_id, 3 * face)
    ab = wp.mesh_get_point(mesh_id, 3 * face + 1) - a
    ac = wp.mesh_get_point(mesh_id, 3 * face + 2) - a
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
def face_offset_d(mesh_id: wp.uint64, face: wp.int32, p: wp.vec3d) -> wp.vec3d:
    # ``p`` minus its closest point on one mesh face, in ``float64``.
    corner = face * 3
    a = wp.vec3d(wp.mesh_get_point(mesh_id, corner))
    b = wp.vec3d(wp.mesh_get_point(mesh_id, corner + 1))
    c = wp.vec3d(wp.mesh_get_point(mesh_id, corner + 2))
    return point_triangle_offset(p, a, b, c)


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


_BVH_BALL_ROOT = "return *((const wp::BVH*)bvh_id)->root;"


@wp.func_native(_BVH_BALL_ROOT)
def bvh_ball_root(bvh_id: wp.uint64) -> wp.int32: ...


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
    root = bvh_ball_child(lowers, uppers, bvh_ball_root(bvh), center, r_sq)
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
    if tid < 0:
        return
    i = ordered_item(order, tid)
    p = points[i]
    bound = seed_bound(mesh_id, seeds, tid // CLOSEST_FACE_SEED_STRIDE, p)
    closest, distance, face, weights = closest_point_query_within_barycentric(
        mesh_id, p, bound, max_dist
    )
    out_closest[i] = closest
    out_distance[i] = distance
    out_face[i] = face
    if out_barycentric.shape[0] > 0:
        out_barycentric[i] = weights


@wp.func
def pair_query(
    first_mesh: wp.uint64,
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
    second_points: wp.array[wp.vec3],
    first_order: wp.array[wp.int32],
    second_order: wp.array[wp.int32],
    item: wp.int32,
) -> tuple[wp.uint64, wp.vec3, wp.int32]:
    # Item ``item`` of a pair's concatenated queries, as ``(mesh, point, row)``: an item below
    # ``first_points``' length queries ``first_mesh`` and the rest query ``second_mesh``, each side
    # in its ``_common.search_order`` (index order for ``None``).
    n_first = first_points.shape[0]
    if item < n_first:
        row = ordered_item(first_order, item)
        return first_mesh, first_points[row], row
    i = ordered_item(second_order, item - n_first)
    return second_mesh, second_points[i], n_first + i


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
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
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
    mesh_id, p, _row = pair_query(
        first_mesh, first_points, second_mesh, second_points, first_order, second_order, item
    )
    _closest, _distance, face = closest_point_query(mesh_id, p, max_dist)
    out_face[tid] = face


@wp.kernel
def closest_faces_both_ways(
    first_mesh: wp.uint64,
    first_points: wp.array[wp.vec3],
    second_mesh: wp.uint64,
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
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    mesh_id, p, row = pair_query(
        first_mesh, first_points, second_mesh, second_points, first_order, second_order, tid
    )
    bound = seed_bound(mesh_id, seeds, seed_slot(first_points.shape[0], tid), p)
    _closest, distance, face = closest_point_query_within(mesh_id, p, bound, wp.float32(wp.inf))
    out_distance[row] = distance
    out_face[row] = face


@wp.kernel
def closest_faces_and_nearest_points(
    mesh_id: wp.uint64,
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
    tid = walk_item(wp.int32(wp.tid()), lanes)
    if tid < 0:
        return
    n_points = points.shape[0]
    index = wp.int32(-1)
    distance = wp.float32(0.0)
    row = wp.int32(0)
    if tid < n_points:
        row = ordered_item(points_order, tid)
        _closest, distance, index = closest_point_query(mesh_id, points[row], wp.float32(wp.inf))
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


@wp.func
def face_pair_distance_sq(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    lower: wp.vec3,
    upper: wp.vec3,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    candidate: wp.int32,
    limit: wp.float32,
) -> wp.float32:
    # One broad-phase candidate, tested: the exact triangle-triangle distance, or ``inf`` when the
    # box gap alone already rules the pair out. A box-to-box gap is a lower bound on the triangle
    # distance, so a candidate whose boxes are farther apart than ``limit`` cannot win and never
    # reaches the fifteen-case leaf test.
    #
    # Shared by the two kernels below, which differ only in *who walks the candidates*: a thread
    # each in ``face_to_mesh_distance``, a whole block in ``face_to_mesh_distance_tiled``.
    #
    # The box gap is the squared distance between the two boxes: per axis, the gap between them or
    # zero when they overlap.
    b_lower = target_lower[candidate]
    b_upper = target_upper[candidate]
    gap = wp.max(wp.max(lower - b_upper, b_lower - upper), wp.vec3(0.0, 0.0, 0.0))
    if wp.length_sq(gap) >= limit:
        return FLOAT32_INF_CONSTANT
    b0, b1, b2 = kernel_triangles.face_vertices(target_vertices, target_faces, candidate)
    return triangle_triangle_distance_sq(a0, a1, a2, b0, b1, b2)


@wp.func
def query_face_broad_phase(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32, upper_bound: wp.float32
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.vec3, wp.vec3, wp.vec3, wp.vec3]:
    # One query face's three corners, its own AABB, and that box grown by ``upper_bound`` -- which
    # is the box handed to the traversal, and the reason the ungrown one is returned beside it:
    # ``face_pair_distance_sq`` prunes on the *ungrown* gap, so a caller needs both.
    #
    # Shared by the two kernels below, which differ only in who walks the candidates.
    a0, a1, a2 = kernel_triangles.face_vertices(vertices, faces, f)
    lower, upper = triangle_aabb(a0, a1, a2)
    margin = wp.vec3(upper_bound, upper_bound, upper_bound)
    return a0, a1, a2, lower, upper, lower - margin, upper + margin


@wp.func
def update_nearest_face_pair(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    lower: wp.vec3,
    upper: wp.vec3,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    candidate: wp.int32,
    best: wp.float32,
    witness: wp.int32,
    global_best_sq: wp.array[wp.float32],
) -> tuple[wp.float32, wp.int32]:
    # One candidate, tested and folded into the walker's running best: the new ``(best, witness)``,
    # and the publication into ``global_best_sq`` that lets every other walker prune against it.
    #
    # This is the *decision rule*, not just the arithmetic, and that is why it is named. The two
    # kernels below wrote it out identically -- the prune limit is ``wp.min(local, global)``, the
    # update is strictly ``<`` so the lowest-index candidate wins a tie, and the publication is
    # relaxed by ``_GLOBAL_BEST_RELAX`` for the reason this module's header documents. A copy of a
    # three-part rule like that is a copy that drifts, and the module header's argument for the
    # relaxation is a claim only a shared function can keep true for both walkers.
    distance_sq = face_pair_distance_sq(
        a0,
        a1,
        a2,
        lower,
        upper,
        target_vertices,
        target_faces,
        target_lower,
        target_upper,
        candidate,
        wp.min(best, global_best_sq[BEST_SQ_SLOT]),
    )
    if distance_sq < best:
        publish_best_sq(global_best_sq, distance_sq)
        return distance_sq, candidate
    return best, witness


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
    n_samples: wp.int32,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    out_bounds: wp.array[wp.float32],
    out_lower: wp.array[wp.vec3],
    out_upper: wp.array[wp.vec3],
) -> None:
    # The smallest distance from a sample point of the query surface to the target -- the upper
    # bound the broad phase is grown by, into ``out_bounds[UPPER_BOUND_SLOT]`` -- and the same
    # distance published into the walk's prune limit (``publish_best_sq``), so the walk starts
    # from it with no host round trip. ``max_dist`` is ``sampled_corner_gap_sq``'s seed, so a point
    # farther than it is a miss that stops near the top of the BVH and returns ``max_dist``, which
    # is still a valid upper bound; and the seed's own query point is a sample here too, so the
    # minimum never rests on a miss.
    #
    # The read before the atomics (``atomic_min_unless_below``) keeps the single-slot contention to
    # the points that can improve it; ``atomic_min`` is exact, so the minimum is the one a reduction
    # would return.
    #
    # The ``n_samples`` leading threads are the samples; the trailing ``len(out_lower)`` write the
    # target's per-face boxes the walk prunes with (``triangles.face_aabb_bounds``), which depend
    # on nothing here and so take no launch of their own.
    t = wp.int32(wp.tid())
    if t >= n_samples:
        kernel_triangles.write_face_aabb(
            target_vertices, target_faces, t - n_samples, out_lower, out_upper
        )
        return
    p = sampled_corner(query_vertices, query_faces, query_stride, t)
    _closest, distance, _face = closest_point_query(
        target_mesh, p, wp.sqrt(out_bounds[SEED_SQ_SLOT]) * _SEED_RELAX
    )
    if atomic_min_unless_below(out_bounds, UPPER_BOUND_SLOT, distance):
        publish_best_sq(out_bounds, distance * distance)


# Why the straggler walk below is not ``wp.tile_bvh_query_aabb`` (Warp 1.20,
# ``warp/native/tile_bvh.h``), which it used to be: that builtin can drop primitives and read past
# its own shared memory. Warp 1.20's fix of the tiled walk (GH-2181) bounds its node stack, not
# this result buffer: a 511-face leaf met by one query still faults (CUDA error 700) on the CUDA
# LBVH, as on 1.19. A traversal round hands each of the ``block_dim`` lanes at most one node
# and appends every primitive of each leaf it meets to a shared buffer of ``5 * block_dim`` entries,
# starting with fewer than ``block_dim`` left over. The count is an unconditional ``atomicAdd``,
# only the *write* is guarded, and the round ends with each lane reading
# ``buffer[count - block_dim + lane]``. That stays inside the buffer only while every leaf holds at
# most four primitives -- the default leaf size, but not a bound: every Warp BVH builder turns a
# node near depth ``BVH_QUERY_STACK_SIZE`` (32) into a leaf whatever its size -- at depth 32 in
# ``bvh.cu::mark_packed_leaf_nodes``, at depth 31 in ``bvh.cpp`` and ``bvh_cubql.cu``. The
# bunnies have no such leaf, ``dragon`` and ``happy_buddha`` a few dozen, and ``lucy`` 0.9 M,
# holding up to 28 faces each and a quarter of its faces; a round meeting enough of them overran
# the buffer, the primitives the guarded write skipped were lost, and the read past the buffer
# faulted (CUDA error 700, an out-of-bounds ``__shared__`` read *inside* the builtin, where no
# check on the index it returns can reach). A lucy pair 1.01 extents apart hit it.
#
# So the builtin walks only a query that meets no leaf of more than ``TILE_WALK_LEAF_MAX``
# primitives (``meets_overfull_leaf``, over the node bitset ``mark_overfull_leaves`` builds once per
# call) -- every query on a BVH without such leaves -- in ``face_to_mesh_distance_tiled``. Any other
# query goes to ``face_to_mesh_distance_tiled_overfull``, whose ``block_walk_nearest_face_pair``
# walks the tree itself with Warp's cooperative ``wp.tile_stack`` for the node stack -- whose push
# reports a dropped value instead of losing it -- and lets each lane enumerate the primitives of the
# leaf it holds on its own, so there is no result buffer to overrun at any leaf size. It is the
# slower of the two where both are safe (each round pays the stack's barriers, and a lane's leaf
# tests are not spread over the block), and as fast on ``lucy``, whose stragglers it takes. Two
# kernels rather than one with both walks, because the builtin's kernel ran measurably slower with
# the other walk compiled into it, even untaken.

# The most primitives a leaf may hold for ``wp.tile_bvh_query_aabb`` to walk a query meeting it: a
# round then ends with at most ``block_dim - 1 + 4 * block_dim`` results, inside its buffer.
TILE_WALK_LEAF_MAX = 4

# The walk's node stack, in entries for the whole block. A round pops at most one node per lane and
# pushes at most two, and no internal node sits below depth 31, so at the 32-lane block
# ``proximity._QUERY_TILE_WIDTH`` sets the stack holds about ``32 * 33`` entries at most; a push
# past the capacity anyway sends the query to the serial walk rather than losing a subtree.
BLOCK_WALK_STACK = 2048

# Reads of a ``wp.Bvh``'s nodes, which no Warp builtin exposes (``warp/native/bvh.h``): a node's box
# corner (``side`` 0 lower, 1 upper), its two packed indices (a leaf's range ``[first, second)`` in
# ``primitive_indices``, an internal node's two children), its leaf bit, the primitive at a
# position of ``primitive_indices``, the root node, a node's parent (-1 at the root) and the count
# of nodes the builder initialised. The layout is Warp's: re-probe these at every Warp upgrade.
#
# That count is not ``max_nodes``, the ``2n - 1`` capacity every builder allocates. The device LBVH
# builds all of them and never writes ``num_nodes``: ``wp_bvh_create_device`` copies an
# uninitialised stack ``wp::BVH`` (``bvh.cu``), so the field is whatever the native stack held --
# usually zero, but a stale value once sent the bitset pass past the end of ``node_lowers`` (CUDA
# error 700 in ``ball_pivoting``, after other calls had left the stack dirty). The count is
# therefore chosen on CUDA by ``constructor_type``, which every device builder writes, never by
# ``num_nodes`` alone. The host builder (``bvh.cpp``) writes ``num_nodes`` but not
# ``constructor_type``, so the CPU branch reads the count; the
# top-down SAH / median builder (``bvh.cpp``: every CPU ``wp.Mesh``, and a CUDA one built with
# ``bvh_constructor="sah"``, whose nodes are copied over) builds a prefix, counts it in
# ``num_nodes`` and leaves the rest as uninitialised ``wp_alloc_host`` memory (657 of 1999 nodes
# measured); cuBQL sets both to its node count. Read past the prefix, a garbage parent index sent
# ``flag_overfull_leaf``'s climb into an ``atomic_or`` far outside the bitset, which corrupted the
# CPU heap under ``wp.config.enable_cpu_blocks`` (the only CPU setting that runs the bitset pass).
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
_BVH_NODE_PARENT = "return ((wp::BVH*)bvh_id)->node_parents[node];"
_BVH_NODE_COUNT = """
const wp::BVH& bvh = *(const wp::BVH*)bvh_id;
#if defined(__CUDA_ARCH__)
if (bvh.constructor_type == BVH_CONSTRUCTOR_LBVH)
    return bvh.max_nodes;
#endif
if (bvh.num_nodes <= 0)
    return bvh.max_nodes;
return bvh.num_nodes < bvh.max_nodes ? bvh.num_nodes : bvh.max_nodes;
"""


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


@wp.func_native(_BVH_NODE_PARENT)
def bvh_node_parent(bvh_id: wp.uint64, node: wp.int32) -> wp.int32: ...


@wp.func_native(_BVH_NODE_COUNT)
def bvh_node_count(bvh_id: wp.uint64) -> wp.int32: ...


@wp.func
def node_flagged(flags: wp.array[wp.int32], node: wp.int32) -> wp.bool:
    # Bit ``node`` of a node bitset, 32 nodes to an ``int32`` word.
    return (flags[node >> 5] & (wp.int32(1) << (node & 31))) != 0


@wp.func
def flag_overfull_leaf(bvh: wp.uint64, node: wp.int32, out_flags: wp.array[wp.int32]) -> None:
    # Set ``node`` and each of its ancestors in the node bitset ``out_flags`` when ``node`` is a
    # reachable leaf holding more than ``TILE_WALK_LEAF_MAX`` primitives, the leaves
    # ``wp.tile_bvh_query_aabb`` overruns its result buffer on. A leaf whose parent is a leaf is one
    # the LBVH builder muted below a packed leaf, which no walk reaches. The climb stops at the
    # first node another thread has already flagged, so each ancestor is set about once. Shared by
    # ``mark_overfull_leaves`` (a mesh's BVH) and ``ball_pivoting.mark_overfull_point_leaves`` (a
    # point BVH).
    #
    # ``bvh_node_count`` is the count of nodes the builder initialised, not the ``2n - 1``
    # capacity: a top-down (CPU, or ``"sah"``) tree leaves the nodes past its prefix as garbage.
    # Both callers launch only where blocks run more than one lane (``prefers_tiled_reduction``),
    # the only place the tile walk this guards can overrun.
    if node >= bvh_node_count(bvh) or bvh_node_is_leaf(bvh, node) == 0:
        return
    if bvh_node_index(bvh, node, 1) - bvh_node_index(bvh, node, 0) <= TILE_WALK_LEAF_MAX:
        return
    parent = bvh_node_parent(bvh, node)
    if parent >= 0 and bvh_node_is_leaf(bvh, parent) != 0:
        return
    while node >= 0:
        bit = wp.int32(1) << (node & 31)
        if (wp.atomic_or(out_flags, node >> 5, bit) & bit) != 0:
            return
        node = bvh_node_parent(bvh, node)


@wp.kernel
def mark_overfull_leaves(target_mesh: wp.uint64, out_flags: wp.array[wp.int32]) -> None:
    # ``flag_overfull_leaf`` over the mesh's BVH into the zeroed node bitset ``out_flags``, so
    # ``meets_overfull_leaf`` walks only toward such leaves. ``dim`` is at least the node count;
    # nodes past it return.
    flag_overfull_leaf(wp.mesh_get_bvh(target_mesh), wp.int32(wp.tid()), out_flags)


# Entries in ``meets_overfull_leaf``'s depth-first stack: a pop pushes two children, so it holds at
# most one entry per level plus one, and no internal node sits below depth 31.
_OVERFULL_STACK = 64
_OverfullStack = wp.types.vector(length=_OVERFULL_STACK, dtype=wp.int32)

# Flagged nodes ``meets_overfull_leaf`` visits before it gives up and answers "meets". Where
# overfull leaves are few the walk toward them is short; where they are dense (``lucy``) a query
# that meets none can still visit many, and the cooperative walk it is then sent to costs there
# about what the builtin does.
_OVERFULL_VISITS = 64


@wp.func
def meets_overfull_leaf(
    bvh: wp.uint64, flags: wp.array[wp.int32], lower: wp.vec3, upper: wp.vec3
) -> wp.bool:
    # Whether the box ``[lower, upper]`` may meet a leaf ``mark_overfull_leaves`` flagged, the
    # condition under which ``wp.tile_bvh_query_aabb`` on that box can overrun. A depth-first walk
    # of the flagged nodes only, testing boxes as the builtin does (``aabbs_meet``). Every way it
    # can be wrong is toward "meets", which only sends a safe query to the cooperative walk: a leaf
    # whose box the query meets though none of its primitives' boxes do, the visit budget
    # (``_OVERFULL_VISITS``) and a full stack, which the tree's depth rules out.
    root = bvh_root(bvh)
    if not node_flagged(flags, root):
        return False
    stack = _OverfullStack()
    stack[0] = root
    top = wp.int32(1)
    visits = wp.int32(0)
    while top > 0:
        visits += 1
        if visits > _OVERFULL_VISITS:
            return True
        top -= 1
        node = stack[top]
        if not node_flagged(flags, node):
            continue
        if not aabbs_meet(bvh_node_bound(bvh, node, 0), bvh_node_bound(bvh, node, 1), lower, upper):
            continue
        if bvh_node_is_leaf(bvh, node) != 0:
            return True
        if top + 2 > _OVERFULL_STACK:
            return True
        stack[top] = bvh_node_index(bvh, node, 0)
        stack[top + 1] = bvh_node_index(bvh, node, 1)
        top += 2
    return False


@wp.kernel
def face_to_mesh_distance(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_mesh: wp.uint64,
    overfull: wp.array[wp.int32],
    candidate_cap: wp.int32,
    global_best_sq: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
    counter: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
) -> None:
    # One thread per face of the query mesh: expand its own AABB by the upper bound
    # (``global_best_sq[UPPER_BOUND_SLOT]``, the same buffer's third slot) and test every
    # target face whose AABB it then meets. That bound is what makes the broad phase sound -- the
    # true minimum is at most the bound, so the pair achieving it has AABBs within that
    # distance and cannot be missed.
    #
    # Two prunes stand between a candidate and the fifteen-case leaf test, both inside
    # ``face_pair_distance_sq``'s ``limit``, and both matter because for *well-separated* meshes the
    # bound is roughly the answer, so every face's grown box meets a large part of the other mesh.
    # The first is local and exact: this thread's own best. The second reads a **global** running
    # minimum other threads have published -- which makes the amount of work nondeterministic but
    # not the answer, since it only ever skips pairs that cannot beat a distance already achieved.
    #
    # **``candidate_cap`` is what makes this the first of two passes.** The traversal is wildly
    # unbalanced: the overwhelming majority of query faces have no candidate at all, and a fraction
    # of a percent carry half of the candidate tests. So a thread that is still going after
    # ``candidate_cap`` candidates stops, appends its face to ``overflow``, and lets
    # ``face_to_mesh_distance_tiled`` or ``face_to_mesh_distance_tiled_overfull`` re-walk it with a
    # whole block. Pass a cap of ``INT32_MAX`` to disable the split and settle every face here,
    # which is what the CPU device does -- ``wp.launch_tiled`` runs one lane per block there -- and
    # then ``overfull`` is never read. ``wp.mesh_get_bvh`` (Warp 1.17) hands back
    # the ``wp.Mesh``'s *own* BVH over its faces, so the caller builds no second structure.
    target_bvh = wp.mesh_get_bvh(target_mesh)
    f = wp.int32(wp.tid())
    a0, a1, a2, lower, upper, grown_lower, grown_upper = query_face_broad_phase(
        query_vertices, query_faces, f, global_best_sq[UPPER_BOUND_SLOT]
    )

    best = FLOAT32_INF_CONSTANT
    witness = wp.int32(-1)
    seen = wp.int32(0)
    overflowed = wp.bool(False)
    query = wp.bvh_query_aabb(target_bvh, grown_lower, grown_upper)
    candidate = wp.int32(0)
    while wp.bvh_query_next(query, candidate):
        seen += 1
        if seen > candidate_cap:
            overflowed = wp.bool(True)
            break
        best, witness = update_nearest_face_pair(
            a0,
            a1,
            a2,
            lower,
            upper,
            target_vertices,
            target_faces,
            target_lower,
            target_upper,
            candidate,
            best,
            witness,
            global_best_sq,
        )
    out_distance_sq[f] = best
    out_witness[f] = witness
    if overflowed:
        # The face is *not* settled: whatever it wrote above is a partial answer over the first
        # ``candidate_cap`` candidates, and the tiled pass overwrites both entries. Publishing it
        # anyway is what keeps the global minimum tight while that pass runs.
        #
        # Which tiled pass re-walks it is decided here, by whether its box may meet a leaf
        # ``wp.tile_bvh_query_aabb`` could overrun on: ``overflow`` holds the builtin's list from
        # its front (``counter[0]`` long) and the cooperative walk's from its back (``counter[2]``
        # long), which together never outgrow it.
        if meets_overfull_leaf(target_bvh, overfull, grown_lower, grown_upper):
            overflow[query_faces.shape[0] // 3 - 1 - wp.atomic_add(counter, 2, 1)] = f
        else:
            overflow[wp.atomic_add(counter, 0, 1)] = f


@wp.func
def block_walk_nearest_face_pair(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    lower: wp.vec3,
    upper: wp.vec3,
    grown_lower: wp.vec3,
    grown_upper: wp.vec3,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_bvh: wp.uint64,
    n_target_faces: wp.int32,
    stack: wp.tile_stack(capacity=BLOCK_WALK_STACK, dtype=wp.int32),
    lane: wp.int32,
    global_best_sq: wp.array[wp.float32],
) -> tuple[wp.float32, wp.int32, wp.int32]:
    # The block's cooperative walk of every target face whose box meets ``[grown_lower,
    # grown_upper]``, folded into each lane's ``(best, witness)``; block-collective. Each round pops
    # up to one node per lane; a lane holding an internal node the box meets pushes its two
    # children, and a lane holding a leaf tests its primitives itself -- each against its own box
    # when the leaf holds several, as Warp's walks do, since a one-face leaf's box is the face's.
    # The third value is nonzero on a lane whose push the full stack dropped, in which case the
    # candidate set is incomplete and the caller re-walks the box. ``stack`` arrives empty and is
    # left empty, so one stack serves every straggler a block claims.
    wp.tile_stack_push(stack, bvh_root(target_bvh), lane == 0)
    best = FLOAT32_INF_CONSTANT
    witness = wp.int32(-1)
    dropped = wp.int32(0)
    while wp.tile_stack_count(stack) > 0:
        node, slot = wp.tile_stack_pop(stack)
        branch = wp.bool(False)
        first = wp.int32(-1)
        second = wp.int32(-1)
        if slot >= 0:
            if aabbs_meet(
                bvh_node_bound(target_bvh, node, 0),
                bvh_node_bound(target_bvh, node, 1),
                grown_lower,
                grown_upper,
            ):
                first = bvh_node_index(target_bvh, node, 0)
                second = bvh_node_index(target_bvh, node, 1)
                if bvh_node_is_leaf(target_bvh, node) == 0:
                    branch = wp.bool(True)
                else:
                    single = second - first == 1
                    for position in range(first, second):
                        candidate = bvh_primitive(target_bvh, position)
                        # Range-checked before anything indexed by it is read.
                        if candidate >= 0 and candidate < n_target_faces:
                            if single or aabbs_meet(
                                target_lower[candidate],
                                target_upper[candidate],
                                grown_lower,
                                grown_upper,
                            ):
                                best, witness = update_nearest_face_pair(
                                    a0,
                                    a1,
                                    a2,
                                    lower,
                                    upper,
                                    target_vertices,
                                    target_faces,
                                    target_lower,
                                    target_upper,
                                    candidate,
                                    best,
                                    witness,
                                    global_best_sq,
                                )
        if wp.tile_stack_push(stack, first, branch) < 0 and branch:
            dropped = wp.int32(1)
        if wp.tile_stack_push(stack, second, branch) < 0 and branch:
            dropped = wp.int32(1)
    return best, witness, dropped


@wp.func
def straggler_slab(
    grown_lower: wp.vec3, grown_upper: wp.vec3, lane: wp.int32, lanes: wp.int32
) -> tuple[wp.vec3, wp.vec3]:
    # Lane ``lane``'s share of a straggler's query box: the box cut into ``lanes`` equal slabs
    # across its longest axis. The slabs cover the box, so a target face whose AABB meets the box
    # meets at least one slab, and the union of the lanes' serial walks is the box's own candidate
    # set; a face straddling a cut is tested by both lanes, which only repeats a test. Each cut is
    # padded outward by a relative ``1e-5`` of the axis extent so that adjacent slabs overlap
    # whatever rounding the two inlined copies of a cut get. The outer faces are the box's own.
    extent = grown_upper - grown_lower
    axis = wp.int32(0)
    if extent[1] > extent[axis]:
        axis = wp.int32(1)
    if extent[2] > extent[axis]:
        axis = wp.int32(2)
    span = extent[axis]
    pad = span * wp.float32(1e-5)
    slab_lower = grown_lower
    slab_upper = grown_upper
    if lane > 0:
        slab_lower[axis] = grown_lower[axis] + span * (wp.float32(lane) / wp.float32(lanes)) - pad
    if lane + 1 < lanes:
        slab_upper[axis] = (
            grown_lower[axis] + span * (wp.float32(lane + 1) / wp.float32(lanes)) + pad
        )
    return slab_lower, slab_upper


@wp.func
def publish_straggler(
    best: wp.float32,
    witness: wp.int32,
    f: wp.int32,
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
):
    # Straggler ``f``'s answer over the block's per-lane ``(best, witness)``, kept only where it
    # beats the thread pass's; block-collective. Shared by both tiled passes.
    #
    # The witness must not depend on which lane happened to see it, which is what
    # ``block_argmin``'s second stage is for. When no lane found a candidate every lane still holds
    # ``(inf, -1)``, so it returns -1 and no fixup is needed here.
    block_best, block_witness = block_argmin(best, witness)
    # **``<``, not an overwrite, and that is a correctness fix rather than a tidy-up.** What the
    # grid pass left in ``out_distance_sq[f]`` is a *partial* answer -- the best over its first
    # ``candidate_cap`` candidates -- but it is a real distance between two real triangles, so the
    # smaller of the two is always the better answer and never a wrong one.
    #
    # Overwriting loses it, and loses it in exactly the case that matters.
    # ``face_pair_distance_sq`` skips a candidate whose box gap is ``>=`` its limit, and the limit
    # here is the *running global minimum* -- which, by the time this pass runs, is frequently the
    # answer itself, published by this very face in the grid pass. Its re-walk then prunes every
    # candidate including the pair that achieved it, comes back ``inf``, and overwrites the right
    # answer with it: two close parallel sheets returned ``inf`` on CUDA at every size where every
    # face overflows the cap, while the cpu device, which runs no second pass at all, returned the
    # right distance. This is the identical bound-is-the-answer trap the ``global_best_sq`` seeding
    # in the wrapper documents, one level down: there the fix is a relative bump on the seed, here
    # it is keeping what the first pass already found.
    if block_best < out_distance_sq[f]:
        out_distance_sq[f] = block_best
        out_witness[f] = block_witness


@wp.func
def settle_straggler_face(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_bvh: wp.uint64,
    n_target_faces: wp.int32,
    f: wp.int32,
    global_best_sq: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
):
    # One straggler face ``f`` re-walked by the whole block with ``wp.tile_bvh_query_aabb``, one
    # candidate per lane per step; block-collective, so every lane must call it with the same
    # ``f``. Only for a box ``meets_overfull_leaf`` cleared, where the builtin cannot overrun.
    a0, a1, a2, lower, upper, grown_lower, grown_upper = query_face_broad_phase(
        query_vertices, query_faces, f, global_best_sq[UPPER_BOUND_SLOT]
    )
    best = FLOAT32_INF_CONSTANT
    witness = wp.int32(-1)
    query = wp.tile_bvh_query_aabb(target_bvh, grown_lower, grown_upper)
    while wp.tile_query_valid(query):
        # A lane with no candidate this step gets -1; the tile is block-wide, so it cannot simply
        # leave the loop. Range-checked before anything indexed by it is read.
        candidate = wp.untile(wp.tile_bvh_query_next(query))
        if candidate >= 0 and candidate < n_target_faces:
            best, witness = update_nearest_face_pair(
                a0,
                a1,
                a2,
                lower,
                upper,
                target_vertices,
                target_faces,
                target_lower,
                target_upper,
                candidate,
                best,
                witness,
                global_best_sq,
            )
    publish_straggler(best, witness, f, out_distance_sq, out_witness)


@wp.func
def settle_straggler_face_overfull(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_bvh: wp.uint64,
    n_target_faces: wp.int32,
    stack: wp.tile_stack(capacity=BLOCK_WALK_STACK, dtype=wp.int32),
    f: wp.int32,
    lane: wp.int32,
    global_best_sq: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
):
    # ``settle_straggler_face`` for a box that may meet an overfull leaf: the cooperative walk
    # (``block_walk_nearest_face_pair``), and should its stack drop a node, which the block learns
    # together (``block_max``), each lane also walks its own slab of the box (``straggler_slab``)
    # with the serial ``wp.bvh_query_aabb``, which drops nothing -- the minimum over both walks is
    # then the minimum over the box.
    a0, a1, a2, lower, upper, grown_lower, grown_upper = query_face_broad_phase(
        query_vertices, query_faces, f, global_best_sq[UPPER_BOUND_SLOT]
    )
    best, witness, dropped = block_walk_nearest_face_pair(
        a0,
        a1,
        a2,
        lower,
        upper,
        grown_lower,
        grown_upper,
        target_vertices,
        target_faces,
        target_lower,
        target_upper,
        target_bvh,
        n_target_faces,
        stack,
        lane,
        global_best_sq,
    )
    if block_max(dropped) > 0:
        slab_lower, slab_upper = straggler_slab(grown_lower, grown_upper, lane, wp.block_dim())
        query = wp.bvh_query_aabb(target_bvh, slab_lower, slab_upper)
        candidate = wp.int32(0)
        while wp.bvh_query_next(query, candidate):
            if candidate >= 0 and candidate < n_target_faces:
                best, witness = update_nearest_face_pair(
                    a0,
                    a1,
                    a2,
                    lower,
                    upper,
                    target_vertices,
                    target_faces,
                    target_lower,
                    target_upper,
                    candidate,
                    best,
                    witness,
                    global_best_sq,
                )
    publish_straggler(best, witness, f, out_distance_sq, out_witness)


@wp.func
def claim_straggler(
    counter: wp.array[wp.int32], out_claim: wp.array[wp.int32], list_slot: wp.int32, lane: wp.int32
) -> wp.int32:
    # The next unclaimed position of a straggler list, on every lane, or -1 once none is left:
    # ``counter[list_slot]`` is the list's length, ``out_claim[list_slot + 1]`` (zeroed) its next
    # unclaimed position. Lane 0 claims and ``block_max`` hands the claim to every lane, so it is
    # block-uniform and the walk that follows stays collective.
    claimed = wp.int32(-1)
    if lane == 0:
        claimed = wp.atomic_add(out_claim, list_slot + 1, 1)
    slot = block_max(claimed)
    return wp.where(slot < counter[list_slot], slot, wp.int32(-1))


@wp.kernel(enable_backward=False)
def face_to_mesh_distance_tiled(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_mesh: wp.uint64,
    counter: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    global_best_sq: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
    out_claim: wp.array[wp.int32],
) -> None:
    # **One block per straggler face**, re-walking the query the thread pass gave up on with
    # ``wp.tile_bvh_query_aabb``, which hands one candidate per lane per step. Same candidate set,
    # same ``face_pair_distance_sq`` test; only the walk's *depth* changes, from one thread's
    # thousands of sequential steps to that over the block width. This kernel takes the front list
    # of ``overflow`` (``counter[0]`` long), the stragglers whose box meets no overfull leaf;
    # ``face_to_mesh_distance_tiled_overfull`` takes the rest and differs only in the walk.
    #
    # Each lane keeps its own running best, so a lane cannot prune against its siblings' minima and
    # slightly more candidates reach the leaf test. The answer is unchanged: the minimum over the
    # block is the minimum of the per-lane minima, and the global atomic is still read every step.
    # ``wp.mesh_get_bvh`` (Warp 1.17) hands back the ``wp.Mesh``'s *own* BVH over its faces, so the
    # caller builds no second structure -- see the wrapper for the measured share.
    #
    # **Persistent blocks fetching work** (``claim_straggler``), so the straggler count is never
    # read back to size the launch -- ``counter`` and ``out_claim`` are the same buffer passed
    # twice, read in slot 0 and claimed in slot 1. A dynamic claim keeps the load balance a block
    # per straggler had, where a fixed stride would not (straggler costs vary by orders of
    # magnitude).
    target_bvh = wp.mesh_get_bvh(target_mesh)
    _block, lane = wp.tid()
    n_target_faces = target_faces.shape[0] // 3
    while True:
        slot = claim_straggler(counter, out_claim, 0, lane)
        if slot < 0:
            break
        settle_straggler_face(
            query_vertices,
            query_faces,
            target_vertices,
            target_faces,
            target_lower,
            target_upper,
            target_bvh,
            n_target_faces,
            overflow[slot],
            global_best_sq,
            out_distance_sq,
            out_witness,
        )


@wp.kernel(enable_backward=False)
def face_to_mesh_distance_tiled_overfull(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    target_lower: wp.array[wp.vec3],
    target_upper: wp.array[wp.vec3],
    target_mesh: wp.uint64,
    counter: wp.array[wp.int32],
    overflow: wp.array[wp.int32],
    global_best_sq: wp.array[wp.float32],
    out_distance_sq: wp.array[wp.float32],
    out_witness: wp.array[wp.int32],
    out_claim: wp.array[wp.int32],
) -> None:
    # ``face_to_mesh_distance_tiled`` for the back list of ``overflow`` (``counter[2]`` long,
    # claimed in slot 3), the stragglers whose box may meet a leaf the builtin could overrun on,
    # walked by ``settle_straggler_face_overfull``. One node stack serves every straggler a block
    # claims.
    target_bvh = wp.mesh_get_bvh(target_mesh)
    _block, lane = wp.tid()
    n_target_faces = target_faces.shape[0] // 3
    n_query_faces = query_faces.shape[0] // 3
    stack = wp.tile_stack(capacity=BLOCK_WALK_STACK, dtype=wp.int32)
    while True:
        slot = claim_straggler(counter, out_claim, 2, lane)
        if slot < 0:
            break
        settle_straggler_face_overfull(
            query_vertices,
            query_faces,
            target_vertices,
            target_faces,
            target_lower,
            target_upper,
            target_bvh,
            n_target_faces,
            stack,
            overflow[n_query_faces - 1 - slot],
            lane,
            global_best_sq,
            out_distance_sq,
            out_witness,
        )


@wp.func
def closest_face_or_first(mesh_id: wp.uint64, p: wp.vec3, max_dist: wp.float32) -> wp.int32:
    # The face closest to ``p``, or face 0 on a miss -- the wrapper's documented convention, which
    # also keeps a table read in range. Shared by the two ``normals_at_closest_faces*`` kernels.
    #
    # Only the face index is wanted, so this stops at the query -- no ``mesh_eval_position`` and no
    # distance.
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    return wp.where(query.result, query.face, wp.int32(0))


@wp.kernel
def normals_at_closest_faces(
    mesh_id: wp.uint64,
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
    if item < 0:
        return
    i = ordered_item(order, item)
    out_normals[i] = face_normals[closest_face_or_first(mesh_id, points[i], max_dist)]


@wp.func
def closest_face_normal(
    mesh_id: wp.uint64,
    p: wp.vec3,
    max_dist: wp.float32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
) -> wp.vec3:
    # The normal of ``p``'s closest face (``closest_face_or_first``), formed from its corners by the
    # same ``face_normals_and_area`` the per-face table is built with, so the value is the table's
    # entry. Shared by ``normals_at_closest_faces_computed`` and
    # ``visibility.tangent_sphere_setup``.
    face = closest_face_or_first(mesh_id, p, max_dist)
    normal, _area = kernel_triangles.face_normals_and_area(vertices, faces, face)
    return normal


@wp.kernel
def normals_at_closest_faces_computed(
    mesh_id: wp.uint64,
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
    if item < 0:
        return
    i = ordered_item(order, item)
    out_normals[i] = closest_face_normal(mesh_id, points[i], max_dist, vertices, faces)


@wp.func
def signed_distance_from_query(
    mesh_id: wp.uint64,
    p: wp.vec3,
    result: wp.bool,
    face: wp.int32,
    u: wp.float32,
    v: wp.float32,
    sign: wp.float32,
    max_dist: wp.float32,
) -> wp.float32:
    # Closest-point evaluation and signing shared by both signed-distance kernels: a miss reports
    # the cutoff, a point inside the merge tolerance of the surface stays positive (the sign is not
    # meaningful there), and everything else takes the sign the query returned.
    #
    # The query struct itself cannot be the parameter -- ``mesh_query_point_sign_parity`` and
    # ``mesh_query_point_sign_winding_number`` return different types -- so the fields the tail
    # reads are passed individually. The two *heads* stay separate kernels on purpose: their
    # builtins take different parameters and the winding one carries a precondition its caller
    # chose, which a runtime selector would hide.
    if not result:
        return max_dist
    closest = wp.mesh_eval_position(mesh_id, face, u, v)
    dist = wp.length(p - closest)
    if dist <= TOLERANCE_MERGE_CONSTANT:
        return dist
    return sign * dist


# Warp's ``mesh_query_inside_parity`` (the vote ``mesh_query_point_sign_parity`` casts after its
# closest-point search), returning as soon as the majority is decided. Its directions are the same
# expression over the same ``rand_init(42)`` stream, so every ray it casts is Warp's; the rays it
# skips could not change the vote. Native because the three ``randf`` draws of a direction are one
# C++ expression, whose argument order a Python spelling would not reproduce.
_INSIDE_PARITY_VOTE = """
uint32_t rand_state = wp::rand_init(42);
int vote = 0;
for (int i = 0; i < n_sample; ++i) {
    wp::vec3 dir;
    do {
        dir = wp::vec3(1.f, 1.f, 1.f)
            + wp::vec3(
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale),
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale),
                  wp::randf(rand_state, -perturbation_scale, perturbation_scale)
              );
    } while (wp::length_sq(dir) < 1e-8f);
    if (wp::mesh_query_ray_count_intersections(mesh_id, point, dir) % 2)
        vote++;
    if (vote * 2 >= n_sample)
        return true;
    if ((vote + n_sample - 1 - i) * 2 < n_sample)
        return false;
}
return vote * 2 >= n_sample;
"""


@wp.func_native(_INSIDE_PARITY_VOTE)
def inside_parity_vote(
    mesh_id: wp.uint64, point: wp.vec3, n_sample: wp.int32, perturbation_scale: wp.float32
) -> wp.bool: ...


@wp.func
def signed_distance_parity(
    mesh_id: wp.uint64,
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
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    distance = signed_distance_from_query(
        mesh_id, p, query.result, query.face, query.u, query.v, wp.float32(1.0), max_dist
    )
    if query.result:
        if distance > TOLERANCE_MERGE_CONSTANT:
            if inside_parity_vote(mesh_id, p, n_sample, perturbation_scale):
                return -distance
    return distance


@wp.kernel
def signed_distance_on_mesh(
    mesh_id: wp.uint64,
    points: wp.array[wp.vec3],
    max_dist: wp.float32,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
    order: wp.array[wp.int32],
    lanes: wp.int32,
    out_distance: wp.array[wp.float32],
) -> None:
    item = walk_item(wp.int32(wp.tid()), lanes)
    if item < 0:
        return
    i = ordered_item(order, item)
    out_distance[i] = signed_distance_parity(
        mesh_id, points[i], max_dist, n_sample, perturbation_scale
    )


@wp.kernel
def signed_distance_on_lattice(
    mesh_id: wp.uint64,
    lower: wp.vec3,
    step: wp.vec3,
    max_dist: wp.float32,
    n_sample: wp.int32,
    perturbation_scale: wp.float32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # ``signed_distance_on_mesh`` with each query point formed in the thread from its lattice node,
    # by the ``lattice_position`` that ``voxels.lattice_points`` stores, so no position buffer is
    # materialised and the value is the stored node's.
    i, j, k = wp.tid()
    out_distance[i, j, k] = signed_distance_parity(
        mesh_id, lattice_position(lower, step, i, j, k), max_dist, n_sample, perturbation_scale
    )


@wp.func
def signed_distance_winding(
    mesh_id: wp.uint64,
    p: wp.vec3,
    max_dist: wp.float32,
    accuracy: wp.float32,
    winding_threshold: wp.float32,
) -> wp.float32:
    # Only the sign differs from ``signed_distance_parity``; the closest-point and tolerance-band
    # handling is the shared ``signed_distance_from_query``. ``mesh_id`` MUST come from a
    # ``wp.Mesh`` built with ``support_winding_number=True`` -- otherwise this builtin silently
    # falls back to ray parity (warp/native/mesh.h:1348).
    query = wp.mesh_query_point_sign_winding_number(
        mesh_id, p, max_dist, accuracy, winding_threshold
    )
    return signed_distance_from_query(
        mesh_id, p, query.result, query.face, query.u, query.v, query.sign, max_dist
    )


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


@wp.kernel
def signed_distance_on_lattice_winding(
    mesh_id: wp.uint64,
    lower: wp.vec3,
    step: wp.vec3,
    max_dist: wp.float32,
    accuracy: wp.float32,
    winding_threshold: wp.float32,
    out_distance: wp.array3d[wp.float32],
) -> None:
    # ``signed_distance_on_lattice`` with the winding head.
    i, j, k = wp.tid()
    out_distance[i, j, k] = signed_distance_winding(
        mesh_id, lattice_position(lower, step, i, j, k), max_dist, accuracy, winding_threshold
    )


# Barycentric weight at or below which a closest point is taken to lie on the face's edge or
# corner rather than inside it. ``wp.mesh_query_point_no_sign`` reports a closest point in an
# edge or corner region with the other weights exactly zero, except that a point on the edge
# opposite corner 0 can carry an ulp of weight there (``1 - v - w`` in ``float32``); 1e-6 is well
# above that and harmless below it: a point inside a face this near an edge or corner has its
# offset along the face normal, which every pseudonormal containing that face's normal signs the
# same way unless the surface folds back on itself there.
PSEUDONORMAL_FEATURE_WEIGHT = wp.float32(1.0e-6)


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
    zero0 = weights[0] <= PSEUDONORMAL_FEATURE_WEIGHT
    zero1 = weights[1] <= PSEUDONORMAL_FEATURE_WEIGHT
    zero2 = weights[2] <= PSEUDONORMAL_FEATURE_WEIGHT
    n_zero = wp.where(zero0, 1, 0) + wp.where(zero1, 1, 0) + wp.where(zero2, 1, 0)
    if n_zero == 0:
        return wp.normalize(
            triangle_area_vector(
                wp.mesh_get_point(mesh_id, corner),
                wp.mesh_get_point(mesh_id, corner + 1),
                wp.mesh_get_point(mesh_id, corner + 2),
            )
        )
    # The feature's two corners of ``face``: the edge's ends, or the vertex twice.
    first = wp.int32(0)
    second = wp.int32(0)
    if n_zero >= 2:
        first = wp.where(zero0, wp.where(zero1, 2, 1), 0)
        second = first
    else:
        missing = wp.where(zero0, 0, wp.where(zero1, 1, 2))
        first = (missing + 1) % 3
        second = (missing + 2) % 3
    point_a = wp.mesh_get_point(mesh_id, corner + first)
    point_b = wp.mesh_get_point(mesh_id, corner + second)
    is_vertex = first == second
    normal = wp.vec3(0.0, 0.0, 0.0)
    query = wp.mesh_query_aabb(mesh_id, wp.min(point_a, point_b), wp.max(point_a, point_b))
    other = wp.int32(0)
    while wp.mesh_query_next(query, other):
        base = other * 3
        q0 = wp.mesh_get_point(mesh_id, base)
        q1 = wp.mesh_get_point(mesh_id, base + 1)
        q2 = wp.mesh_get_point(mesh_id, base + 2)
        a0 = vec3_equal(q0, point_a)
        a1 = vec3_equal(q1, point_a)
        a2 = vec3_equal(q2, point_a)
        has_b = vec3_equal(q0, point_b) or vec3_equal(q1, point_b) or vec3_equal(q2, point_b)
        if (a0 or a1 or a2) and has_b:
            unit = wp.normalize(triangle_area_vector(q0, q1, q2))
            weight = wp.float32(1.0)
            if is_vertex:
                # The face's angle at the shared vertex, between its two edges leaving it.
                at = wp.where(a0, q0, wp.where(a1, q1, q2))
                ahead = wp.where(a0, q1, wp.where(a1, q2, q0))
                behind = wp.where(a0, q2, wp.where(a1, q0, q1))
                weight = vector_angle(ahead - at, behind - at)
            normal = normal + weight * unit
    return normal


@wp.kernel
def signed_distance_on_mesh_pseudonormal(
    mesh_id: wp.uint64,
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
    if item < 0:
        return
    i = ordered_item(order, item)
    p = points[i]
    query = wp.mesh_query_point_no_sign(mesh_id, p, max_dist)
    distance = signed_distance_from_query(
        mesh_id, p, query.result, query.face, query.u, query.v, wp.float32(1.0), max_dist
    )
    if query.result:
        if distance > TOLERANCE_MERGE_CONSTANT:
            closest = wp.mesh_eval_position(mesh_id, query.face, query.u, query.v)
            weights = wp.vec3(query.u, query.v, wp.float32(1.0) - query.u - query.v)
            normal = closest_feature_pseudonormal(mesh_id, query.face, weights)
            if wp.dot(p - closest, normal) < wp.float32(0.0):
                distance = -distance
    out_distance[i] = distance


def signed_distance_lattice_kernel(sign_mode: str) -> tuple[wp.Kernel, list[object]]:
    """
    Return the lattice kernel of ``sign_mode`` and the sampling parameters it takes.

    ``signed_distance_on_mesh``'s defaults (``n_sample = 5``, ``perturbation_scale = 0.1`` for
    parity; ``accuracy = 2``, ``winding_threshold = 0.5`` for winding), so a lattice field equals
    that function at the stored nodes. Shared by ``proximity.signed_distance_grid`` and
    ``levelset.signed_distance_level_set``'s dense field.
    """
    if sign_mode == "winding":
        return signed_distance_on_lattice_winding, [wp.float32(2.0), wp.float32(0.5)]
    return signed_distance_on_lattice, [wp.int32(5), wp.float32(0.1)]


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
#   queries is 1.04-1.08x and not done. **The faces are in Hilbert order** (``winding_face_keys``):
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
WINDING_TREE_FROM_PAIRS_CUDA = 1 << 28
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
def winding_face_keys(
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
    query = wp.mesh_query_point_no_sign(mesh_id, lift_vec2(p, wp.float32(0.0)), search_radius)
    if not query.result:
        return

    face = query.face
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
    out_contains[tid] = inside_parity_vote(mesh_id, p, n_sample, perturbation_scale)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (WINDING_TREE_BLOCK_DIM,))


_declare_block_dims()
