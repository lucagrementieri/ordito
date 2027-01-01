"""
The pairs of faces that may cross, of a mesh with itself or of two meshes.

On CUDA a warp of faces walks the tree ``_common.linear_tree`` builds together: a node is read once
for all of them and opened if any one's box meets it, and a face a leaf holds is read once and
tested by every lane. Most pairs are then settled in ``float32`` where they are met: two triangles
are apart when some direction separates their projections by more than the projections' rounding,
whatever the direction, so a rounded one serves: the two normals and, for faces nearly coplanar, the
edges' normals within each plane.

A mesh is walked against itself by its own faces in the tree's order, where the 32 faces a warp
holds are adjacent, and two things more keep it short, as a face's box meets those of the dozen
faces around it and on a clean mesh almost nothing else:

- **a pair is met once.** A lane passes over the subtrees that end before its own face. A node's row
  keeps where its right child starts, so its left child ends just before that and its right child
  where the node does: the walk carries the end along.
- **neighbours are parted too.** Two faces that meet at one corner touch there whatever the
  direction: they are apart when a plane through the corner parts the rest of them
  (``predicates.FANS_APART``). Two that share an edge cannot cross and are dropped.

Two meshes that share a corner touch there and do not cross, so such a pair is dropped. The faces
that walk the other mesh's tree take their own order: a scrambled scan costs the walk 1.1x of a
sorted one, and a sort more than that.

What is left, pairs that cross or nearly touch, goes to a list, which ``float64`` decides a thread a
pair (``kernels/intersection``). The CPU walks Warp's tree, a face at a time, by the same tests.
"""

import warp as wp

from ordito.kernels.algorithms.packed_tree import WALK_DEPTH
from ordito.kernels.predicates import FANS_APART
from ordito.kernels.triangles import face_vertices, triangle_aabb

wp.set_module_options({"enable_backward": False})

# The launch's width, Warp's default: its blocks must hold whole warps.
CANDIDATES_BLOCK_DIM = 256

# ``may_cross(q0, q1, q2)``: whether a triangle whose box meets ``(p0, p1, p2)``'s may cross it, as
# far as ``float32`` can tell. A projection ``c . (x - p)`` of a corner on a ``float32`` axis: the
# difference is within a rounding (2**-24) of itself and the dot product adds three, so four
# roundings of ``|c| . |x - p|`` bound its error, and the two sides of a comparison twice that.
# Twelve leaves a margin, and the floor covers products that underflow.
_MAY_CROSS = (
    FANS_APART
    + """
const wp::vec3 e1 = p1 - p0, e2 = p2 - p0;
const wp::vec3 normal = wp::cross(e1, e2);
const auto same = [](const wp::vec3& a, const wp::vec3& b) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
};
const auto peak = [](const wp::vec3& a, const wp::vec3& b) {
    return wp::max(wp::abs(a), wp::abs(b));
};
const auto pick = [](int k, const wp::vec3& x, const wp::vec3& y, const wp::vec3& z) {
    return wp::vec3(k == 0 ? x[0] : k == 1 ? y[0] : z[0], k == 0 ? x[1] : k == 1 ? y[1] : z[1],
                    k == 0 ? x[2] : k == 1 ? y[2] : z[2]);
};
const auto may_cross = [&](const wp::vec3& q0, const wp::vec3& q1, const wp::vec3& q2) {
    // How many corners the two share, by position, and which.
    const bool m00 = same(p0, q0), m01 = same(p0, q1), m02 = same(p0, q2);
    const bool m10 = same(p1, q0), m11 = same(p1, q1), m12 = same(p1, q2);
    const bool m20 = same(p2, q0), m21 = same(p2, q1), m22 = same(p2, q2);
    const int shared = m00 + m01 + m02 + m10 + m11 + m12 + m20 + m21 + m22;
    if (shared == 1 && one_mesh) {
        const int of_own = (m10 | m11 | m12) ? 1 : (m20 | m21 | m22) ? 2 : 0;
        const int of_other = (m01 | m11 | m21) ? 1 : (m02 | m12 | m22) ? 2 : 0;
        const wp::vec3 apex = pick(of_own, p0, p1, p2);
        return !fans_apart(
            pick(of_own, p1, p2, p0) - apex, pick(of_own, p2, p0, p1) - apex,
            pick(of_other, q1, q2, q0) - apex, pick(of_other, q2, q0, q1) - apex
        );
    }
    if (shared > 0)
        return false;
    const wp::vec3 r0 = q0 - p0, r1 = q1 - p0, r2 = q2 - p0;
    const wp::vec3 reach = wp::max(peak(e1, e2), wp::max(peak(r0, r1), wp::abs(r2)));
    const auto parts = [&](const wp::vec3& axis) {
        const float s1 = wp::dot(axis, e1), s2 = wp::dot(axis, e2);
        const float t0 = wp::dot(axis, r0), t1 = wp::dot(axis, r1), t2 = wp::dot(axis, r2);
        const float slack = 12.0f * 5.9604645e-8f * wp::dot(wp::abs(axis), reach) + 1e-36f;
        return wp::min(t0, wp::min(t1, t2)) - wp::max(0.0f, wp::max(s1, s2)) > slack
            || wp::min(0.0f, wp::min(s1, s2)) - wp::max(t0, wp::max(t1, t2)) > slack;
    };
    const wp::vec3 f1 = q1 - q0, f2 = q2 - q0;
    const wp::vec3 other = wp::cross(f1, f2);
    return !(parts(normal) || parts(other) || parts(wp::cross(normal, e1))
             || parts(wp::cross(normal, e2)) || parts(wp::cross(normal, e2 - e1))
             || parts(wp::cross(other, f1)) || parts(wp::cross(other, f2))
             || parts(wp::cross(other, f2 - f1)));
};
"""
)

# The face lane ``i`` walks for, ``mine`` where it has one: the tree's ``i``-th, or the other
# mesh's.
_OWN_IN_TREE = """
constexpr bool one_mesh = true;
const wp::vec4* const own = rows + 3 * (mine ? i : 0);
const float4 own0 = load(own), own1 = load(own + 1), own2 = load(own + 2);
const int face = bits(own0.w);
const wp::vec3 p0(own0.x, own0.y, own0.z), p1(own1.x, own1.y, own1.z), p2(own2.x, own2.y, own2.z);
"""
_OWN_IN_MESH = """
constexpr bool one_mesh = false;
const int face = mine ? i : 0;
const wp::vec3i corner = *(const wp::vec3i*)(faces.data + 3 * face);
const wp::vec3 p0 = vertices.data[corner[0]], p1 = vertices.data[corner[1]];
const wp::vec3 p2 = vertices.data[corner[2]];
"""

_WALK_HEAD = (
    WALK_DEPTH
    + """
#if defined(__CUDA_ARCH__)
const auto load = [](const wp::vec4* at) { return __ldg((const float4*)at); };
const auto bits = [](float x) { return wp::cast<int, float>(x); };
const int nodes = tree.shape[0] - 3 * n;
const wp::vec4* const rows = tree.data + nodes;
const int lane = threadIdx.x & 31;
const bool mine = i < stop;
"""
)
_WALK = (
    _MAY_CROSS
    + """
const wp::vec3 lower = wp::min(p0, wp::min(p1, p2)), upper = wp::max(p0, wp::max(p1, p2));
int stack[TREE_DEPTH], stack_last[TREE_DEPTH];
int held = 0, node = bits(load(tree.data).x), last = n - 1;
while (true) {
    if (node >= 0) {
        const wp::vec4* const row = tree.data + 4 * node;
        const float4 a = load(row), b = load(row + 1), z = load(row + 2), child = load(row + 3);
        const bool meets_a = mine & (!one_mesh | (bits(child.z) - 1 > i))
            & (lower[0] <= a.y) & (upper[0] >= a.x) & (lower[1] <= a.w) & (upper[1] >= a.z)
            & (lower[2] <= z.y) & (upper[2] >= z.x);
        const bool meets_b = mine & (!one_mesh | (last > i))
            & (lower[0] <= b.y) & (upper[0] >= b.x) & (lower[1] <= b.w) & (upper[1] >= b.z)
            & (lower[2] <= z.w) & (upper[2] >= z.z);
        const bool into_a = __any_sync(~0u, meets_a), into_b = __any_sync(~0u, meets_b);
        if (into_a) {
            if (into_b) {
                stack[held] = bits(child.y);
                stack_last[held++] = last;
            }
            last = bits(child.z) - 1;
            node = bits(child.x);
            continue;
        }
        if (into_b) {
            node = bits(child.y);
            continue;
        }
    } else {
        for (int slot = (~node - nodes) / 3;; ++slot) {
            const wp::vec4* const at = rows + 3 * slot;
            const float4 a = load(at), b = load(at + 1), c = load(at + 2);
            const wp::vec3 q0(a.x, a.y, a.z), q1(b.x, b.y, b.z), q2(c.x, c.y, c.z);
            const wp::vec3 lo = wp::min(q0, wp::min(q1, q2)), hi = wp::max(q0, wp::max(q1, q2));
            bool open = mine & (!one_mesh | (slot > i)) & (lower[0] <= hi[0]) & (upper[0] >= lo[0])
                & (lower[1] <= hi[1]) & (upper[1] >= lo[1]) & (lower[2] <= hi[2])
                & (upper[2] >= lo[2]);
            if (open)
                open = may_cross(q0, q1, q2);
            const unsigned found = __ballot_sync(~0u, open);
            if (found) {
                const int first = __ffs(found) - 1;
                long long at_pair = 0;
                if (lane == first)
                    at_pair = (long long)atomicAdd(
                        (unsigned long long*)out_count.data, (unsigned long long)__popc(found)
                    );
                at_pair = __shfl_sync(~0u, at_pair, first) + __popc(found & ((1u << lane) - 1u));
                if (open && at_pair < out_pairs.shape[0])
                    out_pairs.data[at_pair] = wp::vec2i(face, bits(a.w));
            }
            if (bits(b.w) != 0)
                break;
        }
    }
    if (held == 0)
        return;
    node = stack[--held];
    last = stack_last[held];
}
#endif
"""
)


@wp.func_native(_WALK_HEAD + _OWN_IN_TREE + _WALK)
def walk_self_crossings(
    tree: wp.array[wp.vec4],
    n: wp.int32,
    i: wp.int32,
    stop: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None: ...


@wp.func_native(_WALK_HEAD + _OWN_IN_MESH + _WALK)
def walk_mesh_crossings(
    tree: wp.array[wp.vec4],
    n: wp.int32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    i: wp.int32,
    stop: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None: ...


@wp.kernel
def self_crossing_candidates(
    tree: wp.array[wp.vec4],
    n_faces: wp.int32,
    start: wp.int32,
    stop: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None:
    # A lane for each of the tree's faces ``start`` to ``stop``, whole blocks: a lane past the last
    # walks along, since every step is a vote of the warp's 32 lanes. ``out_count`` is the pairs
    # found, which may be more than ``out_pairs`` holds; the excess is not written.
    walk_self_crossings(tree, n_faces, start + wp.int32(wp.tid()), stop, out_pairs, out_count)


@wp.kernel
def mesh_crossing_candidates(
    tree: wp.array[wp.vec4],
    n_faces: wp.int32,
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    start: wp.int32,
    stop: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None:
    # ``self_crossing_candidates`` for the faces of another mesh than the tree's, each pair theirs
    # first.
    walk_mesh_crossings(
        tree, n_faces, vertices, faces, start + wp.int32(wp.tid()), stop, out_pairs, out_count
    )


@wp.func_native(_MAY_CROSS + "return may_cross(q0, q1, q2);")
def faces_may_cross(
    p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, q0: wp.vec3, q1: wp.vec3, q2: wp.vec3, one_mesh: wp.bool
) -> wp.bool: ...


@wp.kernel
def crossing_candidates_serial(
    mesh: wp.uint64,
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    one_mesh: wp.bool,
    start: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None:
    # The CPU's form of both, over the target's ``wp.Mesh``. With ``one_mesh`` the two meshes are
    # the same, and each pair comes once.
    f = start + wp.int32(wp.tid())
    p0, p1, p2 = face_vertices(vertices, faces, f)
    lower, upper = triangle_aabb(p0, p1, p2)
    query = wp.mesh_query_aabb(mesh, lower, upper)
    t = wp.int32(0)
    while wp.mesh_query_next(query, t):
        if one_mesh and t <= f:
            continue
        q0, q1, q2 = face_vertices(target_vertices, target_faces, t)
        if faces_may_cross(p0, p1, p2, q0, q1, q2, one_mesh):
            slot = wp.atomic_add(out_count, 0, wp.int64(1))
            if slot < wp.int64(out_pairs.shape[0]):
                out_pairs[wp.int32(slot)] = wp.vec2i(f, t)
