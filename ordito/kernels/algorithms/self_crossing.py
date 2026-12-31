"""
The pairs of a mesh's own faces that may cross, found by a warp of faces at a time (CUDA).

A face's box meets those of the dozen faces around it, so a self-intersection test that asks a tree
for each face's box finds every pair twice and, on a clean mesh, almost nothing but neighbours
sharing a corner. Here the 32 faces a warp holds are adjacent in the order of the tree
``_common.linear_tree`` builds, and walk it together: a node is read once for all of them and opened
if any one's box meets it, and a face a leaf holds is read once and tested by every lane. Two things
keep the walk short:

- **a pair is met once.** A lane passes over the subtrees that end before its own face. A node's row
  keeps where its right child starts, so its left child ends just before that and its right child
  where the node does: the walk carries the end along.
- **most pairs are settled in ``float32``.** Two triangles are apart when some direction separates
  their projections by more than the projections' rounding, whatever the direction, so a rounded
  one serves: the two normals and, for faces nearly coplanar, the edges' normals within each plane.
  Two faces that meet at one corner touch there whatever the direction: they are apart when a plane
  through the corner parts the rest of them (``predicates.FANS_APART``). Two that share an edge
  cannot cross and are dropped.

What is left, pairs that cross or nearly touch, goes to a list, which ``float64`` decides a thread a
pair (``kernels/intersection.decide_crossing_pairs``).
"""

import warp as wp

from ordito.kernels.algorithms.packed_tree import WALK_DEPTH
from ordito.kernels.predicates import FANS_APART

wp.set_module_options({"enable_backward": False})

# The launch's width, Warp's default: its blocks must hold whole warps.
CANDIDATES_BLOCK_DIM = 256

# A projection ``c . (x - p)`` of a corner on a ``float32`` axis: the difference is within a
# rounding (2**-24) of itself and the dot product adds three, so four roundings of ``|c| . |x - p|``
# bound its error, and the two sides of a comparison twice that. Twelve leaves a margin, and the
# floor covers products that underflow.
_CANDIDATES = (
    WALK_DEPTH
    + """
#if defined(__CUDA_ARCH__)
"""
    + FANS_APART
    + """
const auto load = [](const wp::vec4* at) { return __ldg((const float4*)at); };
const auto bits = [](float x) { return wp::cast<int, float>(x); };
const int nodes = tree.shape[0] - 3 * n;
const wp::vec4* const rows = tree.data + nodes;
const int lane = threadIdx.x & 31;
const bool mine = i < n;
const wp::vec4* const own = rows + 3 * (mine ? i : 0);
const float4 own0 = load(own), own1 = load(own + 1), own2 = load(own + 2);
const wp::vec3 p0(own0.x, own0.y, own0.z), p1(own1.x, own1.y, own1.z), p2(own2.x, own2.y, own2.z);
const wp::vec3 lower = wp::min(p0, wp::min(p1, p2)), upper = wp::max(p0, wp::max(p1, p2));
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
int stack[TREE_DEPTH], stack_last[TREE_DEPTH];
int held = 0, node = bits(load(tree.data).x), last = n - 1;
while (true) {
    if (node >= 0) {
        const wp::vec4* const row = tree.data + 4 * node;
        const float4 a = load(row), b = load(row + 1), z = load(row + 2), child = load(row + 3);
        const bool meets_a = mine & (bits(child.z) - 1 > i) & (lower[0] <= a.y) & (upper[0] >= a.x)
            & (lower[1] <= a.w) & (upper[1] >= a.z) & (lower[2] <= z.y) & (upper[2] >= z.x);
        const bool meets_b = mine & (last > i) & (lower[0] <= b.y) & (upper[0] >= b.x)
            & (lower[1] <= b.w) & (upper[1] >= b.z) & (lower[2] <= z.w) & (upper[2] >= z.z);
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
            bool open = mine & (slot > i) & (lower[0] <= hi[0]) & (upper[0] >= lo[0])
                & (lower[1] <= hi[1]) & (upper[1] >= lo[1]) & (lower[2] <= hi[2])
                & (upper[2] >= lo[2]);
            // How many corners the two share, by position, and which.
            int shared = 0, of_own = 0, of_other = 0;
            if (open) {
                const bool m00 = same(p0, q0), m01 = same(p0, q1), m02 = same(p0, q2);
                const bool m10 = same(p1, q0), m11 = same(p1, q1), m12 = same(p1, q2);
                const bool m20 = same(p2, q0), m21 = same(p2, q1), m22 = same(p2, q2);
                shared = m00 + m01 + m02 + m10 + m11 + m12 + m20 + m21 + m22;
                of_own = (m10 | m11 | m12) ? 1 : (m20 | m21 | m22) ? 2 : 0;
                of_other = (m01 | m11 | m21) ? 1 : (m02 | m12 | m22) ? 2 : 0;
                if (shared == 1) {
                    const wp::vec3 apex = pick(of_own, p0, p1, p2);
                    open = !fans_apart(
                        pick(of_own, p1, p2, p0) - apex, pick(of_own, p2, p0, p1) - apex,
                        pick(of_other, q1, q2, q0) - apex, pick(of_other, q2, q0, q1) - apex
                    );
                } else if (shared > 1)
                    open = false;
            }
            if (open && shared == 0) {
                const wp::vec3 r0 = q0 - p0, r1 = q1 - p0, r2 = q2 - p0;
                const wp::vec3 reach = wp::max(peak(e1, e2), wp::max(peak(r0, r1), wp::abs(r2)));
                const auto parts = [&](const wp::vec3& axis) {
                    const float s1 = wp::dot(axis, e1), s2 = wp::dot(axis, e2);
                    const float t0 = wp::dot(axis, r0), t1 = wp::dot(axis, r1);
                    const float t2 = wp::dot(axis, r2);
                    const float slack
                        = 12.0f * 5.9604645e-8f * wp::dot(wp::abs(axis), reach) + 1e-36f;
                    return fminf(t0, fminf(t1, t2)) - fmaxf(0.0f, fmaxf(s1, s2)) > slack
                        || fminf(0.0f, fminf(s1, s2)) - fmaxf(t0, fmaxf(t1, t2)) > slack;
                };
                const wp::vec3 f1 = q1 - q0, f2 = q2 - q0;
                const wp::vec3 other = wp::cross(f1, f2);
                open = !(parts(normal) || parts(other) || parts(wp::cross(normal, e1))
                         || parts(wp::cross(normal, e2)) || parts(wp::cross(normal, e2 - e1))
                         || parts(wp::cross(other, f1)) || parts(wp::cross(other, f2))
                         || parts(wp::cross(other, f2 - f1)));
            }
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
                    out_pairs.data[at_pair] = wp::vec2i(bits(own0.w), bits(a.w));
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


@wp.func_native(_CANDIDATES)
def walk_self_crossings(
    tree: wp.array[wp.vec4],
    n: wp.int32,
    i: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None: ...


@wp.kernel
def self_crossing_candidates(
    tree: wp.array[wp.vec4],
    n_faces: wp.int32,
    out_pairs: wp.array[wp.vec2i],
    out_count: wp.array[wp.int64],
) -> None:
    # A lane a face in the tree's order, whole blocks: a lane past the last face walks along, since
    # every step is a vote of the warp's 32 lanes. ``out_count`` is the pairs found, which may be
    # more than ``out_pairs`` holds; the excess is not written.
    walk_self_crossings(tree, n_faces, wp.int32(wp.tid()), out_pairs, out_count)
