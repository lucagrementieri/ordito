"""
A mesh's BVH laid out for tracing many rays (CUDA).

``wp.mesh_query_ray`` reads a node's box and its children's indices from two arrays, the boxes of
both children from four more places, and a leaf's faces through three levels of indirection
(primitive, corner, position): some twenty dependent loads a step of a walk whose time is its
loads. ``build_packed_tree`` rewrites the tree a ``wp.Mesh`` already holds, whichever builder made
it, in one launch:

- **a node** is four ``wp.vec4`` holding both children's boxes and references (Aila & Laine 2009),
  so a step reads 64 consecutive bytes and descends into the nearer child without loading it;
- **a leaf's faces** are three ``wp.vec4`` each, consecutive in the leaf's order, the first
  carrying the face's index in its fourth component and the second a flag on the leaf's last face.

``packed_tree_hits`` and ``packed_tree_nearest`` walk it. The box test is padded and the triangle
test is Warp's (``wp::intersect_ray_tri_woop``, watertight), its shear formed once a ray, so the
answers are ``wp.mesh_query_ray_anyhit``'s and ``wp.mesh_query_ray``'s: no distance differed over 64
rays from every vertex of ``sphere_small``, ``bunny``, ``sphere_med``, ``dragon`` and 2 M vertices
of ``lucy``, in and out, on LBVH, SAH and cuBQL trees. Only the face named where two are hit at one
distance can.

Walks alone, against Warp's over the same default tree (2026-12-28): any hit 0.57-0.65x outward and
0.40-0.53x inward, nearest 0.54-0.66x and 0.37-0.48x. The build is 0.06 ms up to 82 k faces,
0.17 ms at 0.87 M, 3.5 ms at 28 M. On the CPU the same walk is at 0.91-1.09x of Warp's, so the
wrappers keep Warp's there; the snippets still run on it, which is what the tests hold them to.

A better tree still helps, by less: over a cuBQL tree this walk takes 0.94-0.98x of its time over
the default one up to a million faces, where Warp's takes 0.6-0.8x.
"""

import warp as wp

from ordito.kernels.array import declare_block_dims

wp.set_module_options({"enable_backward": False})

# ``wp.vec4`` rows a node and a face take.
NODE_ROWS = 4
FACE_ROWS = 3

# ``rebuild_treelets``' subtrees and the leaves it cuts them into, in faces. Trace time of 64 rays a
# vertex (any hit / nearest, ms) and the rebuild's own: ``lucy`` 1080 / 960 without, 794 / 717 at 16
# faces and leaves of 4 (12 ms), 771 / 699 at 32 and 4 (23 ms), 742 / 681 at 32 and 3 (26 ms), 761 /
# 692 at 48 and 4; ``dragon`` 21.6 / 21.5, 19.7 / 19.5 (0.6 ms), 18.5 / 18.0 (1.0 ms), 18.1 / 17.9
# (1.1 ms), 16.9 / 17.1. Single-face leaves lose everywhere.
TREELET_FACES = 32
TREELET_LEAF = 3
# Its launch: threads taking treelets off the list until it is empty, so none waits on a neighbour's
# long one. 128 lanes a block was the best of 64, 128 and 256.
TREELET_THREADS = 1 << 16
TREELET_BLOCK = 128

# What both build snippets read. The boxes are grown by an ulp and by 1e-9 of the mesh's extent: a
# ray running along a face of a box it starts on (a direction with a zero, from a vertex) otherwise
# leaves that slab at distance zero, short of what the box holds.
_BUILD_HEAD = """
const wp::Mesh& mesh = *(const wp::Mesh*)mesh_id;
const wp::BVH& bvh = mesh.bvh;
const auto lower_of = [&](int k) { return wp::bvh_load_node(bvh.node_lowers, k); };
const auto upper_of = [&](int k) { return wp::bvh_load_node(bvh.node_uppers, k); };
const auto bits = [](int k) { return wp::cast<float, int>(k); };
const int root = *bvh.root;
const wp::BVHPackedNodeHalf root_lower = lower_of(root), root_upper = upper_of(root);
const float margin = 1.0e-9f
    * wp::max(root_upper.x - root_lower.x,
              wp::max(root_upper.y - root_lower.y, root_upper.z - root_lower.z));
const auto below = [&](float x) { return x - (wp::abs(x) * 1.2e-7f + margin); };
const auto above = [&](float x) { return x + (wp::abs(x) * 1.2e-7f + margin); };
const auto write_face = [&](int slot, int face, bool last) {
    const float tags[3] = { bits(face), bits(last), 0.0f };
    for (int c = 0; c < 3; ++c) {
        const wp::vec3 p = mesh.points.data[mesh.indices.data[3 * face + c]];
        out_faces.data[3 * slot + c] = wp::vec4(p[0], p[1], p[2], tags[c]);
    }
};
"""

# Node ``i`` of ``mesh_id``'s tree, if it is one a walk opens: its row, and the faces of the
# children that are leaves. A node's row is
#
#     (a.lower.x, a.upper.x, a.lower.y, a.upper.y)
#     (b.lower.x, b.upper.x, b.lower.y, b.upper.y)
#     (a.lower.z, a.upper.z, b.lower.z, b.upper.z)
#     (a's reference, b's reference, -, -)
#
# a reference being a node's row, or ``~first`` for the leaf whose faces start at ``first``. Row 0
# holds the root's reference: no node is numbered 0, since a node takes the first primitive of its
# right child's range, which no other node of a tree over consecutive ranges shares. cuBQL's
# breadth-first layout has no such ranges but keeps siblings side by side from slot 2 on (slot 1 is
# never written), so there a node takes half its left child's index. Either way ``n_faces`` rows
# hold the tree.
#
# With ``treelet_faces`` positive, a subtree of so many faces or fewer (more than one) is not
# written but listed in ``treelets`` as ``(first, count)``, its root's row being ``first + 1``;
# ``rebuild_treelet`` writes it, in the ``count - 1`` rows its own nodes would have taken. A cuBQL
# tree is copied whole: it is already built by surface area.
_BUILD = (
    _BUILD_HEAD
    + """
#if defined(__CUDA_ARCH__)
const bool linear = bvh.constructor_type == BVH_CONSTRUCTOR_LBVH;
#else
const bool linear = false;  // the host builds top-down whatever it was asked for
#endif
const bool paired
    = bvh.constructor_type == BVH_CONSTRUCTOR_CUBQL && !root_lower.b && (int)root_lower.i == 2;
const int small = paired ? 0 : treelet_faces;
const auto first_of = [&](int k) {
    wp::BVHPackedNodeHalf node = lower_of(k);
    while (!node.b)
        node = lower_of((int)node.i);
    return (int)node.i;
};
const auto count_of = [&](int k) {
    const int first = first_of(k);
    while (!lower_of(k).b)
        k = (int)upper_of(k).i;
    return (int)upper_of(k).i - first;
};
const auto row_of = [&](int k) {
    return paired ? (int)lower_of(k).i / 2 : first_of((int)upper_of(k).i);
};
// A child's reference, having written its faces if it stays a leaf or listed it if it is small.
const auto refer = [&](int k) {
    if (small > 0) {
        const int first = first_of(k), count = count_of(k);
        if (count > 1 && count <= small) {
            treelets.data[wp::atomic_add(treelet_counts, 0, 1)] = wp::vec2i(first, count);
            return first + 1;
        }
    }
    if (!lower_of(k).b)
        return row_of(k);
    const int first = lower_of(k).i, end = upper_of(k).i;
    for (int slot = first; slot < end; ++slot)
        write_face(slot, bvh.primitive_indices[slot], slot + 1 == end);
    return ~first;
};
if (i == 0)
    out_nodes.data[0] = wp::vec4(bits(refer(root)), 0.0f, 0.0f, 0.0f);
// A linear tree fills every node and leaves ``num_nodes`` unset; a top-down one fills a prefix.
const int count = linear ? bvh.max_nodes : wp::min(bvh.num_nodes, bvh.max_nodes);
if (i >= count || (paired && i == 1))
    return;
const wp::BVHPackedNodeHalf lower = lower_of(i);
if (lower.b || (small > 0 && count_of(i) <= small))
    return;
const int a = (int)lower.i, b = (int)upper_of(i).i;
const wp::BVHPackedNodeHalf a0 = lower_of(a), a1 = upper_of(a), b0 = lower_of(b), b1 = upper_of(b);
wp::vec4* row = out_nodes.data + 4 * row_of(i);
row[0] = wp::vec4(below(a0.x), above(a1.x), below(a0.y), above(a1.y));
row[1] = wp::vec4(below(b0.x), above(b1.x), below(b0.y), above(b1.y));
row[2] = wp::vec4(below(a0.z), above(a1.z), below(b0.z), above(b1.z));
row[3] = wp::vec4(bits(refer(a)), bits(refer(b)), 0.0f, 0.0f);
"""
)


@wp.func_native(_BUILD)
def write_packed_tree_node(
    mesh_id: wp.uint64,
    i: wp.int32,
    treelet_faces: wp.int32,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_nodes: wp.array[wp.vec4],
    out_faces: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_packed_tree(
    mesh_id: wp.uint64,
    treelet_faces: wp.int32,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_nodes: wp.array[wp.vec4],
    out_faces: wp.array[wp.vec4],
) -> None:
    # The mesh's tree in the layout above, a thread a node of Warp's (``2 * n_faces`` at most, one
    # more than a binary tree has for cuBQL's unused slot).
    write_packed_tree_node(
        mesh_id, wp.int32(wp.tid()), treelet_faces, treelets, treelet_counts, out_nodes, out_faces
    )


# The subtree over the ``count`` faces from ``first`` of the tree's order, built again from the top
# by the surface area heuristic: every split of the faces along each axis by their boxes' centres is
# priced as (area times faces) summed over the two sides, the cheapest taken, down to leaves of
# ``TREELET_LEAF``. The faces are sorted along the three axes once and each split parts the three
# orders stably. A split at every size is worth its node here, so there is no early stop. The
# subtree's nodes lie in preorder from row ``first + 1``, a node's near its parent's; its faces are
# permuted among their own slots.
_REBUILD = (
    (
        _BUILD_HEAD
        + """
float box[TREELET][6];
uint8_t order[3][TREELET], spare[TREELET];
bool before[TREELET];
for (int s = 0; s < count; ++s) {
    const int* corner = mesh.indices.data + 3 * bvh.primitive_indices[first + s];
    const wp::vec3 p = mesh.points.data[corner[0]];
    const wp::vec3 q = mesh.points.data[corner[1]];
    const wp::vec3 r = mesh.points.data[corner[2]];
    for (int x = 0; x < 3; ++x) {
        box[s][x] = wp::min(p[x], wp::min(q[x], r[x]));
        box[s][3 + x] = wp::max(p[x], wp::max(q[x], r[x]));
    }
}
for (int x = 0; x < 3; ++x) {
    const auto key = [&](int s) { return box[s][x] + box[s][3 + x]; };
    for (int s = 0; s < count; ++s) {
        int t = s;
        for (; t > 0 && key(order[x][t - 1]) > key(s); --t)
            order[x][t] = order[x][t - 1];
        order[x][t] = (uint8_t)s;
    }
}
const auto clear = [](float* b) {
    for (int x = 0; x < 3; ++x) {
        b[x] = FLT_MAX;
        b[3 + x] = -FLT_MAX;
    }
};
const auto grow = [](float* b, const float* other) {
    for (int x = 0; x < 3; ++x) {
        b[x] = wp::min(b[x], other[x]);
        b[3 + x] = wp::max(b[3 + x], other[3 + x]);
    }
};
const auto area = [](const float* b) {
    const float x = b[3] - b[0], y = b[4] - b[1], z = b[5] - b[2];
    return x * y + y * z + z * x;
};
float after[TREELET];  // the area of the faces from a slot on
uint8_t held_lo[TREELET], held_hi[TREELET], held_row[TREELET];
int held = 0, lo = 0, hi = count, at = 1;
while (true) {
    float best = FLT_MAX;
    int axis = 0, middle = (lo + hi) / 2;
    for (int x = 0; x < 3; ++x) {
        float b[6];
        clear(b);
        for (int s = hi - 1; s > lo; --s) {
            grow(b, box[order[x][s]]);
            after[s] = area(b);
        }
        clear(b);
        for (int s = lo + 1; s < hi; ++s) {
            grow(b, box[order[x][s - 1]]);
            const float cost = area(b) * (s - lo) + after[s] * (hi - s);
            if (cost < best) {
                best = cost;
                axis = x;
                middle = s;
            }
        }
    }
    for (int s = lo; s < hi; ++s)
        before[order[axis][s]] = s < middle;
    for (int x = 0; x < 3; ++x) {
        int kept = lo, moved = 0;
        for (int s = lo; s < hi; ++s) {
            const uint8_t face = order[x][s];
            if (before[face])
                order[x][kept++] = face;
            else
                spare[moved++] = face;
        }
        for (int s = 0; s < moved; ++s)
            order[x][kept + s] = spare[s];
    }
    const int bound[3] = { lo, middle, hi };
    const int child_at[2] = { at + 1, at + middle - lo };
    float child[2][6];
    int ref[2];
    for (int c = 0; c < 2; ++c) {
        clear(child[c]);
        for (int s = bound[c]; s < bound[c + 1]; ++s)
            grow(child[c], box[order[0][s]]);
        const bool leaf = bound[c + 1] - bound[c] <= LEAF;
        ref[c] = leaf ? ~(first + bound[c]) : first + child_at[c];
        for (int s = bound[c]; leaf && s < bound[c + 1]; ++s)
            write_face(
                first + s, bvh.primitive_indices[first + order[0][s]], s + 1 == bound[c + 1]
            );
    }
    const float *a = child[0], *b = child[1];
    wp::vec4* row = out_nodes.data + 4 * (first + at);
    row[0] = wp::vec4(below(a[0]), above(a[3]), below(a[1]), above(a[4]));
    row[1] = wp::vec4(below(b[0]), above(b[3]), below(b[1]), above(b[4]));
    row[2] = wp::vec4(below(a[2]), above(a[5]), below(b[2]), above(b[5]));
    row[3] = wp::vec4(bits(ref[0]), bits(ref[1]), 0.0f, 0.0f);
    if (ref[0] >= 0 && ref[1] >= 0) {
        held_lo[held] = (uint8_t)middle;
        held_hi[held] = (uint8_t)hi;
        held_row[held++] = (uint8_t)child_at[1];
    }
    if (ref[0] >= 0) {
        hi = middle;
        at = child_at[0];
    } else if (ref[1] >= 0) {
        lo = middle;
        at = child_at[1];
    } else {
        if (held == 0)
            return;
        --held;
        lo = held_lo[held];
        hi = held_hi[held];
        at = held_row[held];
    }
}
"""
    )
    .replace("TREELET]", f"{TREELET_FACES}]")
    .replace("LEAF", str(TREELET_LEAF))
)


@wp.func_native(_REBUILD)
def rebuild_treelet(
    mesh_id: wp.uint64,
    first: wp.int32,
    count: wp.int32,
    out_nodes: wp.array[wp.vec4],
    out_faces: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def rebuild_treelets(
    mesh_id: wp.uint64,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_nodes: wp.array[wp.vec4],
    out_faces: wp.array[wp.vec4],
) -> None:
    # Every treelet ``build_packed_tree`` listed (``treelet_counts[0]`` of them), a thread taking
    # the next off the list (``[1]``) until none is left. Each writes only its own rows, so the
    # order they are taken in shows nowhere.
    total = treelet_counts[0]
    taken = wp.atomic_add(treelet_counts, 1, 1)
    while taken < total:
        treelet = treelets[taken]
        rebuild_treelet(mesh_id, treelet[0], treelet[1], out_nodes, out_faces)
        taken = wp.atomic_add(treelet_counts, 1, 1)


# The walk, ``{found}`` saying what a hit nearer than ``best`` does and ``{result}`` what the end
# of the walk returns. A component of the direction under 1e-20 is taken as 1e-20: the slabs' margin
# then puts their ends 1e11 extents away. A ray that is not finite hits nothing (its slab tests
# would open every box).
_WALK = """
#if defined(__CUDA_ARCH__)
const auto load = [](const wp::vec4* at) {{ return __ldg((const float4*)at); }};
#else
struct Row {{ float x, y, z, w; }};
const auto load = [](const wp::vec4* at) {{ return *(const Row*)at; }};
#endif
const auto reference = [](float x) {{ return wp::cast<int, float>(x); }};
const auto lesser = [](float a, float b) {{ return a < b ? a : b; }};
const auto greater = [](float a, float b) {{ return a > b ? a : b; }};
const auto reciprocal = [](float d) {{ return 1.0f / (wp::abs(d) < 1.0e-20f ? 1.0e-20f : d); }};
const auto axis = [](int k, float x, float y, float z) {{ return k == 0 ? x : k == 1 ? y : z; }};
float best = max_t;
{start}
if (!wp::isfinite(wp::dot(direction, direction)) || !wp::isfinite(wp::dot(origin, origin)))
    return {result};
const float ox = origin[0], oy = origin[1], oz = origin[2];
const float rx = reciprocal(direction[0]);
const float ry = reciprocal(direction[1]);
const float rz = reciprocal(direction[2]);
const int kz = wp::max_dim(direction);
int kx = kz == 2 ? 0 : kz + 1;
int ky = kx == 2 ? 0 : kx + 1;
if (direction[kz] < 0.0f) {{
    const int k = kx;
    kx = ky;
    ky = k;
}}
const float sx = direction[kx] / direction[kz];
const float sy = direction[ky] / direction[kz];
const float sz = 1.0f / direction[kz];
int stack[BVH_QUERY_STACK_SIZE];
int held = 0;
int node = reference(load(nodes.data).x);
while (true) {{
    while (node >= 0) {{
        const wp::vec4* at = nodes.data + 4 * node;
        const auto a = load(at), b = load(at + 1), z = load(at + 2), child = load(at + 3);
        const float ax0 = (a.x - ox) * rx, ax1 = (a.y - ox) * rx;
        const float ay0 = (a.z - oy) * ry, ay1 = (a.w - oy) * ry;
        const float az0 = (z.x - oz) * rz, az1 = (z.y - oz) * rz;
        const float bx0 = (b.x - ox) * rx, bx1 = (b.y - ox) * rx;
        const float by0 = (b.z - oy) * ry, by1 = (b.w - oy) * ry;
        const float bz0 = (z.z - oz) * rz, bz1 = (z.w - oz) * rz;
        const float a_in = greater(
            greater(lesser(ax0, ax1), lesser(ay0, ay1)), greater(lesser(az0, az1), 0.0f)
        );
        const float b_in = greater(
            greater(lesser(bx0, bx1), lesser(by0, by1)), greater(lesser(bz0, bz1), 0.0f)
        );
        const float a_out = lesser(
            lesser(greater(ax0, ax1), greater(ay0, ay1)), lesser(greater(az0, az1), best)
        );
        const float b_out = lesser(
            lesser(greater(bx0, bx1), greater(by0, by1)), lesser(greater(bz0, bz1), best)
        );
        // Past the slabs' own rounding.
        const bool into_a = a_in <= a_out * 1.0000004f, into_b = b_in <= b_out * 1.0000004f;
        const int left = reference(child.x), right = reference(child.y);
        if (into_a && into_b) {{
            const bool near = a_in <= b_in;
            stack[held++] = near ? right : left;
            node = near ? left : right;
        }} else if (into_a) {{
            node = left;
        }} else if (into_b) {{
            node = right;
        }} else {{
            if (held == 0)
                return {result};
            node = stack[--held];
        }}
    }}
    // ``wp::intersect_ray_tri_woop`` for each of the leaf's faces.
    for (const wp::vec4* at = faces.data + 3 * (~node);; at += 3) {{
        const auto a = load(at), b = load(at + 1), c = load(at + 2);
        const float ax = a.x - ox, ay = a.y - oy, az = a.z - oz;
        const float bx = b.x - ox, by = b.y - oy, bz = b.z - oz;
        const float cx = c.x - ox, cy = c.y - oy, cz = c.z - oz;
        const float a_k = axis(kz, ax, ay, az);
        const float b_k = axis(kz, bx, by, bz);
        const float c_k = axis(kz, cx, cy, cz);
        const float Ax = axis(kx, ax, ay, az) - sx * a_k, Ay = axis(ky, ax, ay, az) - sy * a_k;
        const float Bx = axis(kx, bx, by, bz) - sx * b_k, By = axis(ky, bx, by, bz) - sy * b_k;
        const float Cx = axis(kx, cx, cy, cz) - sx * c_k, Cy = axis(ky, cx, cy, cz) - sy * c_k;
        float U = wp::diff_product(Cx, By, Cy, Bx);
        float V = wp::diff_product(Ax, Cy, Ay, Cx);
        float W = wp::diff_product(Bx, Ay, By, Ax);
        if (U == 0.0f || V == 0.0f || W == 0.0f) {{
            U = (float)((double)Cx * (double)By - (double)Cy * (double)Bx);
            V = (float)((double)Ax * (double)Cy - (double)Ay * (double)Cx);
            W = (float)((double)Bx * (double)Ay - (double)By * (double)Ax);
        }}
        const float det = U + V + W;
        const bool outside
            = (U < 0.0f || V < 0.0f || W < 0.0f) && (U > 0.0f || V > 0.0f || W > 0.0f);
        if (!outside && det != 0.0f) {{
            const float rcp_det = 1.0f / det;
            const float t = (U * (sz * a_k) + V * (sz * b_k) + W * (sz * c_k)) * rcp_det;
            if (t < best && t >= 0.0f) {{
                {found}
            }}
        }}
        if (reference(b.w) != 0)
            break;
    }}
    if (held == 0)
        return {result};
    node = stack[--held];
}}
"""


# Whether the ray hits a face nearer than ``max_t``: ``wp.mesh_query_ray_anyhit``.
@wp.func_native(_WALK.format(start="", found="return true;", result="false"))
def packed_tree_hits(
    nodes: wp.array[wp.vec4],
    faces: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.bool: ...


# The nearest hit of ``wp.mesh_query_ray``: ``(t, u, v, face)``, ``t`` negative when there is none
# and the face's index as the bits of the last component (``packed_tree_face``).
@wp.func_native(
    _WALK.format(
        start="wp::vec4 hit(-1.0f, 0.0f, 0.0f, 0.0f);",
        found="best = t; hit = wp::vec4(t, U * rcp_det, V * rcp_det, a.w);",
        result="hit",
    )
)
def packed_tree_nearest(
    nodes: wp.array[wp.vec4],
    faces: wp.array[wp.vec4],
    origin: wp.vec3,
    direction: wp.vec3,
    max_t: wp.float32,
) -> wp.vec4: ...


@wp.func
def packed_tree_face(hit: wp.vec4) -> wp.int32:
    return wp.cast(hit[3], wp.int32)


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TREELET_BLOCK,))


_declare_block_dims()
