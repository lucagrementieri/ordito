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
  carrying the face's index in its fourth component, the second a flag on the leaf's last face and
  the third one on the slivers a closest-point query passes over.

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

from ordito.kernels.array import CURVE_MORTON, declare_block_dims, morton_frame, point_curve_code
from ordito.kernels.predicates import triangle_aabb
from ordito.kernels.triangles import face_vertices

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

# What every build writes alike: a face's three rows at ``at``, and in row 0, beside the root's
# reference, where the mesh's positions and indices are (``searched_corner``).
_STORE = """
const auto bits = [](int k) { return wp::cast<float, int>(k); };
const auto store_face = [&](wp::vec4* at, const wp::vec3* p, int face, bool last) {
    const wp::vec3 ab = p[1] - p[0], ac = p[2] - p[0], bc = p[2] - p[1];
    const bool sliver
        = wp::length(wp::cross(ab, ac)) / (wp::dot(ab, ab) + wp::dot(ac, ac) + wp::dot(bc, bc))
        < 1.0e-6f;
    const float tags[3] = { bits(face), bits(last), bits(sliver) };
    for (int c = 0; c < 3; ++c)
        at[c] = wp::vec4(p[c][0], p[c][1], p[c][2], tags[c]);
};
const auto keep_mesh = [](wp::vec4* tree, const wp::vec3* points, const int* indices) {
    uint64_t* const at = (uint64_t*)(tree + 1);
    at[0] = (uint64_t)points;
    at[1] = (uint64_t)indices;
};
"""

# What both snippets that copy a ``wp.Mesh``'s tree read. ``padded`` boxes, a ray's, are grown by an
# ulp and by 1e-9 of the mesh's extent: a ray running along a face of a box it starts on (a
# direction with a zero, from a vertex) otherwise leaves that slab at distance zero, short of what
# the box holds. A closest-point walk takes the boxes as they are, whose distances decide the order
# it meets equally near faces in.
_BUILD_HEAD = (
    _STORE
    + """
const wp::Mesh& mesh = *(const wp::Mesh*)mesh_id;
const wp::BVH& bvh = mesh.bvh;
const auto lower_of = [&](int k) { return wp::bvh_load_node(bvh.node_lowers, k); };
const auto upper_of = [&](int k) { return wp::bvh_load_node(bvh.node_uppers, k); };
const int faces_at = 4 * mesh.num_tris;
const int root = *bvh.root;
const wp::BVHPackedNodeHalf root_lower = lower_of(root), root_upper = upper_of(root);
const float margin = 1.0e-9f
    * wp::max(root_upper.x - root_lower.x,
              wp::max(root_upper.y - root_lower.y, root_upper.z - root_lower.z));
const auto below = [&](float x) { return padded ? x - (wp::abs(x) * 1.2e-7f + margin) : x; };
const auto above = [&](float x) { return padded ? x + (wp::abs(x) * 1.2e-7f + margin) : x; };
const auto write_face = [&](int slot, int face, bool last) {
    wp::vec3 p[3];
    for (int c = 0; c < 3; ++c)
        p[c] = mesh.points.data[mesh.indices.data[3 * face + c]];
    store_face(out_tree.data + faces_at + 3 * slot, p, face, last);
};
"""
)

# Node ``i`` of ``mesh_id``'s tree, if it is one a walk opens: its row, and the faces of the
# children that are leaves. A node's row is
#
#     (a.lower.x, a.upper.x, a.lower.y, a.upper.y)
#     (b.lower.x, b.upper.x, b.lower.y, b.upper.y)
#     (a.lower.z, a.upper.z, b.lower.z, b.upper.z)
#     (a's reference, b's reference, -, -)
#
# a reference being a node's row, or ``~at`` for the leaf whose faces start at the buffer's element
# ``at``: the faces follow the node rows. Row 0 holds the root's reference: no node is numbered 0,
# since a node takes the first primitive of its right child's range, which no other node of a tree
# over consecutive ranges shares. cuBQL's breadth-first layout has no such ranges but keeps siblings
# side by side from slot 2 on (slot 1 is never written), so there a node takes half its left child's
# index. Either way ``n_faces`` rows hold the tree.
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
    return ~(faces_at + 3 * first);
};
if (i == 0) {
    out_tree.data[0] = wp::vec4(bits(refer(root)), 0.0f, 0.0f, 0.0f);
    keep_mesh(out_tree.data, mesh.points.data, mesh.indices.data);
}
// A linear tree fills every node and leaves ``num_nodes`` unset; a top-down one fills a prefix.
const int count = linear ? bvh.max_nodes : wp::min(bvh.num_nodes, bvh.max_nodes);
if (i >= count || (paired && i == 1))
    return;
const wp::BVHPackedNodeHalf lower = lower_of(i);
if (lower.b || (small > 0 && count_of(i) <= small))
    return;
const int a = (int)lower.i, b = (int)upper_of(i).i;
const wp::BVHPackedNodeHalf a0 = lower_of(a), a1 = upper_of(a), b0 = lower_of(b), b1 = upper_of(b);
wp::vec4* row = out_tree.data + 4 * row_of(i);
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
    padded: wp.bool,
    treelet_faces: wp.int32,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_packed_tree(
    mesh_id: wp.uint64,
    padded: wp.bool,
    treelet_faces: wp.int32,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # The mesh's tree in the layout above, a thread a node of Warp's (``2 * n_faces`` at most, one
    # more than a binary tree has for cuBQL's unused slot).
    write_packed_tree_node(
        mesh_id, wp.int32(wp.tid()), padded, treelet_faces, treelets, treelet_counts, out_tree
    )


# The tree over a mesh's faces with no ``wp.Mesh`` built (CUDA): Karras' linear BVH, over the Morton
# codes of the faces' box centres, in one bottom-up pass (Apetrei 2014) that writes the layout
# above. The parent of a range is the split beside it whose two codes differ in the lower bit, and
# splits between equal codes are told apart by their positions; a node's row being its right child's
# first face, a range knows its parent's row, writes its half of it and leaves its other end in
# ``ends`` (zeroed), and the second child to arrive climbs on with the box of both. The last face of
# a leaf is marked by the thread that makes a node over it.
#
# 2026-12-29, RTX 5090, a ``wp.Mesh`` built and copied / this: 5 k faces 0.19 / 0.12 ms, 82 k 0.23 /
# 0.16, 0.87 M 0.81 / 0.34, 1.1 M 1.05 / 0.41, 28 M 30.7 / 6.8. Closest-point walks over it, against
# the copied tree: 0.96-1.02x to a million faces, 0.75-0.85x on ``lucy``, whose equal codes Warp's
# builder orders poorly. Hilbert codes were 0.96-1.04x; face centroids in place of box centres
# 1.02-1.10x; leaves of 1, 2, 3 and 6 faces 1.23, 1.07, 1.06 and 1.0x of 4's.
LINEAR_LEAF = 4

_LINEAR = (
    _STORE
    + """
#if defined(__CUDA_ARCH__)
const int n = faces.shape[0] / 3;
wp::vec4* const tree = out_tree.data;
wp::vec4* const rows = tree + 4 * n;
const int face = order.data[i];
wp::vec3 p[3];
for (int c = 0; c < 3; ++c)
    p[c] = vertices.data[faces.data[3 * face + c]];
store_face(rows + 3 * i, p, face, false);
if (i == 0)
    keep_mesh(tree, vertices.data, faces.data);
const auto close_leaf = [&](int last) { ((int*)(rows + 3 * last + 1))[3] = 1; };
// How high positions ``k`` and ``k + 1`` part; past either end, higher than any.
const auto parting = [&](int k) -> uint64_t {
    if (k < 0 || k >= n - 1)
        return ~uint64_t(0);
    const uint32_t apart = keys.data[k] ^ keys.data[k + 1];
    return apart != 0 ? uint64_t(apart) << 32 : uint64_t(uint32_t(k ^ (k + 1)));
};
wp::vec3 lower = wp::min(p[0], wp::min(p[1], p[2])), upper = wp::max(p[0], wp::max(p[1], p[2]));
int first = i, last = i, row = -1;
uint64_t before = parting(i - 1), after = parting(i);
while (true) {
    const bool leaf = last - first < LEAF;
    const int reference = leaf ? ~(4 * n + 3 * first) : row;
    if (first == 0 && last == n - 1) {
        if (leaf)
            close_leaf(last);
        tree[0] = wp::vec4(bits(reference), 0.0f, 0.0f, 0.0f);
        return;
    }
    const bool left = after < before;
    row = left ? last + 1 : first;
    float4* const node = (float4*)(tree + 4 * row);
    node[left ? 0 : 1] = make_float4(lower[0], upper[0], lower[1], upper[1]);
    ((float2*)(node + 2))[left ? 0 : 1] = make_float2(lower[2], upper[2]);
    ((int*)(node + 3))[left ? 0 : 1] = reference;
    __threadfence();
    const int other = atomicExch(ends.data + row, (left ? first : last) + 1) - 1;
    if (other < 0)
        return;
    __threadfence();
    (left ? last : first) = other;
    if (last - first >= LEAF) {
        if (row - first <= LEAF)
            close_leaf(row - 1);
        if (last - row < LEAF)
            close_leaf(last);
    }
    const float4 xy = __ldcg(node + (left ? 1 : 0)), z = __ldcg(node + 2);
    lower = wp::min(lower, wp::vec3(xy.x, xy.z, left ? z.z : z.x));
    upper = wp::max(upper, wp::vec3(xy.y, xy.w, left ? z.w : z.y));
    if (left)
        after = parting(last);
    else
        before = parting(first - 1);
}
#endif
"""
).replace("LEAF", str(LINEAR_LEAF))


@wp.func_native(_LINEAR)
def climb_linear_tree(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    i: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def linear_tree_keys(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    corners: wp.array[wp.float32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # dim == n_faces: the Morton code of each face's box centre over the vertices' box
    # (``_common.vertices_box``) and the face, into the radix sort's double-width buffers.
    f = wp.int32(wp.tid())
    lower, inv_extent = morton_frame(corners)
    a, b, c = face_vertices(vertices, faces, f)
    face_lower, face_upper = triangle_aabb(a, b, c)
    out_keys[f] = point_curve_code(
        wp.float32(0.5) * (face_lower + face_upper), lower, inv_extent, CURVE_MORTON
    )
    out_order[f] = f


@wp.kernel
def build_linear_tree(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # dim == n_faces, ``keys`` sorted with ``order``.
    climb_linear_tree(vertices, faces, keys, order, wp.int32(wp.tid()), ends, out_tree)


# A corner's position and a point of a face, of the mesh a closest-point walk just searched: the one
# ``tree`` was made of, whose arrays must still be alive, or ``mesh_id`` where ``tree`` is ``None``.
# So a kernel handed a tree reads no ``wp.Mesh``, and its caller may have none.
_SEARCHED = """
const wp::vec3* points;
const int* indices;
if (tree.data) {
    const uint64_t* const at = (const uint64_t*)(tree.data + 1);
    points = (const wp::vec3*)at[0];
    indices = (const int*)at[1];
} else {
    const wp::Mesh& mesh = *(const wp::Mesh*)mesh_id;
    points = mesh.points.data;
    indices = mesh.indices.data;
}
"""


@wp.func_native(_SEARCHED + "return points[indices[corner]];")
def searched_corner(mesh_id: wp.uint64, tree: wp.array[wp.vec4], corner: wp.int32) -> wp.vec3: ...


@wp.func_native(
    _SEARCHED
    + """
const wp::vec3 p = points[indices[3 * face]];
const wp::vec3 q = points[indices[3 * face + 1]];
const wp::vec3 r = points[indices[3 * face + 2]];
return p * u + q * v + r * (1.0f - u - v);
"""
)
def searched_position(
    mesh_id: wp.uint64, tree: wp.array[wp.vec4], face: wp.int32, u: wp.float32, v: wp.float32
) -> wp.vec3: ...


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
        ref[c] = leaf ? ~(faces_at + 3 * (first + bound[c])) : first + child_at[c];
        for (int s = bound[c]; leaf && s < bound[c + 1]; ++s)
            write_face(
                first + s, bvh.primitive_indices[first + order[0][s]], s + 1 == bound[c + 1]
            );
    }
    const float *a = child[0], *b = child[1];
    wp::vec4* row = out_tree.data + 4 * (first + at);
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
    padded: wp.bool,
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def rebuild_treelets(
    mesh_id: wp.uint64,
    padded: wp.bool,
    treelets: wp.array[wp.vec2i],
    treelet_counts: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # Every treelet ``build_packed_tree`` listed (``treelet_counts[0]`` of them), a thread taking
    # the next off the list (``[1]``) until none is left. Each writes only its own rows, so the
    # order they are taken in shows nowhere.
    total = treelet_counts[0]
    taken = wp.atomic_add(treelet_counts, 1, 1)
    while taken < total:
        treelet = treelets[taken]
        rebuild_treelet(mesh_id, treelet[0], treelet[1], padded, out_tree)
        taken = wp.atomic_add(treelet_counts, 1, 1)


# The most nodes a walk holds: a level of the tree can leave it one. Warp's builders stop at 32, a
# linear tree at the 30 bits of its codes and those of its faces' positions.
WALK_DEPTH = "\nconstexpr int TREE_DEPTH = 64;"

# The walk, ``{found}`` saying what a hit nearer than ``best`` does and ``{result}`` what the end
# of the walk returns. A component of the direction under 1e-20 is taken as 1e-20: the slabs' margin
# then puts their ends 1e11 extents away. A ray that is not finite hits nothing (its slab tests
# would open every box).
_WALK = (
    WALK_DEPTH
    + """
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
int stack[TREE_DEPTH];
int held = 0;
int node = reference(load(tree.data).x);
while (true) {{
    while (node >= 0) {{
        const wp::vec4* at = tree.data + 4 * node;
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
    for (const wp::vec4* at = tree.data + ~node;; at += 3) {{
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
)


# Whether the ray hits a face nearer than ``max_t``: ``wp.mesh_query_ray_anyhit``.
@wp.func_native(_WALK.format(start="", found="return true;", result="false"))
def packed_tree_hits(
    tree: wp.array[wp.vec4], origin: wp.vec3, direction: wp.vec3, max_t: wp.float32
) -> wp.bool: ...


# How many faces the ray crosses, however far: ``wp.mesh_query_ray_count_intersections``. A body for
# a snippet that casts several rays; its ``max_t`` is infinite.
RAY_CROSSINGS = _WALK.format(start="int crossings = 0;", found="++crossings;", result="crossings")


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
    tree: wp.array[wp.vec4], origin: wp.vec3, direction: wp.vec3, max_t: wp.float32
) -> wp.vec4: ...


@wp.func
def packed_tree_face(hit: wp.vec4) -> wp.int32:
    return wp.cast(hit[3], wp.int32)


# The nearest face to ``p`` within ``max_dist``, exclusive: ``wp.mesh_query_point_no_sign``'s, down
# to the face named among several equally near. The children are visited in its order (the right one
# first where both are as near), kept and dropped by its comparisons, and slivers passed over by its
# test. ``(distance squared, v, w, face)``, the first negative when there is none, the face as
# ``packed_tree_face`` reads it, and Warp's ``u`` being ``1 - v - w``. A point that is not finite is
# near nothing.
#
# A step knows both children's distances, so a node is loaded once, and only if it is still near
# enough when its turn comes.
#
# **Shared walks.** The longest walk of a launch is tens of times the common one (26 412 nodes
# against 3 008 at the 99.9th percentile of queries uniform in ``sphere_med``'s box, those at its
# centre seeing every face as near), and a launch lasts as long as it. So on CUDA a warp down to
# ``SHARE_LANES`` walking lanes, asked every ``SHARE_ROUND`` leaves, takes the walks left one at a
# time, all together: the subtrees on that query's stack are dealt out, each lane walks its own, and
# after every node the lanes pool the distance reached and those with nothing left take the subtree
# of another's that waits longest. A lane with no query of its own helps by asking for a point that
# is not finite.
#
# A subtree carries its place in the order the serial walk would reach it in (its rank on the stack,
# then a bit a level, 0 for the child visited first), and of two faces as near the one in the
# earlier place is kept, so the answer is the serial walk's still. Boxes are kept a rounding past
# the limit for that: the serial walk reaches the first of two equal faces before it has the second
# to prune by.
#
# 2026-12-28, RTX 5090, ``closest_point_on_mesh`` over a mesh already built, against Warp's walk, at
# 500, 2 000, 10 000, 64 k and 256 k queries. Uniform in the box: ``sphere_small`` 0.36, 0.24, 0.21,
# 0.19, 0.55x, ``bunny`` 0.26, 0.20, 0.26, 0.39, 0.54x, ``sphere_med`` 0.18, 0.14, 0.16, 0.17,
# 0.39x, ``dragon`` 0.27, 0.35, 0.32, 0.43, 0.56x, ``lucy`` 0.55, 0.41, 0.41, 0.54, 0.25x. A
# hundredth of the extent off the surface: 0.63-1.1x up to 10 000 and 0.65-0.86x past it on the
# first four, ``lucy`` 1.13, 1.73, 1.02, 0.86, 0.52x (the layout itself is 3.5 ms there). Not
# shared, the same walk is at 0.6-1.3x (box); from a million queries near the surface it is 6-13 %
# ahead of the shared one, and at 1 M in ``lucy``'s box the shared one 0.46x of it.
#
# Pooling after 2, 4 and 8 nodes is 1.0-1.2x, 1.05-1.3x and 1.1-1.6x of after each; sharing from 4
# lanes up to 1.9x, from 16 up to 1.17x; rounds of 4, 8 and 16 leaves within 1.0-1.2x of each other.
# The loop's form counts too: with one pop after the leaf (``_CLOSEST_ALONE``) the tangent spheres
# of ``sphere_med`` take 0.7x, and those of ``lucy`` 0.8x, of a pop wherever a walk needs one.
SHARE_ROUND = 16
SHARE_LANES = 8

_TREE_READS = (
    WALK_DEPTH
    + """
#if defined(__CUDA_ARCH__)
const auto load = [](const wp::vec4* at) { return __ldg((const float4*)at); };
const auto greater = [](float a, float b) { return fmaxf(a, b); };
#else
struct Row { float x, y, z, w; };
const auto load = [](const wp::vec4* at) { return *(const Row*)at; };
const auto greater = [](float a, float b) { return a > b ? a : b; };
#endif
const auto reference = [](float x) { return wp::cast<int, float>(x); };
const auto outside = [&](float lower, float upper, float x) {
    return greater(greater(lower - x, x - upper), 0.0f);
};
constexpr int DONE = (int)0x80000000;  // neither a node nor a leaf
struct Children {
    float a_sq, b_sq;
    int a, b;
};
const auto children_of = [&](int node, const wp::vec3& q) {
    const wp::vec4* at = tree.data + 4 * node;
    const auto a = load(at), b = load(at + 1), z = load(at + 2), child = load(at + 3);
    const float ax = outside(a.x, a.y, q[0]), ay = outside(a.z, a.w, q[1]);
    const float bx = outside(b.x, b.y, q[0]), by = outside(b.z, b.w, q[1]);
    const float az = outside(z.x, z.y, q[2]), bz = outside(z.z, z.w, q[2]);
    return Children { ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz,
                      reference(child.x), reference(child.y) };
};
// Hands each face of a leaf to ``take(distance_sq, v, w, face)``.
const auto test_leaf = [&](int leaf, const wp::vec3& q, auto take) {
    for (const wp::vec4* at = tree.data + ~leaf;; at += 3) {
        const auto a = load(at), b = load(at + 1), c = load(at + 2);
        if (reference(c.w) == 0) {
            const wp::vec3 q0(a.x, a.y, a.z), q1(b.x, b.y, b.z), q2(c.x, c.y, c.z);
            const wp::vec2 weights = wp::closest_point_to_triangle(q0, q1, q2, q);
            const float u = weights[0], v = weights[1], w = 1.0f - u - v;
            take(wp::length_sq(u * q0 + v * q1 + w * q2 - q), v, w, a.w);
        }
        if (reference(b.w) != 0)
            return;
    }
};
"""
)

_CLOSEST_HEAD = (
    _TREE_READS
    + """
float best = max_dist * max_dist;
wp::vec4 nearest(-1.0f, 0.0f, 0.0f, 0.0f);
int stack[TREE_DEPTH];
float stack_sq[TREE_DEPTH];
int held = 0;
int node = wp::isfinite(wp::dot(p, p)) ? reference(load(tree.data).x) : DONE;
const auto next_held = [&]() {
    while (held > 0) {
        --held;
        if (!(stack_sq[held] > best))
            return stack[held];
    }
    return DONE;
};
// Tests the leaf ``node``.
const auto test_it = [&]() {
    test_leaf(node, p, [&](float distance_sq, float v, float w, float face) {
        if (distance_sq < best) {
            best = distance_sq;
            nearest = wp::vec4(distance_sq, v, w, face);
        }
    });
};
// The child to go on to from the node ``node``, or ``DONE`` where neither is near.
const auto open_it = [&]() {
    const Children child = children_of(node, p);
    const bool into_a = child.a_sq < best, into_b = child.b_sq < best;
    if (into_a && into_b) {
        const bool a_first = child.a_sq < child.b_sq;
        stack_sq[held] = a_first ? child.b_sq : child.a_sq;
        stack[held++] = a_first ? child.b : child.a;
        return a_first ? child.a : child.b;
    }
    return into_a ? child.a : into_b ? child.b : DONE;
};
"""
)

_CLOSEST_SHARED = """
// A kernel over two meshes has lanes walking either tree.
const unsigned lanes = __match_any_sync(__activemask(), (unsigned long long)tree.data);
const int n_lanes = __popc(lanes);
const int lane = threadIdx.x & 31;
const auto rank_in = [&](unsigned mask) { return __popc(mask & ((1u << lane) - 1u)); };
unsigned walking;
do {
    for (int turn = 0; turn < SHARE_ROUND && node != DONE; ++turn) {
        while (node >= 0)
            node = open_it();
        if (node != DONE)
            test_it();
        node = next_held();
    }
    walking = __ballot_sync(lanes, node != DONE);
} while (__popc(walking) > SHARE_LANES);
while (walking) {
    const int owner = __ffs(walking) - 1;
    walking &= walking - 1u;
    const bool mine = lane == owner;
    const auto from_owner = [&](auto value) { return __shfl_sync(lanes, value, owner); };
    const wp::vec3 q(from_owner(p[0]), from_owner(p[1]), from_owner(p[2]));
    float limit = from_owner(best);
    // The nearest face this lane has found and its place: the owner's own comes before all.
    wp::vec4 found = nearest;
    float found_sq = mine ? limit : FLT_MAX;
    unsigned long long found_place = 0ull;
    // The subtrees it is to walk, ``low`` the one waiting longest. A place's low six bits are
    // the bit its next level takes.
    constexpr int ROOM = TREE_DEPTH + 8;
    int work[ROOM];
    float work_sq[ROOM];
    unsigned long long work_place[ROOM];
    int low = 0, high = 0;
    for (int entry = from_owner(held); entry >= 0; --entry) {
        const int dealt
            = from_owner(mine ? (entry == 0 ? node : stack[held - entry]) : 0);
        const float dealt_sq
            = from_owner(mine && entry > 0 ? stack_sq[held - entry] : 0.0f);
        if (entry % n_lanes == rank_in(lanes)) {
            work[high] = dealt;
            work_sq[high] = dealt_sq;
            work_place[high++] = (unsigned long long)(entry + 1) << 58 | 57ull;
        }
    }
    const auto near = [&](float distance_sq) { return distance_sq <= limit * 1.000001f; };
    int at = DONE;
    unsigned long long place = 0ull;
    while (true) {
        while (at == DONE && high > low) {
            --high;
            if (near(work_sq[high])) {
                at = work[high];
                place = work_place[high];
            }
        }
        if (at != DONE && at < 0) {
            const unsigned long long here = place >> 6;
            test_leaf(at, q, [&](float distance_sq, float v, float w, float face) {
                if (distance_sq < limit
                    || (distance_sq == limit && (found_sq > limit || here < found_place))) {
                    limit = found_sq = distance_sq;
                    found_place = here;
                    found = wp::vec4(distance_sq, v, w, face);
                }
            });
            at = DONE;
        } else if (at != DONE) {
            const Children child = children_of(at, q);
            const bool into_a = near(child.a_sq), into_b = near(child.b_sq);
            const bool a_first = child.a_sq < child.b_sq;
            const int bit = (int)(place & 63ull);
            const unsigned long long first = bit > 6 ? place - 1ull : place;
            const unsigned long long second = bit > 6 ? first | 1ull << bit : place;
            if (into_a && into_b) {
                work_sq[high] = a_first ? child.b_sq : child.a_sq;
                work[high] = a_first ? child.b : child.a;
                work_place[high++] = second;
            }
            at = DONE;
            if (into_a || into_b) {
                const bool to_a = into_a && (a_first || !into_b);
                at = to_a ? child.a : child.b;
                place = to_a == a_first ? first : second;
            }
        }
        // Distances are not negative, so they compare as their bits.
        limit = wp::cast<float, unsigned>(
            __reduce_min_sync(lanes, wp::cast<unsigned, float>(limit))
        );
        const bool idle = at == DONE && high == low;
        const unsigned idlers = __ballot_sync(lanes, idle);
        if (idlers == lanes)
            break;
        const bool spares = high - low > (at == DONE ? 1 : 0);
        const unsigned givers = __ballot_sync(lanes, spares);
        const int pairs = wp::min(__popc(idlers), __popc(givers));
        if (pairs == 0)
            continue;
        const bool paired = (idle || spares) && rank_in(idle ? idlers : givers) < pairs;
        const bool gets = idle && paired;
        const int giver = gets ? (int)__fns(givers, 0u, rank_in(idlers) + 1) : lane;
        const int given = __shfl_sync(lanes, spares ? work[low] : DONE, giver);
        const float given_sq = __shfl_sync(lanes, spares ? work_sq[low] : 0.0f, giver);
        const unsigned long long given_place
            = __shfl_sync(lanes, spares ? work_place[low] : 0ull, giver);
        if (gets) {
            low = high = 0;
            if (near(given_sq)) {
                at = given;
                place = given_place;
            }
        } else if (paired) {
            ++low;
        }
    }
    // The face at the pooled distance in the earliest place, its two halves compared in turn.
    bool leads = found_sq == limit;
    for (int shift = 32; shift >= 0; shift -= 32) {
        const unsigned half = leads ? (unsigned)(found_place >> shift) : ~0u;
        const unsigned least = __reduce_min_sync(lanes, half);  // every lane's to call
        leads = leads && half == least;
    }
    const int winner = __ffs(__ballot_sync(lanes, leads)) - 1;
    for (int k = 0; k < 4; ++k) {
        const float value = __shfl_sync(lanes, found[k], winner);
        if (mine)
            nearest[k] = value;
    }
}
return nearest;
""".replace("SHARE_ROUND", str(SHARE_ROUND)).replace("SHARE_LANES", str(SHARE_LANES))

_CLOSEST_ALONE = """
// One pop, after the leaf: a lane whose node has no near child waits there for the others' leaves.
while (node != DONE) {
    while (node >= 0)
        node = open_it();
    if (node != DONE)
        test_it();
    node = next_held();
}
return nearest;
"""


@wp.func_native(
    snippet=_CLOSEST_HEAD
    + "#if defined(__CUDA_ARCH__)"
    + _CLOSEST_SHARED
    + "#else"
    + _CLOSEST_ALONE
    + "#endif\n"
)
def packed_tree_closest(tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32) -> wp.vec4: ...


# The same where no lane helps another, for a loop of searches a thread: the wider kernel costs it
# more than the sharing saves (``visibility.shrink_tangent_sphere``).
@wp.func_native(_CLOSEST_HEAD + _CLOSEST_ALONE)
def packed_tree_closest_alone(
    tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> wp.vec4: ...


# The faces that may be nearest to ``p`` within ``max_dist`` by a distance the caller measures more
# exactly: every face whose ``float32`` lower bound is within ``slack`` of the least ``float32``
# distance found. As ``(face, ..., -1, ..., count, distance)``, the count ``-1`` where more than
# ``NEAR_FACES`` were, and the last entry the bits of that least distance (``max_dist`` for none).
# A caller whose own least over the list is within ``slack`` of it has the answer: no face off the
# list can be nearer. It must measure to a point of the face, or of a sliver's box.
#
# The bound is the least of ``g . (v - p)`` over the corners, for ``g`` the direction of the nearest
# point found: under the distance to any point of the face for whatever unit ``g``, and that
# distance itself where the point is right, so a needle's ill-found point only lengthens the list.
#
# The walk is ``packed_tree_closest``'s, shared the same way, but every face at the limit is kept,
# so the order they are met in does not matter and no places are carried.
NEAR_FACES = 14

near_faces_t = wp.types.vector(length=NEAR_FACES + 2, dtype=wp.int32)

_NEAR_HEAD = (
    _TREE_READS
    + """
constexpr int DONE_ROOM = TREE_DEPTH + 8;
struct Near {
    int face[NEAR_FACES];
    float least[NEAR_FACES];
    int count;
    bool full;
};
const auto keep = [&](Near& near, float limit, int face, float least) {
    if (!(least <= limit))
        return;
    if (near.count == NEAR_FACES) {
        int kept = 0;
        for (int k = 0; k < NEAR_FACES; ++k)
            if (near.least[k] <= limit) {
                near.face[kept] = near.face[k];
                near.least[kept++] = near.least[k];
            }
        near.count = kept;
    }
    if (near.count == NEAR_FACES) {
        near.full = true;
        return;
    }
    near.face[near.count] = face;
    near.least[near.count++] = least;
};
const auto square = [](float x) { return x * x * 1.000001f; };
// Tests the faces of ``leaf`` against ``reached``, the least distance found.
const auto test_faces = [&](int leaf, const wp::vec3& q, float& reached, Near& near) {
    for (const wp::vec4* at = tree.data + ~leaf;; at += 3) {
        const auto a = load(at), b = load(at + 1), c = load(at + 2);
        const wp::vec3 r0(a.x - q[0], a.y - q[1], a.z - q[2]);
        const wp::vec3 r1(b.x - q[0], b.y - q[1], b.z - q[2]);
        const wp::vec3 r2(c.x - q[0], c.y - q[1], c.z - q[2]);
        float least;
        if (reference(c.w) == 0) {
            const wp::vec2 w = wp::closest_point_to_triangle(r0, r1, r2, wp::vec3());
            const wp::vec3 to = w[0] * r0 + w[1] * r1 + (1.0f - w[0] - w[1]) * r2;
            const float far = wp::length(to);
            const wp::vec3 g = far > 0.0f ? to / far : to;
            const float size_sq = greater(
                wp::length_sq(r0), greater(wp::length_sq(r1), wp::length_sq(r2)));
            least = wp::min(wp::dot(g, r0), wp::min(wp::dot(g, r1), wp::dot(g, r2)))
                - 1.0e-6f * wp::sqrt(size_sq);
            if (far < reached)
                reached = far;
        } else {
            const wp::vec3 low = wp::min(r0, wp::min(r1, r2)), high = wp::max(r0, wp::max(r1, r2));
            const float x = outside(low[0], high[0], 0.0f);
            const float y = outside(low[1], high[1], 0.0f);
            const float z = outside(low[2], high[2], 0.0f);
            least = wp::sqrt(x * x + y * y + z * z);
        }
        keep(near, reached + slack, reference(a.w), least);
        if (reference(b.w) != 0)
            return;
    }
};
float reached = max_dist;
Near own;
own.count = 0;
own.full = false;
int stack[TREE_DEPTH];
float stack_sq[TREE_DEPTH];
int held = 0;
int node = wp::isfinite(wp::dot(p, p)) ? reference(load(tree.data).x) : DONE;
// One node or leaf of the walk, and the next to visit.
const auto step = [&]() {
    if (node < 0) {
        test_faces(node, p, reached, own);
        node = DONE;
    } else {
        const Children child = children_of(node, p);
        const float limit = square(reached + slack);
        const bool into_a = child.a_sq <= limit, into_b = child.b_sq <= limit;
        const bool a_first = child.a_sq < child.b_sq;
        node = DONE;
        if (into_a && into_b) {
            stack_sq[held] = a_first ? child.b_sq : child.a_sq;
            stack[held++] = a_first ? child.b : child.a;
            node = a_first ? child.a : child.b;
        } else if (into_a || into_b) {
            node = into_a ? child.a : child.b;
        }
    }
    while (node == DONE && held > 0) {
        --held;
        if (stack_sq[held] <= square(reached + slack))
            node = stack[held];
    }
};
"""
)

_NEAR_SHARED = """
const unsigned lanes = __activemask();
const int n_lanes = __popc(lanes);
const int lane = threadIdx.x & 31;
const auto rank_in = [&](unsigned mask) { return __popc(mask & ((1u << lane) - 1u)); };
unsigned walking;
do {
    for (int turn = 0; turn < SHARE_ROUND && node != DONE; ++turn) {
        do
            step();
        while (node >= 0);
        if (node != DONE)
            step();
    }
    walking = __ballot_sync(lanes, node != DONE);
} while (__popc(walking) > SHARE_LANES);
while (walking) {
    const int owner = __ffs(walking) - 1;
    walking &= walking - 1u;
    const bool mine = lane == owner;
    const auto from_owner = [&](auto value) { return __shfl_sync(lanes, value, owner); };
    const wp::vec3 q(from_owner(p[0]), from_owner(p[1]), from_owner(p[2]));
    const float margin = from_owner(slack);
    float limit = from_owner(reached);
    Near found;
    found.count = 0;
    found.full = false;
    int work[DONE_ROOM];
    float work_sq[DONE_ROOM];
    int low = 0, high = 0;
    for (int entry = from_owner(held); entry >= 0; --entry) {
        const int dealt = from_owner(mine ? (entry == 0 ? node : stack[held - entry]) : 0);
        const float dealt_sq = from_owner(mine && entry > 0 ? stack_sq[held - entry] : 0.0f);
        if (entry % n_lanes == rank_in(lanes)) {
            work[high] = dealt;
            work_sq[high++] = dealt_sq;
        }
    }
    int at = DONE;
    while (true) {
        while (at == DONE && high > low) {
            --high;
            if (work_sq[high] <= square(limit + margin))
                at = work[high];
        }
        if (at != DONE && at < 0) {
            test_faces(at, q, limit, found);
            at = DONE;
        } else if (at != DONE) {
            const Children child = children_of(at, q);
            const float cut = square(limit + margin);
            const bool into_a = child.a_sq <= cut, into_b = child.b_sq <= cut;
            const bool a_first = child.a_sq < child.b_sq;
            at = DONE;
            if (into_a && into_b) {
                work_sq[high] = a_first ? child.b_sq : child.a_sq;
                work[high++] = a_first ? child.b : child.a;
                at = a_first ? child.a : child.b;
            } else if (into_a || into_b) {
                at = into_a ? child.a : child.b;
            }
        }
        limit = wp::cast<float, unsigned>(
            __reduce_min_sync(lanes, wp::cast<unsigned, float>(limit))
        );
        const bool idle = at == DONE && high == low;
        const unsigned idlers = __ballot_sync(lanes, idle);
        if (idlers == lanes)
            break;
        const bool spares = high - low > (at == DONE ? 1 : 0);
        const unsigned givers = __ballot_sync(lanes, spares);
        const int pairs = wp::min(__popc(idlers), __popc(givers));
        if (pairs == 0)
            continue;
        const bool paired = (idle || spares) && rank_in(idle ? idlers : givers) < pairs;
        const bool gets = idle && paired;
        const int giver = gets ? (int)__fns(givers, 0u, rank_in(idlers) + 1) : lane;
        const int given = __shfl_sync(lanes, spares ? work[low] : DONE, giver);
        const float given_sq = __shfl_sync(lanes, spares ? work_sq[low] : 0.0f, giver);
        if (gets) {
            low = high = 0;
            if (given_sq <= square(limit + margin))
                at = given;
        } else if (paired) {
            ++low;
        }
    }
    // The owner takes every lane's faces, one at a time.
    if (mine)
        reached = limit;
    if (__ballot_sync(lanes, found.full) != 0u && mine)
        own.full = true;
    for (int k = 0; k < NEAR_FACES; ++k) {
        const bool holds = k < found.count;
        if (__ballot_sync(lanes, holds) == 0u)
            break;
        unsigned holders = __ballot_sync(lanes, holds && found.least[k] <= limit + margin);
        for (; holders; holders &= holders - 1u) {
            const int from = __ffs(holders) - 1;
            const int face = __shfl_sync(lanes, holds ? found.face[k] : 0, from);
            const float least = __shfl_sync(lanes, holds ? found.least[k] : 0.0f, from);
            if (mine)
                keep(own, reached + slack, face, least);
        }
    }
}
""".replace("SHARE_ROUND", str(SHARE_ROUND)).replace("SHARE_LANES", str(SHARE_LANES))

_NEAR_TAIL = """
wp::vec_t<NEAR_FACES + 2, int> out;
int count = 0;
for (int k = 0; k < own.count; ++k)
    if (own.least[k] <= reached + slack)
        out[count++] = own.face[k];
for (int k = count; k < NEAR_FACES; ++k)
    out[k] = -1;
out[NEAR_FACES] = own.full ? -1 : count;
out[NEAR_FACES + 1] = reference(reached);
return out;
"""


@wp.func_native(
    snippet=(
        _NEAR_HEAD
        + "#if defined(__CUDA_ARCH__)"
        + _NEAR_SHARED
        + "#else\nwhile (node != DONE)\n    step();\n#endif\n"
        + _NEAR_TAIL
    ).replace("NEAR_FACES", str(NEAR_FACES))
)
def packed_tree_near_faces(
    tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32, slack: wp.float32
) -> near_faces_t: ...


def _declare_block_dims() -> None:
    """Declare the CUDA launch widths of this module's kernels besides the default (precompile)."""
    declare_block_dims(__name__, (TREELET_BLOCK,))


_declare_block_dims()
