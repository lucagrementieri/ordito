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

from ordito.kernels.array import CURVE_MORTON, popcount32, trimmed_curve_code
from ordito.kernels.predicates import triangle_aabb
from ordito.kernels.reduce import warp_ballot, warp_flag_rank
from ordito.kernels.triangles import face_vertices

wp.set_module_options({"enable_backward": False})

# ``wp.vec4`` rows a node and a face take.
NODE_ROWS = 4
FACE_ROWS = 3

# What every build writes alike: a face's three rows at ``at``, and in row 0, beside the root's
# reference, where the mesh's positions and indices are (``searched_corner``).
STORE_FACE = """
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

# What every snippet that reads a ``wp.Mesh``'s tree starts with. ``padded`` boxes, a ray's, are
# grown by an ulp and by 1e-9 of the mesh's extent: a ray running along a face of a box it starts
# on (a direction with a zero, from a vertex) otherwise leaves that slab at distance zero, short of
# what the box holds. A closest-point walk takes the boxes as they are, whose distances decide the
# order it meets equally near faces in.
BUILD_HEAD = (
    STORE_FACE
    + """
const wp::Mesh& mesh = *(const wp::Mesh*)mesh_id;
const wp::BVH& bvh = mesh.bvh;
const auto lower_of = [&](int k) { return wp::bvh_load_node(bvh.node_lowers, k); };
const auto upper_of = [&](int k) { return wp::bvh_load_node(bvh.node_uppers, k); };
const int root = *bvh.root;
const wp::BVHPackedNodeHalf root_lower = lower_of(root), root_upper = upper_of(root);
const float margin = 1.0e-9f
    * wp::max(root_upper.x - root_lower.x,
              wp::max(root_upper.y - root_lower.y, root_upper.z - root_lower.z));
const auto below = [&](float x) { return padded ? x - (wp::abs(x) * 1.2e-7f + margin) : x; };
const auto above = [&](float x) { return padded ? x + (wp::abs(x) * 1.2e-7f + margin) : x; };
"""
)

# How a tree's nodes map to rows. A linear tree's node covers a run of its faces from ``first_of``
# and takes the first of its right child's run, which no other node shares: so no node is
# numbered 0. cuBQL's breadth-first layout has no such runs but keeps siblings side by side
# from slot 2 on (slot 1 is never written), so there a node takes half its left child's index. A
# node's row is
#
#     (a.lower.x, a.upper.x, a.lower.y, a.upper.y)
#     (b.lower.x, b.upper.x, b.lower.y, b.upper.y)
#     (a.lower.z, a.upper.z, b.lower.z, b.upper.z)
#     (a's reference, b's reference, -, -)
#
# for its children ``a`` and ``b``, which ``refer`` numbers.
_NODE_KINDS = """
#if defined(__CUDA_ARCH__)
const bool linear = bvh.constructor_type == BVH_CONSTRUCTOR_LBVH;
#else
const bool linear = false;  // the host builds top-down whatever it was asked for
#endif
const bool paired
    = bvh.constructor_type == BVH_CONSTRUCTOR_CUBQL && !root_lower.b && (int)root_lower.i == 2;
const auto first_of = [&](int k) {
    wp::BVHPackedNodeHalf node = lower_of(k);
    while (!node.b)
        node = lower_of((int)node.i);
    return (int)node.i;
};
// A linear tree fills every node and leaves ``num_nodes`` unset; a top-down one fills a prefix.
const int nodes = linear ? bvh.max_nodes : wp::min(bvh.num_nodes, bvh.max_nodes);
"""
_ROW_OF_RUN = """
const auto row_of = [&](int k) {
    return paired ? (int)lower_of(k).i / 2 : first_of((int)upper_of(k).i);
};
"""
_WRITE_NODE = """
const auto write_node = [&](int k, const auto& refer) {
    const int a = (int)lower_of(k).i, b = (int)upper_of(k).i;
    const wp::BVHPackedNodeHalf a0 = lower_of(a), a1 = upper_of(a);
    const wp::BVHPackedNodeHalf b0 = lower_of(b), b1 = upper_of(b);
    wp::vec4* const row = out_tree.data + 4 * row_of(k);
    row[0] = wp::vec4(below(a0.x), above(a1.x), below(a0.y), above(a1.y));
    row[1] = wp::vec4(below(b0.x), above(b1.x), below(b0.y), above(b1.y));
    row[2] = wp::vec4(below(a0.z), above(a1.z), below(b0.z), above(b1.z));
    row[3] = wp::vec4(bits(refer(a)), bits(refer(b)), 0.0f, 0.0f);
};
"""
NODE_MAP = _NODE_KINDS + _ROW_OF_RUN + _WRITE_NODE

# Whether a walk opens node ``k``: one within a leaf is a leaf itself, also in a linear tree, whose
# builder leaves those in place.
_OPENED = """
const auto opened = [&](int k) { return k < nodes && !(paired && k == 1) && !lower_of(k).b; };
"""

# ``NODE_MAP``'s numbers leave most of ``n_faces`` rows unwritten. With ``marks``, the opened nodes
# a bit each, and ``counted``, how many there are up to the end of each word, a node's row is its
# rank among them, from 1.
_ROW_OF_RANK = (
    _ROW_OF_RUN.replace("row_of", "row_of_run")
    + """
const auto row_of = [&](int k) {
#if defined(__CUDA_ARCH__)
    if (marks.data)
        return counted.data[k >> 5] + 1 - __popc(marks.data[k >> 5] >> (k & 31));
#endif
    return row_of_run(k);
};
"""
)

# Node ``i`` of ``mesh_id``'s tree, if it is one a walk opens: its row, and the faces of the
# children that are leaves. A reference is a node's row, or ``~at`` for the leaf whose faces start
# at the buffer's element ``at``: the faces follow the ``node_rows`` node rows. Row 0 holds the
# root's reference.
_BUILD = (
    BUILD_HEAD
    + _NODE_KINDS
    + _ROW_OF_RANK
    + _WRITE_NODE
    + _OPENED
    + """
const int faces_at = 4 * node_rows;
// A child's reference, having written its faces if it is a leaf.
const auto refer = [&](int k) {
    if (!lower_of(k).b)
        return row_of(k);
    const int first = lower_of(k).i, end = upper_of(k).i;
    for (int slot = first; slot < end; ++slot) {
        const int face = bvh.primitive_indices[slot];
        wp::vec3 p[3];
        for (int c = 0; c < 3; ++c)
            p[c] = mesh.points.data[mesh.indices.data[3 * face + c]];
        store_face(out_tree.data + faces_at + 3 * slot, p, face, slot + 1 == end);
    }
    return ~(faces_at + 3 * first);
};
if (i == 0) {
    out_tree.data[0] = wp::vec4(bits(refer(root)), 0.0f, 0.0f, 0.0f);
    keep_mesh(out_tree.data, mesh.points.data, mesh.indices.data);
}
if (opened(i))
    write_node(i, refer);
"""
)


@wp.func_native(_BUILD)
def write_packed_tree_node(
    mesh_id: wp.uint64,
    i: wp.int32,
    padded: wp.bool,
    marks: wp.array[wp.uint32],
    counted: wp.array[wp.int32],
    node_rows: wp.int32,
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_packed_tree(
    mesh_id: wp.uint64,
    padded: wp.bool,
    marks: wp.array[wp.uint32],
    counted: wp.array[wp.int32],
    node_rows: wp.int32,
    out_tree: wp.array[wp.vec4],
) -> None:
    # The mesh's tree in the layout above, a thread a node of Warp's (``2 * n_faces`` at most, one
    # more than a binary tree has for cuBQL's unused slot), with room for ``node_rows`` nodes.
    i = wp.int32(wp.tid())
    write_packed_tree_node(mesh_id, i, padded, marks, counted, node_rows, out_tree)


@wp.func_native(
    "const bool padded = false;" + BUILD_HEAD + _NODE_KINDS + _OPENED + "return opened(i);"
)
def is_opened_node(mesh_id: wp.uint64, i: wp.int32) -> wp.bool: ...


@wp.kernel
def mark_opened_nodes(
    mesh_id: wp.uint64, out_marks: wp.array[wp.uint32], out_counts: wp.array[wp.int32]
) -> None:
    # CUDA; dim == whole warps over Warp's nodes: the nodes ``build_packed_tree`` writes a row for,
    # a bit each, and how many a word holds, which the caller scans inclusively.
    i = wp.int32(wp.tid())
    marks = wp.uint32(warp_ballot(-1, wp.where(is_opened_node(mesh_id, i), 1, 0)))
    if i % 32 == 0:
        out_marks[i // 32] = marks
        out_counts[i // 32] = popcount32(marks)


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
#
# The climb starts from every face (``build_linear_tree``), so a node's row is a face's position and
# most rows, those inside a leaf, are never read; or, for a large mesh, from the leaves
# (``build_linear_leaves``), which are listed first and number the rows: the same tree in 70 bytes a
# face for 112. ``row[3]`` keeps in its third component the position its right child starts at.
LINEAR_LEAF = 4

# How high positions ``k`` and ``k + 1`` part; past either end, higher than any.
_PARTING = """
const auto parting = [&](int k) -> uint64_t {
    if (k < 0 || k >= n - 1)
        return ~uint64_t(0);
    const uint32_t apart = keys.data[k] ^ keys.data[k + 1];
    return apart != 0 ? uint64_t(apart) << 32 : uint64_t(uint32_t(k ^ (k + 1)));
};
"""

# The climb of thread ``i`` from its own of ``units`` with the box ``lower`` to ``upper``. The units
# are the items or the leaves: ``one_leaf(first, last)`` says whether a run of them is a leaf,
# ``rows_at`` where its items' rows are, ``starts_at`` a unit's first position, ``part`` how high
# two neighbours part, and ``close_leaf`` marks a leaf's last item.
_CLIMB = """
int first = i, last = i, row = -1;
uint64_t before = part(i - 1), after = part(i);
while (true) {
    const int reference = one_leaf(first, last) ? ~rows_at(first) : row;
    if (first == 0 && last == units - 1) {
        if (reference < 0)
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
    if (left)
        ((int*)(node + 3))[2] = starts_at(row);
    __threadfence();
    const int other = atomicExch(ends.data + row, (left ? first : last) + 1) - 1;
    if (other < 0)
        return;
    __threadfence();
    (left ? last : first) = other;
    if (!one_leaf(first, last)) {
        if (one_leaf(first, row - 1))
            close_leaf(row - 1);
        if (one_leaf(row, last))
            close_leaf(last);
    }
    const float4 xy = __ldcg(node + (left ? 1 : 0)), z = __ldcg(node + 2);
    lower = wp::min(lower, wp::vec3(xy.x, xy.z, left ? z.z : z.x));
    upper = wp::max(upper, wp::vec3(xy.y, xy.w, left ? z.w : z.y));
    if (left)
        after = part(last);
    else
        before = part(first - 1);
}
#endif
"""

# The climb from every item, ``ROWS`` rows each, and from every listed leaf.
_CLIMB_ITEMS = (
    _PARTING
    + """
const int units = n;
const auto one_leaf = [](int first, int last) { return last - first < LEAF; };
const auto rows_at = [&](int k) { return 4 * units + ROWS * k; };
const auto starts_at = [](int k) { return k; };
const auto& part = parting;
"""
    + _CLIMB
)
_CLIMB_LEAVES = (
    _PARTING
    + """
const int units = leaves;
const auto one_leaf = [](int first, int last) { return first == last; };
const auto starts_at = [&](int k) { return starts.data[k]; };
const auto rows_at = [&](int k) { return 4 * units + ROWS * starts_at(k); };
const auto part = [&](int k) { return parting(k < 0 ? -1 : starts_at(k + 1) - 1); };
const auto close_leaf = [](int) {};
"""
    + _CLIMB
)

_LINEAR = (
    STORE_FACE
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
wp::vec3 lower = wp::min(p[0], wp::min(p[1], p[2])), upper = wp::max(p[0], wp::max(p[1], p[2]));
"""
    + _CLIMB_ITEMS.replace("ROWS", str(FACE_ROWS))
).replace("LEAF", str(LINEAR_LEAF))

# A leaf's faces, loaded together: a leaf of fewer repeats its last.
_LINEAR_LEAVES = (
    STORE_FACE
    + """
#if defined(__CUDA_ARCH__)
const int n = faces.shape[0] / 3;
wp::vec4* const tree = out_tree.data;
const int from = starts.data[i], held = starts.data[i + 1] - from;
wp::vec4* const rows = tree + 4 * leaves + 3 * from;
int face[LEAF];
wp::vec3i corner[LEAF];
wp::vec3 p[LEAF][3];
for (int k = 0; k < LEAF; ++k)
    face[k] = order.data[from + wp::min(k, held - 1)];
for (int k = 0; k < LEAF; ++k)
    corner[k] = *(const wp::vec3i*)(faces.data + 3 * face[k]);
for (int k = 0; k < LEAF; ++k)
    for (int c = 0; c < 3; ++c)
        p[k][c] = vertices.data[corner[k][c]];
wp::vec3 lower = p[0][0], upper = p[0][0];
for (int k = 0; k < LEAF; ++k) {
    lower = wp::min(lower, wp::min(p[k][0], wp::min(p[k][1], p[k][2])));
    upper = wp::max(upper, wp::max(p[k][0], wp::max(p[k][1], p[k][2])));
    if (k < held)
        store_face(rows + 3 * k, p[k], face[k], k == held - 1);
}
if (i == 0)
    keep_mesh(tree, vertices.data, faces.data);
"""
    + _CLIMB_LEAVES.replace("ROWS", str(FACE_ROWS))
).replace("LEAF", str(LINEAR_LEAF))

# Whether position ``i`` starts a leaf of at most ``leaf`` items: whether the node that parts it
# from the position before spans more. The two ends of the sequence do.
_STARTS_LEAF = (
    _PARTING
    + """
if (i <= 0 || i >= n)
    return i == 0 || i == n;
const uint64_t apart = parting(i - 1);
int spanned = 2;
for (int k = i - 2; spanned <= leaf && parting(k) < apart; --k)
    ++spanned;
for (int k = i; spanned <= leaf && parting(k) < apart; ++k)
    ++spanned;
return spanned > leaf;
"""
)


@wp.func_native(_STARTS_LEAF)
def starts_tree_leaf(
    keys: wp.array[wp.int32], n: wp.int32, leaf: wp.int32, i: wp.int32
) -> wp.bool: ...


@wp.kernel
def count_tree_leaves(
    keys: wp.array[wp.int32], n: wp.int32, leaf: wp.int32, out_counts: wp.array[wp.int32]
) -> None:
    # dim == whole warps over ``n + 1`` positions: the leaf starts a warp holds, the end among them.
    i = wp.int32(wp.tid())
    rank = warp_flag_rank(starts_tree_leaf(keys, n, leaf, i))
    if i % 32 == 0:
        out_counts[i // 32] = rank[1]


@wp.kernel
def list_tree_leaves(
    keys: wp.array[wp.int32],
    n: wp.int32,
    leaf: wp.int32,
    counted: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
) -> None:
    # ``count_tree_leaves``' launch again, its counts scanned inclusively: the starts, ascending.
    i = wp.int32(wp.tid())
    starts = starts_tree_leaf(keys, n, leaf, i)
    rank = warp_flag_rank(starts)
    if starts:
        out_starts[counted[i // 32] - rank[1] + rank[0]] = i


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
    quantiles: wp.array2d[wp.float32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # dim == n_faces: the Morton code of each face's box centre over a lattice fitted to the bulk of
    # the vertices (``kernels/array.trimmed_cell``) and the face, into the radix sort's double-width
    # buffers.
    f = wp.int32(wp.tid())
    a, b, c = face_vertices(vertices, faces, f)
    face_lower, face_upper = triangle_aabb(a, b, c)
    out_keys[f] = trimmed_curve_code(
        wp.float32(0.5) * (face_lower + face_upper), quantiles, CURVE_MORTON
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


@wp.func_native(_LINEAR_LEAVES)
def climb_linear_leaves(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    leaves: wp.int32,
    i: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_linear_leaves(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    leaves: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # dim == leaves, ``starts`` holding their first positions and the end.
    i = wp.int32(wp.tid())
    climb_linear_leaves(vertices, faces, keys, order, starts, leaves, i, ends, out_tree)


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


# The most nodes a walk holds: a level of the tree can leave it one. Warp's builders stop at 32, a
# linear tree at the 30 bits of its codes and those of its faces' positions.
WALK_DEPTH = "\nconstexpr int TREE_DEPTH = 64;"

# What a walk forms once a ray, ``{result}`` being what it returns for one that is not finite: its
# slab tests would open every box. A component of the direction under 1e-20 is taken as 1e-20: the
# slabs' margin then puts their ends 1e11 extents away.
RAY_SETUP = """
const auto reciprocal = [](float d) {{ return 1.0f / (wp::abs(d) < 1.0e-20f ? 1.0e-20f : d); }};
const auto axis = [](int k, float x, float y, float z) {{ return k == 0 ? x : k == 1 ? y : z; }};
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
"""

# ``wp::intersect_ray_tri_woop`` for the face whose three rows are at ``at``, ``{found}`` saying
# what a hit nearer than ``best`` does.
RAY_FACE_TEST = """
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
"""

# The walk, ``{found}`` saying what a hit nearer than ``best`` does and ``{result}`` what the end
# of the walk returns.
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
float best = max_t;
{start}
"""
    + RAY_SETUP
    + """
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
    for (const wp::vec4* at = tree.data + ~node;; at += 3) {{
"""
    + RAY_FACE_TEST
    + """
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

_TREE_NODES = (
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
"""
)

_TREE_READS = (
    _TREE_NODES
    + """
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

# ``wp::closest_point_to_triangle``, its products rounded in the order Warp's own query has them.
# Left to the compiler the order follows the code around it: a dot product that began with ``x``,
# not ``y``, moved the weights of two queries in three by a rounding and named another of nearly
# equally near faces in 2-8 % of them.
_PINNED_WEIGHTS = """
const auto pinned_dot = [](const wp::vec3& a, const wp::vec3& b) {
    return __fmaf_rn(a[2], b[2], __fmaf_rn(a[0], b[0], __fmul_rn(a[1], b[1])));
};
const auto weights_on = [&](const wp::vec3& a, const wp::vec3& b, const wp::vec3& c,
                            const wp::vec3& p) {
    const wp::vec3 ab = b - a, ac = c - a, ap = p - a, bp = p - b, cp = p - c;
    const float d1 = pinned_dot(ab, ap), d2 = pinned_dot(ac, ap);
    if (d1 <= 0.0f && d2 <= 0.0f)
        return wp::vec2(1.0f, 0.0f);
    const float d3 = pinned_dot(ab, bp), d4 = pinned_dot(ac, bp);
    if (d3 >= 0.0f && d4 <= d3)
        return wp::vec2(0.0f, 1.0f);
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
        const float v = d1 / (d1 - d3);
        return wp::vec2(1.0f - v, v);
    }
    const float d5 = pinned_dot(ab, cp), d6 = pinned_dot(ac, cp);
    if (d6 >= 0.0f && d5 <= d6)
        return wp::vec2(0.0f, 0.0f);
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f)
        return wp::vec2(1.0f - d2 / (d2 - d6), 0.0f);
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0f && d4 - d3 >= 0.0f && d5 - d6 >= 0.0f) {
        const float w = (d4 - d3) / ((d4 - d3) + (d5 - d6)), v = 1.0f - w;
        return wp::vec2(1.0f - v - w, v);
    }
    const float denom = 1.0f / (va + vb + vc), v = vb * denom, w = vc * denom;
    return wp::vec2(1.0f - v - w, v);
};
"""

# ``_TREE_READS`` over the tree of ``mesh_id`` itself, with no copy laid out: a reference is Warp's
# node, or ``~node`` for a leaf, so a step loads a node and then both its children. CUDA alone.
_MESH_READS = (
    WALK_DEPTH
    + _PINNED_WEIGHTS
    + """
const auto load = [](const void* at) { return __ldg((const float4*)at); };
const auto reference = [](float x) { return wp::cast<int, float>(x); };
const auto outside = [&](float lower, float upper, float x) {
    return fmaxf(fmaxf(lower - x, x - upper), 0.0f);
};
constexpr int DONE = (int)0x80000000;  // neither a node nor a leaf
const wp::Mesh* const mesh = (const wp::Mesh*)mesh_id;
// The nodes' lower halves; the upper ones lie ``across`` from them.
const float4* const nodes = (const float4*)mesh->bvh.node_lowers;
const long long across = ((long long)mesh->bvh.node_uppers - (long long)nodes) / 16;
const auto child_in = [&](float4 half) { return reference(half.w) & 0x7fffffff; };
const auto refer = [&](int k, float4 half) { return reference(half.w) < 0 ? ~k : k; };
struct Children {
    float a_sq, b_sq;
    int a, b;
};
const auto gaps = [&](float4 a, float4 b, float4 z, int to_a, int to_b, const wp::vec3& q) {
    const float ax = outside(a.x, a.y, q[0]), ay = outside(a.z, a.w, q[1]);
    const float bx = outside(b.x, b.y, q[0]), by = outside(b.z, b.w, q[1]);
    const float az = outside(z.x, z.y, q[2]), bz = outside(z.z, z.w, q[2]);
    return Children { ax * ax + ay * ay + az * az, bx * bx + by * by + bz * bz, to_a, to_b };
};
const auto children_of = [&](int node, const wp::vec3& q) {
    const int to_a = child_in(load(nodes + node)), to_b = child_in(load(nodes + across + node));
    const float4 a0 = load(nodes + to_a), a1 = load(nodes + across + to_a);
    const float4 b0 = load(nodes + to_b), b1 = load(nodes + across + to_b);
    return gaps(
        make_float4(a0.x, a1.x, a0.y, a1.y), make_float4(b0.x, b1.x, b0.y, b1.y),
        make_float4(a0.z, a1.z, b0.z, b1.z), refer(to_a, a0), refer(to_b, b0), q
    );
};
// Hands a face to ``take(distance_sq, v, w, face)``.
const auto measure = [&](const wp::vec3& q0, const wp::vec3& q1, const wp::vec3& q2, float face,
                         const wp::vec3& q, const auto& take) {
    const wp::vec2 weights = weights_on(q0, q1, q2, q);
    const float u = weights[0], v = weights[1], w = 1.0f - u - v;
    take(wp::length_sq(u * q0 + v * q1 + w * q2 - q), v, w, face);
};
const auto test_leaf = [&](int leaf, const wp::vec3& q, const auto& take) {
    const int end = child_in(load(nodes + across + ~leaf));
    for (int slot = child_in(load(nodes + ~leaf)); slot < end; ++slot) {
        const int f = mesh->bvh.primitive_indices[slot];
        const int* const indices = mesh->indices.data;
        const wp::vec3* const points = mesh->points.data;
        const wp::vec3 q0 = points[indices[3 * f]], q1 = points[indices[3 * f + 1]];
        const wp::vec3 q2 = points[indices[3 * f + 2]];
        const wp::vec3 ab = q1 - q0, ac = q2 - q0, bc = q2 - q1;
        if (!(wp::length(wp::cross(ab, ac))
                  / (wp::dot(ab, ab) + wp::dot(ac, ac) + wp::dot(bc, bc))
              < 1.0e-6f))
            measure(q0, q1, q2, wp::cast<float, int>(f), q, take);
    }
};
const auto root_reference = [&]() {
    const int root = *mesh->bvh.root;
    return refer(root, load(nodes + root));
};
"""
)

_CLOSEST_HEAD = """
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
    OWNER_LEAVES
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
    snippet=_TREE_READS
    + _CLOSEST_HEAD
    + "#if defined(__CUDA_ARCH__)"
    + _CLOSEST_SHARED.replace("OWNER_LEAVES", "")
    + "#else"
    + _CLOSEST_ALONE
    + "#endif\n"
)
def packed_tree_closest(tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32) -> wp.vec4: ...


# The same over the tree of ``mesh_id`` itself, for too few queries to lay a copy out for. CUDA
# alone: a miss on the CPU, which walks by Warp's query.
#
# A walk of its own and not a second reader in the one above, 2027-01-01: one kernel with both walks
# took 88-98 registers for 78, two blocks an SM in place of three, and its launches over the copy
# 1.1-1.37x; one walk choosing its reader at every node kept the 78 and cost them 1.06-1.11x.
@wp.func_native(
    snippet="#if defined(__CUDA_ARCH__)"
    + _MESH_READS
    + _CLOSEST_HEAD.replace("reference(load(tree.data).x)", "root_reference()")
    + _CLOSEST_SHARED.replace("OWNER_LEAVES", "").replace("tree.data", "mesh_id")
    + "#else\nreturn wp::vec4(-1.0f, 0.0f, 0.0f, 0.0f);\n#endif\n"
)
def mesh_tree_closest(mesh_id: wp.uint64, p: wp.vec3, max_dist: wp.float32) -> wp.vec4: ...


# The same where no lane helps another, for a loop of searches a thread: the wider kernel costs it
# more than the sharing saves (``visibility.shrink_tangent_sphere``).
@wp.func_native(_TREE_READS + _CLOSEST_HEAD + _CLOSEST_ALONE)
def packed_tree_closest_alone(
    tree: wp.array[wp.vec4], p: wp.vec3, max_dist: wp.float32
) -> wp.vec4: ...


# The faces with a corner at ``point_a`` and one at ``point_b``, exactly, one point for a vertex:
# those about an edge or a vertex, found by position, so across an unwelded seam too. As the rows
# of ``tree`` their corners start at, past the first ``skipped`` of them, and their count last: a
# full ``FEATURE_FACES`` says there may be more. Only a box that holds both points is opened.
FEATURE_FACES = 15
vec_feature_faces = wp.types.vector(length=FEATURE_FACES + 1, dtype=wp.int32)


@wp.func_native(
    _TREE_NODES
    + """
const wp::vec3 lower = wp::min(point_a, point_b), upper = wp::max(point_a, point_b);
const auto holds = [&](float x0, float x1, float y0, float y1, float z0, float z1) {
    return x0 <= lower[0] && upper[0] <= x1 && y0 <= lower[1] && upper[1] <= y1 && z0 <= lower[2]
        && upper[2] <= z1;
};
constexpr int ROOM = FEATURE_FACES;
wp::vec_t<ROOM + 1, int> found;
int count = 0, met = 0, held = 0;
int stack[TREE_DEPTH];
int node = reference(load(tree.data).x);
while (node != DONE) {
    while (node >= 0) {
        const wp::vec4* at = tree.data + 4 * node;
        const auto a = load(at), b = load(at + 1), z = load(at + 2), child = load(at + 3);
        const bool into_a = holds(a.x, a.y, a.z, a.w, z.x, z.y);
        const bool into_b = holds(b.x, b.y, b.z, b.w, z.z, z.w);
        if (into_a && into_b)
            stack[held++] = reference(child.y);
        node = into_a ? reference(child.x) : into_b ? reference(child.y) : DONE;
    }
    if (node != DONE) {
        for (int at = ~node;; at += 3) {
            bool has_a = false, has_b = false, last = false;
            for (int c = 0; c < 3; ++c) {
                const auto q = load(tree.data + at + c);
                has_a |= q.x == point_a[0] && q.y == point_a[1] && q.z == point_a[2];
                has_b |= q.x == point_b[0] && q.y == point_b[1] && q.z == point_b[2];
                if (c == 1)
                    last = reference(q.w) != 0;
            }
            if (has_a && has_b && met++ >= skipped) {
                found[count++] = at;
                if (count == ROOM) {
                    found[ROOM] = count;
                    return found;
                }
            }
            if (last)
                break;
        }
    }
    node = held > 0 ? stack[--held] : DONE;
}
found[ROOM] = count;
return found;
""".replace("FEATURE_FACES", str(FEATURE_FACES))
)
def packed_tree_feature_faces(
    tree: wp.array[wp.vec4], point_a: wp.vec3, point_b: wp.vec3, skipped: wp.int32
) -> vec_feature_faces: ...


@wp.func
def packed_tree_corner(tree: wp.array[wp.vec4], row: wp.int32) -> wp.vec3:
    return wp.vec3(tree[row][0], tree[row][1], tree[row][2])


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


@wp.func
def rounding_slack(q: wp.vec3, reach: wp.float32) -> wp.float32:
    # What a ``float32`` test may be off by for rounding the ``float64`` point it is about to ``q``
    # (half a unit in the last place a coordinate) and a distance under ``reach``.
    return wp.float32(2e-7) * wp.max(wp.abs(q)) + wp.float32(1e-6) * reach


# The tree over a cloud's points (CUDA): ``build_linear_tree``'s pass over the points' own order
# along a curve, a leaf's points a ``wp.vec4`` each, the position and the index, whose sign bit
# marks the leaf's last. A point that is not finite has an empty box, so no walk comes to it but
# through a leaf it shares.
POINT_ROWS = 1
POINT_LEAF = 8

_POINTS = """
#if defined(__CUDA_ARCH__)
const auto bits = [](int k) { return wp::cast<float, int>(k); };
const int n = points.shape[0];
wp::vec4* const tree = out_tree.data;
wp::vec4* const rows = tree + 4 * n;
const int point = order.data[i];
const wp::vec3 p = points.data[point];
rows[i] = wp::vec4(p[0], p[1], p[2], bits(point));
const auto close_leaf = [&](int last) {
    ((int*)(rows + last))[3] = order.data[last] | (int)0x80000000;
};
const bool finite = wp::isfinite(p);
wp::vec3 lower = finite ? p : wp::vec3(FLT_MAX), upper = finite ? p : wp::vec3(-FLT_MAX);
""" + _CLIMB_ITEMS.replace("ROWS", str(POINT_ROWS)).replace("LEAF", str(POINT_LEAF))

_POINTS_BY_LEAF = (
    """
#if defined(__CUDA_ARCH__)
const auto bits = [](int k) { return wp::cast<float, int>(k); };
const int n = points.shape[0];
wp::vec4* const tree = out_tree.data;
const int from = starts.data[i], held = starts.data[i + 1] - from;
wp::vec4* const rows = tree + 4 * leaves + from;
int point[LEAF];
wp::vec3 p[LEAF];
for (int k = 0; k < LEAF; ++k)
    point[k] = order.data[from + wp::min(k, held - 1)];
for (int k = 0; k < LEAF; ++k)
    p[k] = points.data[point[k]];
wp::vec3 lower(FLT_MAX), upper(-FLT_MAX);
for (int k = 0; k < LEAF; ++k) {
    if (wp::isfinite(p[k])) {
        lower = wp::min(lower, p[k]);
        upper = wp::max(upper, p[k]);
    }
    const int item = k == held - 1 ? point[k] | (int)0x80000000 : point[k];
    if (k < held)
        rows[k] = wp::vec4(p[k][0], p[k][1], p[k][2], bits(item));
}
"""
    + _CLIMB_LEAVES.replace("ROWS", str(POINT_ROWS))
).replace("LEAF", str(POINT_LEAF))


@wp.func_native(_POINTS)
def climb_point_tree(
    points: wp.array[wp.vec3],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    i: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_point_tree(
    points: wp.array[wp.vec3],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # dim == n_points, ``keys`` sorted with ``order``.
    climb_point_tree(points, keys, order, wp.int32(wp.tid()), ends, out_tree)


@wp.func_native(_POINTS_BY_LEAF)
def climb_point_leaves(
    points: wp.array[wp.vec3],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    leaves: wp.int32,
    i: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def build_point_leaves(
    points: wp.array[wp.vec3],
    keys: wp.array[wp.int32],
    order: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    leaves: wp.int32,
    ends: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # dim == leaves, as ``build_linear_leaves``.
    climb_point_leaves(points, keys, order, starts, leaves, wp.int32(wp.tid()), ends, out_tree)


_POINT_LEAVES = (
    _TREE_NODES
    + """
int passed = skip;
const auto test_leaf = [&](int leaf, const wp::vec3& q, auto take) {
    for (const wp::vec4* at = tree.data + ~leaf;; ++at) {
        const auto a = load(at);
        const int item = reference(a.w), point = item & 0x7fffffff;
        if (point != passed)
            take(wp::length_sq(wp::vec3(a.x, a.y, a.z) - q), 0.0f, 0.0f,
                 wp::cast<float, int>(point));
        if (item < 0)
            return;
    }
};
"""
)


# The nearest point to ``p`` within ``max_dist`` but the one of index ``skip``: as
# ``packed_tree_closest``, the index where that has the face, over a tree of points.
@wp.func_native(
    snippet=_POINT_LEAVES
    + _CLOSEST_HEAD
    + "#if defined(__CUDA_ARCH__)"
    + _CLOSEST_SHARED.replace("OWNER_LEAVES", "passed = from_owner(skip);")
    + "#else"
    + _CLOSEST_ALONE
    + "#endif\n"
)
def point_tree_closest(
    tree: wp.array[wp.vec4], p: wp.vec3, skip: wp.int32, max_dist: wp.float32
) -> wp.vec4: ...


@wp.func
def nearest_in_point_tree(
    tree: wp.array[wp.vec4], p: wp.vec3, skip: wp.int32, max_dist: wp.float32
) -> wp.int32:
    # ``point_tree_closest``'s index, ``-1`` for none.
    hit = point_tree_closest(tree, p, skip, max_dist)
    return wp.where(hit[0] >= 0.0, packed_tree_face(hit), -1)
