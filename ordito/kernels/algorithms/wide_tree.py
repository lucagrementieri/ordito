"""
A mesh's BVH with eight children a node, for tracing millions of rays (CUDA).

``kernels/algorithms/packed_tree.py`` lays Warp's binary tree out so that a step reads 64 bytes for
two boxes. A long walk over it is still some forty steps, and on a large mesh every one of them
misses the cache. Here a node is 80 bytes for eight children (Ylitie, Karras & Laine 2017): their
boxes in 8 bits a plane, on a grid of the node's own, outside what they hold. A ray takes a third of
the steps, and the nodes of ``lucy`` 0.24 GB in place of 1.8.

**Layout.** Row 0 of the buffer holds the row the nodes start at. From row ``FACES_AT`` on come the
faces, three rows each as ``packed_tree`` writes them, a node's consecutive. A node is

    lower x, y, z of its box; the grid's three exponents and a mask of the slots that hold nodes
    its first child node; its first face; a byte a slot saying what is there
    the lower x and y, lower z and upper x, upper y and z of the eight boxes, a byte each

A slot's byte is 0 where nothing is; ``32 + 24 + slot`` for a node, those of a node following each
other in the order of their slots; and for up to three faces ``first of them | 32, 96 or 224``.
Slots are assigned so that a ray meets them roughly in the order ``slot ^ octant``.

**Build**, three launches:

- ``list_treelets`` copies the nodes of Warp's tree over more than ``TREELET_FACES`` faces and lists
  the subtrees under them;
- ``solve_treelets`` builds each of those again from the top by the surface area heuristic, down to
  single faces, and finds the cheapest way to cut every subtree into one to seven nodes or leaves
  (the paper's dynamic program), climbing to the root with it: a node's costs need its children's;
- ``emit_wide_nodes`` writes the wide nodes from the root down, threads taking them as they are
  listed.

``wide_tree_hits`` and ``wide_tree_nearest`` walk it, with ``packed_tree``'s triangle test, so a
ray's distance is ``wp.mesh_query_ray``'s bit for bit; of two faces at one distance another may be
named.

The build is 0.9 ms at 5 k faces, 2.4 at 0.87 M and 47 at 28 M, some 9.8 faces and 7.5 children a
node. Walks from every vertex, against the packed binary tree: any hit 0.59-0.73x on ``bunny`` to
``dragon`` and 0.41x on ``lucy``, nearest 0.70-0.83x and 0.52x (2026-12-29, RTX 5090; from how many
rays on a whole call gains is beside ``_common.ray_tree``). Its nodes or faces in depth-first order,
or nodes padded to 96 or 128 bytes, trace alike to 1 %: the walk does not wait for its loads.
"""

import warp as wp

from ordito.kernels.algorithms.packed_tree import (
    BUILD_HEAD,
    NODE_MAP,
    RAY_FACE_TEST,
    RAY_SETUP,
    STORE_FACE,
)
from ordito.kernels.array import declare_block_dims

wp.set_module_options({"enable_backward": False})

# ``wp.vec4`` rows a node takes, and the first the faces do.
NODE_ROWS = 5
FACES_AT = 1

# The subtrees built again, in faces; more than 32 gained nothing (2026-12-29).
TREELET_FACES = 32
# The launches' threads, taking work off a list until it is empty, and their blocks' width.
TREELET_THREADS = 1 << 16
EMIT_THREADS = 1 << 15
BUILD_BLOCK = 128

# What the build counts, a word each: the treelets listed and taken; whether it gave up; the nodes
# listed (past the root), finished and taken; the faces placed.
LISTED = 0
TAKEN = 1
FAILED = 2
NODES_LISTED = 3
NODES_DONE = 4
NODES_TAKEN = 5
FACES_PLACED = 6
COUNTS = 7
# What ``FAILED`` holds, not 1, for a tree whose subtrees are not runs of its faces: cuBQL's.
NOT_LINEAR = 2

# The price of a step into a node, against that of a face's test, per unit of area. From half to
# twice this ratio the trees trace alike.
_NODE_COST = 1.0
_FACE_COST = 0.3

# A binary node's row, here and in ``packed_tree``: both children's boxes and references, then, in
# the last row's third component, how the cheapest cuts of its subtree divide: for ``j`` roots from
# 2 to 8, three bits saying how many go to its first child (0: ``j - 1`` roots are as good), and a
# bit saying that one root is best a leaf. A reference is a row, or ``~face`` for a single face.
_CUTS = """
constexpr int LEAF_BIT = 1 << 21;
const auto half_area = [](const wp::vec3& d) { return d[0] * d[1] + d[1] * d[2] + d[2] * d[0]; };
// The least costs of cutting a subtree into at most 1 to 7 roots, from its children's.
const auto cut = [](const float* a, const float* b, float area, int count, float* least) {
    int code = 0;
    float whole = 0.0f, dist[9];
    for (int j = 2; j <= 8; ++j) {
        dist[j] = FLT_MAX;
        int best = 1;
        for (int k = wp::max(1, j - 7); k <= wp::min(7, j - 1); ++k) {
            const float cost = a[k - 1] + b[j - k - 1];
            if (cost < dist[j]) {
                dist[j] = cost;
                best = k;
            }
        }
        code |= best << (3 * (j - 2));
    }
    whole = dist[8] + area * NODE_COST;
    if (count <= 3 && area * (float)count * FACE_COST < whole) {
        whole = area * (float)count * FACE_COST;
        code |= LEAF_BIT;
    }
    least[0] = whole;
    for (int j = 2; j <= 7; ++j) {
        if (dist[j] < least[j - 2]) {
            least[j - 1] = dist[j];
        } else {
            least[j - 1] = least[j - 2];
            code &= ~(7 << (3 * (j - 2)));
        }
    }
    return code;
};
""".replace("NODE_COST", f"{_NODE_COST}f").replace("FACE_COST", f"{_FACE_COST}f")


_LIST = (
    "#if defined(__CUDA_ARCH__)"
    + BUILD_HEAD
    + NODE_MAP
    + """
if (paired) {
    counts.data[FAILED] = NOT_LINEAR;
    return;
}
const auto count_of = [&](int k) {
    const int first = first_of(k);
    while (!lower_of(k).b)
        k = (int)upper_of(k).i;
    return (int)upper_of(k).i - first;
};
const auto refer = [&](int k, int parent) {
    const int first = first_of(k), count = count_of(k);
    if (count == 1)
        return ~bvh.primitive_indices[first];
    int row = first + 1;
    if (count <= TREELET) {
        treelets.data[atomicAdd(counts.data + LISTED, 1)] = wp::vec2i(first, count);
    } else {
        row = row_of(k);
        if (lower_of(k).b)
            counts.data[FAILED] = 1;
    }
    parents.data[row] = parent;
    return row;
};
if (i == 0)
    out_tree.data[0] = wp::vec4(bits(refer(root, 0)), 0.0f, 0.0f, 0.0f);
if (i < nodes && !lower_of(i).b && count_of(i) > TREELET) {
    const int row = row_of(i);
    write_node(i, [&](int k) { return refer(k, row); });
}
#endif
"""
)


def _snippet(source: str) -> str:
    """``source`` with this module's constants written in."""
    names = {
        "TREELET": TREELET_FACES, "LISTED": LISTED, "TAKEN": TAKEN, "FAILED": FAILED,
        "NODES_LISTED": NODES_LISTED, "NODES_DONE": NODES_DONE, "NODES_TAKEN": NODES_TAKEN,
        "FACES_PLACED": FACES_PLACED, "FACES_AT": FACES_AT, "NODE_ROWS": NODE_ROWS,
        "NOT_LINEAR": NOT_LINEAR,
    }  # fmt: skip
    return "".join(f"\n#define {k} {v}" for k, v in names.items()) + (
        "\n" + source + "".join(f"\n#undef {k}" for k in names) + "\n"
    )


@wp.func_native(_snippet(_LIST))
def list_node(
    mesh_id: wp.uint64,
    i: wp.int32,
    padded: wp.bool,
    parents: wp.array[wp.int32],
    treelets: wp.array[wp.vec2i],
    counts: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def list_treelets(
    mesh_id: wp.uint64,
    parents: wp.array[wp.int32],
    treelets: wp.array[wp.vec2i],
    counts: wp.array[wp.int32],
    out_tree: wp.array[wp.vec4],
) -> None:
    # A thread a node of Warp's tree, ``2 * n_faces``. It gives up on a cuBQL tree, whose subtrees
    # are not runs of its faces.
    list_node(mesh_id, wp.int32(wp.tid()), True, parents, treelets, counts, out_tree)


# A treelet's thread: every split of its faces along each axis by their boxes' centres is priced as
# (area times faces) summed over the two sides, and the cheapest taken. The faces are sorted along
# the three axes once and each split parts the three orders stably. The nodes lie in preorder from
# row ``first + 1``, so read backwards they give every node its children's costs before its own.
#
# Then it climbs. Of the two threads that reach a node the first leaves its costs in ``costs`` and
# stops; a sibling that is one face has no thread and is priced where it is met.
_SOLVE = (
    "#if defined(__CUDA_ARCH__)"
    + BUILD_HEAD
    + _CUTS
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
const auto area = [&](const float* b) {
    return half_area(wp::vec3(b[3] - b[0], b[4] - b[1], b[5] - b[2]));
};
float after[TREELET];  // the area of the faces from a slot on
// A node's area and faces, and each child's node, or -1 and its area for a face.
float size[TREELET], face_size[TREELET][2];
uint8_t faces_in[TREELET];
int8_t child_of[TREELET][2];
uint8_t held_lo[TREELET], held_hi[TREELET], held_at[TREELET];
int held = 0, lo = 0, hi = count, at = 1;
{
    float b[6];
    clear(b);
    for (int s = 0; s < count; ++s)
        grow(b, box[s]);
    size[1] = area(b);
}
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
    faces_in[at] = (uint8_t)(hi - lo);
    for (int c = 0; c < 2; ++c) {
        clear(child[c]);
        for (int s = bound[c]; s < bound[c + 1]; ++s)
            grow(child[c], box[order[0][s]]);
        const bool single = bound[c + 1] - bound[c] == 1;
        ref[c] = single ? ~bvh.primitive_indices[first + order[0][bound[c]]] : first + child_at[c];
        child_of[at][c] = single ? -1 : (int8_t)child_at[c];
        (single ? face_size[at][c] : size[child_at[c]]) = area(child[c]);
    }
    const float *a = child[0], *b = child[1];
    wp::vec4* const row = tree.data + 4 * (first + at);
    row[0] = wp::vec4(below(a[0]), above(a[3]), below(a[1]), above(a[4]));
    row[1] = wp::vec4(below(b[0]), above(b[3]), below(b[1]), above(b[4]));
    row[2] = wp::vec4(below(a[2]), above(a[5]), below(b[2]), above(b[5]));
    row[3] = wp::vec4(bits(ref[0]), bits(ref[1]), 0.0f, 0.0f);
    if (ref[0] >= 0 && ref[1] >= 0) {
        held_lo[held] = (uint8_t)middle;
        held_hi[held] = (uint8_t)hi;
        held_at[held++] = (uint8_t)child_at[1];
    }
    if (ref[0] >= 0) {
        hi = middle;
        at = child_at[0];
    } else if (ref[1] >= 0) {
        lo = middle;
        at = child_at[1];
    } else {
        if (held == 0)
            break;
        --held;
        lo = held_lo[held];
        hi = held_hi[held];
        at = held_at[held];
    }
}
float least[TREELET][7], one[2][7];
for (int k = count - 1; k > 0; --k) {
    const float* side[2];
    for (int c = 0; c < 2; ++c) {
        side[c] = one[c];
        if (child_of[k][c] >= 0) {
            side[c] = least[child_of[k][c]];
        } else {
            for (int j = 0; j < 7; ++j)
                one[c][j] = face_size[k][c] * FACE_COST;
        }
    }
    tree.data[4 * (first + k) + 3][2] = bits(cut(side[0], side[1], size[k], faces_in[k], least[k]));
}
float own[7], other[7];
for (int j = 0; j < 7; ++j)
    own[j] = least[1][j];
int row = first + 1;
while (true) {
    const int parent = parents.data[row];
    if (parent == 0)
        return;
    const float4* const at_parent = (const float4*)(tree.data + 4 * parent);
    const float4 a = at_parent[0], b = at_parent[1], z = at_parent[2], refs = at_parent[3];
    const int left = wp::cast<int, float>(refs.x), right = wp::cast<int, float>(refs.y);
    const bool first_side = left == row;
    const int sibling = first_side ? right : left;
    if (sibling < 0) {
        const wp::vec3 d = first_side ? wp::vec3(b.y - b.x, b.w - b.z, z.w - z.z)
                                      : wp::vec3(a.y - a.x, a.w - a.z, z.y - z.x);
        for (int j = 0; j < 7; ++j)
            other[j] = half_area(d) * FACE_COST;
    } else {
        for (int j = 0; j < 7; ++j)
            costs.data[7 * row + j] = own[j];
        __threadfence();
        if (atomicExch(arrived.data + parent, 1) == 0)
            return;
        __threadfence();
        for (int j = 0; j < 7; ++j)
            other[j] = __ldcg(costs.data + 7 * sibling + j);
    }
    const wp::vec3 lower(wp::min(a.x, b.x), wp::min(a.z, b.z), wp::min(z.x, z.z));
    const wp::vec3 upper(wp::max(a.y, b.y), wp::max(a.w, b.w), wp::max(z.y, z.w));
    float up[7];
    const int code = cut(
        first_side ? own : other, first_side ? other : own, half_area(upper - lower), 1 << 20, up
    );
    tree.data[4 * parent + 3][2] = bits(code);
    for (int j = 0; j < 7; ++j)
        own[j] = up[j];
    row = parent;
}
#endif
"""
).replace("FACE_COST", f"{_FACE_COST}f")


@wp.func_native(_snippet(_SOLVE))
def solve_treelet(
    mesh_id: wp.uint64,
    first: wp.int32,
    count: wp.int32,
    padded: wp.bool,
    parents: wp.array[wp.int32],
    arrived: wp.array[wp.int32],
    costs: wp.array[wp.float32],
    tree: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def solve_treelets(
    mesh_id: wp.uint64,
    treelets: wp.array[wp.vec2i],
    parents: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    arrived: wp.array[wp.int32],
    costs: wp.array[wp.float32],
    tree: wp.array[wp.vec4],
) -> None:
    # Every treelet listed, a thread taking the next off the list until none is left, so none waits
    # on a neighbour's long one. ``arrived`` comes zeroed.
    total = counts[LISTED]
    taken = wp.atomic_add(counts, TAKEN, 1)
    while taken < total:
        treelet = treelets[taken]
        solve_treelet(mesh_id, treelet[0], treelet[1], True, parents, arrived, costs, tree)
        taken = wp.atomic_add(counts, TAKEN, 1)


# A thread takes the next wide node, waits for whoever lists it to say which binary node it stands
# for, and writes it. A node is finished only once its children are counted, so when as many are
# finished as were listed (read in that order) there will be no more. The thread that lists a node
# is running, never waiting, so the wait ends.
_EMIT = (
    """
#if defined(__CUDA_ARCH__)
"""
    + STORE_FACE
    + _CUTS
    + """
const wp::Mesh& mesh = *(const wp::Mesh*)mesh_id;
const auto word = [](float x) { return wp::cast<int, float>(x); };
const auto row_at = [&](int row, int k) { return __ldg((const float4*)(tree.data + 4 * row + k)); };
int* const count_of = counts.data;
const int n_faces = tree.shape[0] / 4, capacity = todo.shape[0];
const int nodes_at = FACES_AT + 3 * n_faces;
struct Part {
    wp::vec3 lower, upper;
    int ref, roots;
};
if (count_of[FAILED] != 0)
    return;
while (true) {
    const int node = atomicAdd(count_of + NODES_TAKEN, 1);
    int from = node == 0 ? word(tree.data[0][0]) : 0;
    while (from == 0) {
        if (node < capacity)
            from = __ldcg(todo.data + node);
        if (from == 0) {
            const int done = __ldcg(count_of + NODES_DONE);
            __threadfence();
            if (done == __ldcg(count_of + NODES_LISTED) + 1 || __ldcg(count_of + FAILED) != 0)
                return;
        }
    }
    Part part[8];
    // The two children of binary node ``row``, over at most ``roots`` roots.
    const auto split = [&](int row, int roots, Part& left, Part& right) {
        const float4 a = row_at(row, 0), b = row_at(row, 1), z = row_at(row, 2), c = row_at(row, 3);
        const int to_left = (word(c.z) >> (3 * (roots - 2))) & 7;
        left = { wp::vec3(a.x, a.z, z.x), wp::vec3(a.y, a.w, z.y), word(c.x), to_left };
        right = { wp::vec3(b.x, b.z, z.z), wp::vec3(b.y, b.w, z.w), word(c.y), roots - to_left };
    };
    split(from, 8, part[0], part[1]);
    int parts = 2;
    const wp::vec3 lower = wp::min(part[0].lower, part[1].lower);
    const wp::vec3 upper = wp::max(part[0].upper, part[1].upper);
    // Each part's faces, where it is a leaf.
    int face[8][3], faces_in[8];
    for (int k = 0; k < parts; ++k) {
        faces_in[k] = 0;
        while (part[k].ref >= 0) {
            const int code = word(row_at(part[k].ref, 3).z);
            int roots = part[k].roots;
            while (roots > 1 && ((code >> (3 * (roots - 2))) & 7) == 0)
                --roots;
            if (roots > 1) {
                split(part[k].ref, roots, part[k], part[parts]);
                ++parts;
                continue;
            }
            if (code & LEAF_BIT) {
                int open = part[k].ref;
                while (open >= 0) {
                    const float4 c = row_at(open, 3);
                    const int a = word(c.x), b = word(c.y);
                    if (a < 0)
                        face[k][faces_in[k]++] = ~a;
                    if (b < 0)
                        face[k][faces_in[k]++] = ~b;
                    open = a >= 0 ? a : b;
                }
            }
            break;
        }
        if (part[k].ref < 0) {
            face[k][0] = ~part[k].ref;
            faces_in[k] = 1;
        }
    }
    // Slots by the least sum of ``(centre) . (the slot's octant)``, greedily.
    int in_slot[8];
    for (int s = 0; s < 8; ++s)
        in_slot[s] = -1;
    const wp::vec3 middle = lower + upper;
    unsigned placed = 0;
    for (int turn = 0; turn < parts; ++turn) {
        float least = FLT_MAX;
        int which = -1, where = 0;
        for (int k = 0; k < parts; ++k) {
            if (placed >> k & 1u)
                continue;
            const wp::vec3 d = part[k].lower + part[k].upper - middle;
            for (int s = 0; s < 8; ++s) {
                const float cost
                    = (s & 4 ? -d[0] : d[0]) + (s & 2 ? -d[1] : d[1]) + (s & 1 ? -d[2] : d[2]);
                if (in_slot[s] < 0 && (which < 0 || cost < least)) {
                    least = cost;
                    which = k;
                    where = s;
                }
            }
        }
        in_slot[where] = which;
        placed |= 1u << which;
    }
    int inner = 0, held = 0;
    for (int k = 0; k < parts; ++k) {
        inner += faces_in[k] == 0;
        held += faces_in[k];
    }
    const int child = inner > 0 ? atomicAdd(count_of + NODES_LISTED, inner) + 1 : 0;
    const int first = held > 0 ? atomicAdd(count_of + FACES_PLACED, held) : 0;
    const wp::vec3 extent = upper - lower;
    if (child + inner > capacity || !(wp::dot(extent, extent) < FLT_MAX)) {
        count_of[FAILED] = 1;
        return;
    }
    union {
        float4 row[NODE_ROWS];
        float value[4 * NODE_ROWS];
        int words[4 * NODE_ROWS];
        uint8_t bytes[16 * NODE_ROWS];
    } out;
    for (int k = 0; k < 4 * NODE_ROWS; ++k)
        out.words[k] = 0;
    // The grid: a power of two a step, the box under 254 of them, a thousandth of one to spare on
    // each side of a plane for the rounding of the walk's own arithmetic within the node.
    float per_step[3];
    for (int x = 0; x < 3; ++x) {
        const int exponent = wp::max(1, ((word(extent[x] * (1.0f / 254.0f)) >> 23) & 255) + 1);
        out.value[x] = lower[x];
        out.bytes[12 + x] = (uint8_t)exponent;
        per_step[x] = wp::cast<float, int>((254 - exponent) << 23);
    }
    out.words[4] = child;
    out.words[5] = first;
    int nodes_before = 0, faces_before = 0;
    for (int s = 0; s < 8; ++s) {
        const int k = in_slot[s];
        if (k < 0) {
            for (int x = 0; x < 3; ++x)
                out.bytes[32 + 8 * x + s] = 255;
            continue;
        }
        for (int x = 0; x < 3; ++x) {
            const float lo = floorf((part[k].lower[x] - lower[x]) * per_step[x] - 1.0e-3f);
            const float hi = ceilf((part[k].upper[x] - lower[x]) * per_step[x] + 1.0e-3f);
            out.bytes[32 + 8 * x + s] = (uint8_t)wp::max(lo, 0.0f);
            out.bytes[56 + 8 * x + s] = (uint8_t)wp::min(hi, 255.0f);
        }
        if (faces_in[k] == 0) {
            out.bytes[15] |= (uint8_t)(1 << s);
            out.bytes[24 + s] = (uint8_t)(32 | (24 + s));
            todo.data[child + nodes_before++] = part[k].ref;
            continue;
        }
        out.bytes[24 + s] = (uint8_t)((((1 << faces_in[k]) - 1) << 5) | faces_before);
        for (int t = 0; t < faces_in[k]; ++t) {
            wp::vec3 p[3];
            for (int c = 0; c < 3; ++c)
                p[c] = mesh.points.data[mesh.indices.data[3 * face[k][t] + c]];
            wp::vec4* const to = out_wide.data + FACES_AT + 3 * (first + faces_before++);
            store_face(to, p, face[k][t], false);
        }
    }
    float4* const at = (float4*)(out_wide.data + nodes_at) + NODE_ROWS * node;
    for (int k = 0; k < NODE_ROWS; ++k)
        at[k] = out.row[k];
    if (node == 0)
        out_wide.data[0] = wp::vec4(bits(nodes_at), 0.0f, 0.0f, 0.0f);
    __threadfence();
    atomicAdd(count_of + NODES_DONE, 1);
}
#endif
"""
)


@wp.func_native(_snippet(_EMIT))
def emit_nodes(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    counts: wp.array[wp.int32],
    todo: wp.array[wp.int32],
    out_wide: wp.array[wp.vec4],
) -> None: ...


@wp.kernel
def emit_wide_nodes(
    mesh_id: wp.uint64,
    tree: wp.array[wp.vec4],
    counts: wp.array[wp.int32],
    todo: wp.array[wp.int32],
    out_wide: wp.array[wp.vec4],
) -> None:
    # ``todo`` comes zeroed, an entry a node there is room for. ``counts[FAILED]`` is set where the
    # tree cannot be written: more nodes than that, a box that is not finite, or more than
    # ``TREELET_FACES`` faces in one of Warp's leaves.
    emit_nodes(mesh_id, tree, counts, todo, out_wide)


# The walk, ``{found}`` saying what a hit nearer than ``best`` does and ``{result}`` what the end
# returns. ``group`` is the nodes still to visit under one parent: its first child node, and the
# slots left (the high byte, in the order the ray takes them) above the mask of all of them.
#
# A plane is decoded in the ray's parameter: off by a few roundings of its own distance, which the
# factor on the far side covers, and of the node's extent, which the grid's spare does.
#
# The nodes are a loop of their own that pops too, and a ray leaves it with faces to test: with the
# pop after the faces a nearest-hit walk took 1.12x of the binary one instead of 0.8x (2026-12-29).
_WALK = (
    """
{start}
#if defined(__CUDA_ARCH__)
const auto load = [](const wp::vec4* at) {{ return __ldg((const float4*)at); }};
const auto reference = [](float x) {{ return wp::cast<int, float>(x); }};
const auto word = [](float x) {{ return (unsigned)wp::cast<int, float>(x); }};
float best = max_t;
"""
    + RAY_SETUP
    + """
const wp::vec4* const nodes = tree.data + reference(load(tree.data).x);
const wp::vec4* const faces = tree.data + FACES_AT;
const bool back_x = rx < 0.0f, back_y = ry < 0.0f, back_z = rz < 0.0f;
const unsigned octant = 7u - ((back_x ? 4u : 0u) | (back_y ? 2u : 0u) | (back_z ? 1u : 0u));
constexpr unsigned MASK = 0x00FFFFFFu;
uint2 stack[32];
int held = 0;
uint2 group = make_uint2(0u, 0x80000000u);
while (true) {{
    unsigned first, hits;
    while (true) {{
        const unsigned bit = 31u - __clz(group.y);
        const unsigned before = group.y & ~(0xFFFFFFFFu << ((bit - 24u) ^ octant));
        const wp::vec4* const at = nodes + NODE_ROWS * (size_t)(group.x + __popc(before & 255u));
        group.y &= ~(1u << bit);
        if (group.y > MASK)
            stack[held++] = group;
        const float4 a = load(at), b = load(at + 1), c = load(at + 2), d = load(at + 3);
        const float4 e = load(at + 4);
        const unsigned grid = word(a.w);
        const float qx = wp::cast<float, int>((int)((grid & 255u) << 23)) * rx;
        const float qy = wp::cast<float, int>((int)((grid >> 8 & 255u) << 23)) * ry;
        const float qz = wp::cast<float, int>((int)((grid >> 16 & 255u) << 23)) * rz;
        const float px = (a.x - ox) * rx, py = (a.y - oy) * ry, pz = (a.z - oz) * rz;
        hits = 0u;
        for (int half = 0; half < 2; ++half) {{
            const unsigned tags = word(half ? b.w : b.z);
            const unsigned lx = word(half ? c.y : c.x), ly = word(half ? c.w : c.z);
            const unsigned lz = word(half ? d.y : d.x), hx = word(half ? d.w : d.z);
            const unsigned hy = word(half ? e.y : e.x), hz = word(half ? e.w : e.z);
            const unsigned inner = ((tags & (tags << 1) & 0x10101010u) >> 4) * 255u;
            const unsigned shift = (tags ^ (octant * 0x01010101u & inner)) & 0x1F1F1F1Fu;
            const unsigned count = tags >> 5 & 0x07070707u;
            const unsigned nx = back_x ? hx : lx, fx = back_x ? lx : hx;
            const unsigned ny = back_y ? hy : ly, fy = back_y ? ly : hy;
            const unsigned nz = back_z ? hz : lz, fz = back_z ? lz : hz;
            for (int k = 0; k < 32; k += 8) {{
                const float in = fmaxf(
                    fmaxf((float)(nx >> k & 255u) * qx + px, (float)(ny >> k & 255u) * qy + py),
                    fmaxf((float)(nz >> k & 255u) * qz + pz, 0.0f)
                );
                const float out = fminf(
                    fminf((float)(fx >> k & 255u) * qx + px, (float)(fy >> k & 255u) * qy + py),
                    fminf((float)(fz >> k & 255u) * qz + pz, best)
                );
                if (in <= out * 1.0000008f)
                    hits |= (count >> k & 255u) << (shift >> k & 255u);
            }}
        }}
        group = make_uint2(word(b.x), (hits & ~MASK) | grid >> 24);
        first = word(b.y);
        hits &= MASK;
        if (hits != 0u)
            break;
        if (group.y <= MASK) {{
            if (held == 0)
                return {result};
            group = stack[--held];
        }}
    }}
    do {{
        const unsigned bit = 31u - __clz(hits);
        hits &= ~(1u << bit);
        const wp::vec4* const at = faces + 3 * (size_t)(first + bit);
"""
    + RAY_FACE_TEST
    + """
    }} while (hits != 0u);
    if (group.y <= MASK) {{
        if (held == 0)
            return {result};
        group = stack[--held];
    }}
}}
#else
return {result};
#endif
"""
)


# ``packed_tree.packed_tree_hits``, over this layout.
@wp.func_native(_snippet(_WALK.format(start="", found="return true;", result="false")))
def wide_tree_hits(
    tree: wp.array[wp.vec4], origin: wp.vec3, direction: wp.vec3, max_t: wp.float32
) -> wp.bool: ...


# ``packed_tree.packed_tree_nearest``, over this layout.
@wp.func_native(
    _snippet(
        _WALK.format(
            start="wp::vec4 hit(-1.0f, 0.0f, 0.0f, 0.0f);",
            found="best = t; hit = wp::vec4(t, U * rcp_det, V * rcp_det, a.w);",
            result="hit",
        )
    )
)
def wide_tree_nearest(
    tree: wp.array[wp.vec4], origin: wp.vec3, direction: wp.vec3, max_t: wp.float32
) -> wp.vec4: ...


def _declare_block_dims() -> None:
    """Declare the build's launch width for ``ordito.precompile``."""
    declare_block_dims(__name__, (BUILD_BLOCK,))


_declare_block_dims()
