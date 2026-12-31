"""
ECL-CC connected components (init + single-pass CAS hook + pointer-jumping flatten).

Two variants over the same union-find core:

- the plain one (``ecl_init_parent`` / ``ecl_hook`` / ``ecl_flatten``) labels components from a CSR
  adjacency, one thread per node with the row's representative hoisted across it -- or, through
  ``ecl_hook_edges``, straight from an edge list, one thread per edge, with no CSR to build;
- the **parity** one (``ecl_init_parent_parity`` / ``ecl_hook_parity`` / ``ecl_flatten_parity``)
  carries a Z2 potential alongside the labelling, from a signed edge list, one thread per edge.
  See ``find_representative_parity`` for the packing that makes it work.
"""

from typing import Any

import warp as wp

from ordito.kernels.reduce import peer_counted_add
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})


@wp.func
def find_representative(parents: wp.array[wp.int32], v: wp.int32) -> wp.int32:
    parent = parents[v]
    if parent != v:
        child = v
        grandparent = parents[parent]
        while parent > grandparent:
            parents[child] = grandparent
            child = parent
            parent = grandparent
            grandparent = parents[parent]
    return parent


@wp.func
def ecl_hook_edge(parents: wp.array[wp.int32], rep_v: wp.int32, u: wp.int32) -> wp.int32:
    # ECL-CC hook: union the trees holding ``rep_v`` and ``u``, always pointing the larger root
    # at the smaller. The retry loop is unbounded but guaranteed to terminate: it continues from
    # the CAS return value (never re-running the find), and every failed CAS hands back a strictly
    # smaller root — parents are monotonically non-increasing — so max(rep_v, rep_u) strictly
    # decreases and is bounded below by 0. Returns the (possibly updated) representative of the
    # owning vertex so the caller can carry it across that vertex's remaining edges.
    rep_u = find_representative(parents, u)
    repeat = wp.bool(True)
    while repeat:
        repeat = wp.bool(False)
        if rep_v != rep_u:
            old = wp.int32(0)
            if rep_v < rep_u:
                old = wp.atomic_cas(parents, rep_u, rep_u, rep_v)
                if old != rep_u:
                    rep_u = old
                    repeat = wp.bool(True)
            else:
                old = wp.atomic_cas(parents, rep_v, rep_v, rep_u)
                if old != rep_v:
                    rep_v = old
                    repeat = wp.bool(True)
    return rep_v


@wp.func
def ecl_prehook_pair(parents: wp.array[wp.int32], a: wp.int32, b: wp.int32) -> None:
    # The pre-hook of one graph edge ``(a, b)``: point the larger node at the smaller, if that is
    # smaller than where it points already. Shared by ``ecl_init_parent_edges`` and every kernel
    # that forms its edges in the thread instead of reading an edge list (``selection``'s dual
    # graph across twins); see ``ecl_init_parent_edges`` for why it is load-bearing.
    if a != b:
        wp.atomic_min(parents, wp.max(a, b), wp.min(a, b))


@wp.func
def ecl_hook_pair(parents: wp.array[wp.int32], a: wp.int32, b: wp.int32) -> None:
    # The hook of one graph edge ``(a, b)``, from wherever the pre-hook left ``parents``: the
    # counterpart of ``ecl_prehook_pair``, shared the same way. A self-loop unions nothing.
    if a != b:
        ecl_hook_edge(parents, find_representative(parents, a), b)


@wp.kernel
def ecl_init_parent(
    offsets: wp.array[wp.int32], indices: wp.array[wp.int32], out_parents: wp.array[wp.int32]
) -> None:
    v = wp.int32(wp.tid())
    out_parents[v] = v
    start = offsets[v]
    end = offsets[v + 1]
    for j in range(start, end):
        u = indices[j]
        if u < v:
            out_parents[v] = u
            break


@wp.kernel
def ecl_hook(
    offsets: wp.array[wp.int32], indices: wp.array[wp.int32], parents: wp.array[wp.int32]
) -> None:
    # One thread per vertex; the larger-id endpoint owns each undirected edge, so every edge is
    # hooked exactly once. Fine for bounded-degree mesh graphs (a reversed star — hub id n-1 —
    # would serialize on the hub thread, but mesh degrees are ~6). ``rep_v`` is hoisted across
    # the row, ECL-CC's ``vstat`` carry.
    v = wp.int32(wp.tid())
    start = offsets[v]
    end = offsets[v + 1]
    rep_v = find_representative(parents, v)
    for j in range(start, end):
        u = indices[j]
        if v > u:
            rep_v = ecl_hook_edge(parents, rep_v, u)


@wp.kernel
def ecl_init_parent_edges(edges: wp.array2d[wp.int32], parents: wp.array[wp.int32]) -> None:
    # Edge-parallel counterpart of ``ecl_init_parent``, run over an identity ``parents`` before
    # ``ecl_hook_edges``: point each node at its smallest smaller neighbour. Like the CSR pre-hook
    # it changes no root -- every write points a node at a smaller node it shares an edge with --
    # and like it, it is load-bearing for the *cost*, not the answer. From a bare identity forest
    # the CAS hooks race on two shapes: a long cycle with sequential ids, where concurrent unions
    # grow parent chains as long as the cycle and every find walks them, and a hub vertex, where
    # every incident edge's CAS retries against the same root. One ``atomic_min`` per edge removes
    # both before a single CAS runs (``boundary_loops`` on two 65 536-edge rims, 16x; a
    # 40 960-spoke fan, 12x), for one extra launch on an ordinary mesh.
    e = wp.int32(wp.tid())
    ecl_prehook_pair(parents, edges[e, 0], edges[e, 1])


@wp.kernel
def ecl_init_parent_faces(faces: wp.array[wp.int32], parents: wp.array[wp.int32]) -> None:
    # ``ecl_init_parent_edges`` over a triangle's edges, formed in the thread from the flat face
    # buffer: the components are labelled by their smallest vertex whatever the multiplicity and
    # order of the unions, so the faces' own edges serve without an edge table, and two of a
    # triangle's three edges already join its corners. ``ecl_hook_faces`` hooks the same two.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    ecl_prehook_pair(parents, a, b)
    ecl_prehook_pair(parents, a, c)


# Node count from which a pre-hooked forest is compressed before the hook (``ecl_compress``).
# Python-scope only: callers compare a node count against it to decide whether to launch.
ECL_COMPRESS_FROM = 1 << 20


@wp.func
def ecl_compress_node(parents: wp.array[wp.int32], v: wp.int32) -> None:
    # ``ecl_compress`` of one node, shared with the kernels compressing two forests in one launch
    # (``kernels/selection.compress_mesh_regions``). The node climbs from grandparent to grandparent
    # and stores where it stands at every step, in its own entry alone: the threads climbing the
    # same chain read each other's progress, so a chain of thousands takes about its logarithm of
    # steps, where a path-halving search that stores its root at the end walked far more of it
    # (1.65 -> 0.53 ms over a 28 M-face scan's chains of 763 links on average).
    parent = parents[v]
    grandparent = parents[parent]
    while grandparent != parent:
        parents[v] = grandparent
        parent = grandparent
        grandparent = parents[parent]


@wp.kernel
def ecl_compress(parents: wp.array[wp.int32]) -> None:
    # Between the pre-hook and the hook: point every node at its current root. The pre-hook leaves
    # each node at its smallest smaller neighbour, which on a large mesh whose numbering wanders
    # strings the forest into long descending chains, and every hook's two finds then walk them --
    # on a 28 M-face scan the hook alone was 5.5x the whole compressed sequence. Every stored
    # parent is an ancestor, so no root changes: the labels are the same. Below
    # ``ECL_COMPRESS_FROM`` nodes the chains are short enough that the extra launch is most of what
    # it costs (a grid's, as long as its rows, break even near 300 k faces).
    ecl_compress_node(parents, wp.int32(wp.tid()))


@wp.kernel
def ecl_hook_edges(edges: wp.array2d[wp.int32], parents: wp.array[wp.int32]) -> None:
    # Edge-parallel hook over an ``(m, 2)`` edge list, from an identity ``parents``: the plain
    # variant's counterpart of ``ecl_hook_parity``, and the reason ``graph``'s edge-list entry point
    # needs no adjacency matrix. Building the CSR ``ecl_hook`` walks cost a triplet emission, a
    # ``bsr_from_triplets`` radix sort and its compaction -- most of the call -- only to hand every
    # edge back to this same ``ecl_hook_edge``. Each thread's retry loop exits only once its two
    # endpoints share a tree, so after this one launch the forest spans every edge.
    #
    # The answer is the CSR path's exactly, not merely the same partition: every union points the
    # larger root at the smaller, so each tree's root is its smallest node and ``ecl_flatten``
    # labels every component by its minimum node id whichever order the unions ran in. The
    # ``ecl_init_parent_edges`` pre-hook changes no root either, but it is not optional: it is what
    # keeps this launch cheap on long sequential cycles and on hub vertices (see there).
    #
    # Unlike ``ecl_hook``, there is no per-row owner to serialize on, so a hub vertex costs one
    # thread per incident edge rather than one thread walking them all.
    e = wp.int32(wp.tid())
    ecl_hook_pair(parents, edges[e, 0], edges[e, 1])


@wp.kernel
def ecl_hook_faces(faces: wp.array[wp.int32], parents: wp.array[wp.int32]) -> None:
    # ``ecl_hook_edges`` over the two triangle edges ``ecl_init_parent_faces`` pre-hooked, after it
    # has finished; the first corner's representative is carried across both.
    f = wp.int32(wp.tid())
    # A repeated corner is a self-loop, whose representatives already agree.
    a, b, c = corner_triple(faces, f)
    rep_a = ecl_hook_edge(parents, find_representative(parents, a), b)
    ecl_hook_edge(parents, rep_a, c)


@wp.kernel
def ecl_flatten(
    parents: wp.array[wp.int32], out_labels: wp.array[wp.int32], out_counts: wp.array[wp.int32]
) -> None:
    # Not in place (``out_labels`` aliasing ``parents``, one allocation fewer): a concurrent find's
    # path-halving store can land on a node after that node's thread stored its root, putting a
    # stale ancestor back in its label. Measured on CUDA: 31-43 components on a one-component mesh.
    #
    # ``out_counts``, a null descriptor or not, takes ``scatter.count_occurrences`` over the labels
    # written, for the component-size criteria (``repair.remove_small_components``' face counts,
    # ``points``' cluster outliers): each node counts itself into its own component as it resolves
    # the label, so the histogram is not a second launch reading the labels back. Integer atomics
    # through ``reduce.peer_counted_add``, so the counts are the same in any order. It arrives
    # zeroed.
    v = wp.int32(wp.tid())
    label = find_representative(parents, v)
    out_labels[v] = label
    if out_counts.shape[0] > 0:
        peer_counted_add(out_counts, label)


@wp.kernel
def ecl_flatten_root_flags(
    parents: wp.array[wp.int32], out_roots: wp.array[wp.int32], out_is_root: wp.array[wp.int32]
) -> None:
    # ``ecl_flatten`` plus a 0/1 flag on each component's root -- its smallest node, since every
    # union points the larger root at the smaller -- so an inclusive scan of the flags numbers the
    # components in ascending root order.
    h = wp.int32(wp.tid())
    root = find_representative(parents, h)
    out_roots[h] = root
    out_is_root[h] = wp.where(root == h, wp.int32(1), wp.int32(0))


@wp.func
def write_corner_component_rank(
    roots: wp.array[wp.int32],
    root_ranks: wp.array[wp.int32],
    h: wp.int32,
    out_corner_index: wp.array[wp.int32],
) -> tuple[wp.int32, wp.int32]:
    # Number corner ``h`` by its component and return ``(root, rank)``. ``root_ranks`` is
    # ``ecl_flatten_root_flags``' flags scanned in place (inclusive), so a root's entry less one is
    # its component's rank among the roots, in ascending root order: the new vertex numbering,
    # smallest root corner first. Shared by ``seams.scatter_corner_values`` and
    # ``repair.scatter_split_corners``, which differ in what they gather into the rank: a value
    # every corner writes, or a source vertex and position written from the root corner alone.
    root = roots[h]
    rank = root_ranks[root] - 1
    out_corner_index[h] = rank
    return root, rank


@wp.kernel
def count_component_roots(labels: wp.array[wp.int32], out_count: wp.array[wp.int32]) -> None:
    # The component count of an ``ecl_flatten`` labelling: every label is its component's smallest
    # node id, so a component is counted exactly once, at the node that names it. One conditional
    # atomic per component replaces ``unique_1d`` over the labels (a sort and a scan).
    v = wp.int32(wp.tid())
    if labels[v] == v:
        wp.atomic_add(out_count, 0, wp.int32(1))


@wp.func
def find_representative_parity(words: wp.array[wp.int32], v: wp.int32) -> tuple[wp.int32, wp.int32]:
    # Path-halving find that also accumulates a Z2 potential. ``words[x]`` packs both halves of the
    # union-find edge into ONE int32 — ``(parent << 1) | parity(x -> parent)`` — which is the whole
    # trick: a single 32-bit load or store moves parent and parity together, so the plain variant's
    # ``wp.atomic_cas`` hook still applies and its termination proof (parents monotonically
    # non-increasing; see ``ecl_hook_edge``) carries over unchanged, because the packed word is
    # monotone in the parent. Two separate arrays could not be CAS'd atomically.
    #
    # Returns ``(root, parity(v -> root))``. The compression store is the same benign race as in
    # ``find_representative``: ``grandparent`` stays an ancestor of ``child`` however the tree moves
    # under us, and on a consistent component the parity to a given ancestor is invariant, so the
    # written word is always valid — only possibly less compressed than it could be.
    word = words[v]
    parent = word >> 1
    parity = word & 1
    accumulated = wp.int32(0)
    child = v
    if parent != v:
        grandword = words[parent]
        grandparent = grandword >> 1
        grandparity = grandword & 1
        while parent > grandparent:
            words[child] = (grandparent << 1) | (parity ^ grandparity)
            accumulated = accumulated ^ parity
            child = parent
            parent = grandparent
            parity = grandparity
            grandword = words[parent]
            grandparent = grandword >> 1
            grandparity = grandword & 1
    return parent, accumulated ^ parity


@wp.func
def ecl_hook_edge_parity(
    words: wp.array[wp.int32], rep_v: wp.int32, parity_v: wp.int32, u: wp.int32, edge_sign: wp.int32
) -> wp.int32:
    # Parity-carrying mirror of ``ecl_hook_edge``: union the trees holding ``rep_v`` and ``u``,
    # larger root at the smaller, with the offset that keeps the potential consistent. Writing
    # ``p(x)`` for the parity from ``x`` to its root, the union must satisfy
    # ``p(rep_u) ^ p(rep_v) == parity_v ^ edge_sign ^ parity_u``, which is ``offset`` below.
    # Termination is the plain variant's argument verbatim — every failed CAS hands back a strictly
    # smaller root, so ``max(root_v, root_u)`` strictly decreases and is bounded below by 0.
    #
    # A component with contradictory signs (a Mobius band, in the orientation application) simply
    # takes whichever branch reached its roots first: the potential does not exist, so no assignment
    # is correct. Returns ``1`` when this edge is one of them: its endpoints were already joined,
    # under a common ancestor ``x`` the loop met, at parities ``p(v -> x) ^ p(u -> x)`` other than
    # ``edge_sign``. Parity to an ancestor never changes once joined (compression XORs the path), so
    # this is the edge's verdict under the final forest, and every other edge is a tree edge the
    # forest satisfies: the flags of all edges are exactly a re-test of the edges after the flatten.
    #
    # ``offset`` is masked to bit 0 because it is OR-ed into a word whose upper 31 bits are a node
    # id: an ``edge_sign`` outside {0, 1} would otherwise corrupt the *parent* half of the packed
    # word rather than only its parity, silently splitting a joined pair (sign 2 leaves the CAS a
    # no-op) or, for a negative sign, writing a parent of -1 that the next find reads out of
    # bounds. Both other terms are single bits already, read back from a packed word, so the edge
    # sign is the only way a wider value enters. The caller rejects such a sign under ``validate``;
    # this bounds the damage when that check is skipped.
    root_v = rep_v
    par_v = parity_v
    root_u = wp.int32(0)
    par_u = wp.int32(0)
    root_u, par_u = find_representative_parity(words, u)
    repeat = wp.bool(True)
    while repeat:
        repeat = wp.bool(False)
        if root_v != root_u:
            offset = (par_v ^ edge_sign ^ par_u) & 1
            if root_v < root_u:
                expected = root_u << 1
                old = wp.atomic_cas(words, root_u, expected, (root_v << 1) | offset)
                if old != expected:
                    root_u = old >> 1
                    par_u = par_u ^ (old & 1)
                    repeat = wp.bool(True)
            else:
                expected = root_v << 1
                old = wp.atomic_cas(words, root_v, expected, (root_u << 1) | offset)
                if old != expected:
                    root_v = old >> 1
                    par_v = par_v ^ (old & 1)
                    repeat = wp.bool(True)
    return wp.where(
        root_v == root_u and ((par_v ^ edge_sign ^ par_u) & 1) != 0, wp.int32(1), wp.int32(0)
    )


@wp.func
def parity_root_word(v: wp.int32) -> wp.int32:
    # Node ``v``'s packed word as its own root at parity 0: ``ecl_init_parent_parity``'s entry,
    # shared with the kernels that lay the forest down beside other work of the same launch
    # (``validation.face_pair_signs_and_roots``).
    return v << 1


@wp.kernel
def ecl_init_parent_parity(out_words: wp.array[wp.int32]) -> None:
    # Every node its own root at parity 0. The plain ``ecl_init_parent`` also pre-hooks each node
    # to its smallest neighbour, which needs the edge's sign and so would need a signed CSR; the
    # hook kernel below is edge-parallel and does the same work in one pass anyway.
    v = wp.int32(wp.tid())
    out_words[v] = parity_root_word(v)


@wp.kernel
def ecl_prehook_parity(
    edges: wp.array2d[wp.int32],
    signs: wp.array[wp.int32],
    node_count: wp.int32,
    words: wp.array[wp.int32],
) -> None:
    # ``ecl_init_parent_edges`` with parities, over ``ecl_init_parent_parity``'s forest: a word is
    # ordered by its parent first, so one ``atomic_min`` leaves a node at its smallest smaller
    # neighbour together with that edge's sign. A row ``ecl_hook_parity_checked`` would reject is
    # skipped, for that launch to report.
    e = wp.int32(wp.tid())
    low = wp.min(edges[e, 0], edges[e, 1])
    high = wp.max(edges[e, 0], edges[e, 1])
    sign = signs[e]
    if low >= 0 and low < high and high < node_count and (sign & 1) == sign:
        wp.atomic_min(words, high, (low << 1) | sign)


@wp.kernel
def ecl_compress_parity(words: wp.array[wp.int32]) -> None:
    # ``ecl_compress`` with parities: a node's word composed with its parent's at every step.
    v = wp.int32(wp.tid())
    word = words[v]
    above = words[word >> 1]
    while above >> 1 != word >> 1:
        word = above ^ (word & 1)
        words[v] = word
        above = words[word >> 1]


@wp.func
def ecl_hook_pair_parity(
    words: wp.array[wp.int32], a: wp.int32, b: wp.int32, edge_sign: wp.int32
) -> wp.int32:
    # The parity hook of one signed graph edge ``(a, b)``: ``ecl_hook_pair``'s counterpart, shared
    # by ``ecl_hook_parity`` and the kernels that form their signed edges in the thread
    # (``validation``'s orientation over the halfedge mates). A self-loop unions nothing. Returns
    # ``ecl_hook_edge_parity``'s contradiction flag, which for a self-loop is its sign (``p(a) ^
    # p(a)`` is ``0``: a degenerate face paired with itself across opposite halfedges); a caller
    # that only builds the forest drops it.
    violated = edge_sign & 1
    if a != b:
        rep_a = wp.int32(0)
        par_a = wp.int32(0)
        rep_a, par_a = find_representative_parity(words, a)
        violated = ecl_hook_edge_parity(words, rep_a, par_a, b, edge_sign)
    return violated


@wp.kernel
def ecl_hook_parity(
    edges: wp.array2d[wp.int32], signs: wp.array[wp.int32], words: wp.array[wp.int32]
) -> None:
    # One thread per signed edge; each thread's retry loop only exits once its two endpoints share
    # a tree, so after this single launch the forest spans every edge — no host convergence loop.
    e = wp.int32(wp.tid())
    ecl_hook_pair_parity(words, edges[e, 0], edges[e, 1], signs[e])


@wp.kernel
def ecl_hook_parity_flagged(
    edges: wp.array2d[wp.int32],
    signs: wp.array[wp.int32],
    words: wp.array[wp.int32],
    out_conflict: wp.array[wp.int32],
) -> None:
    # ``ecl_hook_parity`` that also raises ``out_conflict[0]`` on an edge the forest contradicts
    # (``ecl_hook_edge_parity``), for a caller asking whether the potential exists: no flatten and
    # no second pass over the edges re-testing them.
    e = wp.int32(wp.tid())
    if ecl_hook_pair_parity(words, edges[e, 0], edges[e, 1], signs[e]) != 0:
        out_conflict[0] = wp.int32(1)


@wp.kernel
def ecl_flatten_parity(
    words: wp.array[wp.int32], out_labels: wp.array[wp.int32], out_parity: wp.array[wp.int32]
) -> None:
    # ``out_labels`` may be a null descriptor (shape 0) for a caller that wants the parity alone.
    v = wp.int32(wp.tid())
    root = wp.int32(0)
    parity = wp.int32(0)
    root, parity = find_representative_parity(words, v)
    if out_labels.shape[0] > 0:
        out_labels[v] = root
    out_parity[v] = parity


# Boruvka's minimum spanning forest by integer atomics, shared by ``validation``'s signed forest
# (an edge's key its row) and ``points``' normal graph (an edge's key its packed weight and slot):
# each round every component root takes its lightest outgoing edge by ``atomic_min`` and hooks
# across it, then every node relabels to its root.


@wp.func
def forest_root(parents: wp.array[wp.int32], v: wp.int32) -> wp.int32:
    # ``v``'s root by path halving: a concurrent halving writes an ancestor over an ancestor, so
    # the trees race but the roots do not.
    x = v
    p = parents[x]
    while p != x:
        grandparent = parents[p]
        parents[x] = grandparent
        x = grandparent
        p = parents[x]
    return x


@wp.func
def boruvka_hook_parent(r: wp.int32, other: wp.int32, other_key: Any, key: Any) -> wp.int32:
    # The parent root ``r`` hooks onto across its lightest outgoing edge ``key``, which reaches the
    # component rooted at ``other`` (whose own lightest edge is ``other_key``), or ``-1`` when ``r``
    # stays a root: two roots that chose the same edge (the only cycle distinct keys allow) would
    # hook onto each other, so the smaller stays.
    if other_key == key and r < other:
        return wp.int32(-1)
    return other
