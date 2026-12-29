"""
A solid's topology passes: duplicate edges, pinched fans, short and colinear edges, thin faces.

The Manifold library's topology cleanup (``edge_op.cpp``) (Apache-2.0,
https://github.com/elalish/manifold, v4.0.0; Copyright 2021 The Manifold Authors):
``CleanupTopology`` splits duplicate edges apart and separates pinched vertex fans, each pass
flagging its edges in parallel and editing them serially in flag order;
``RemoveDegenerates`` (``remove_degenerates``) then collapses short and colinear edges and swaps
or splits degenerate triangles in one serial pass, as Manifold runs it; and the kept vertices and
faces are compacted. The v3.5.5 passes (``SimplifyTopology``: ``collapse_flagged``,
``swap_flagged``) stay for ``remesh`` (``ordito._solid.simplify_topology``).

The whole module builds unfused (``fuse_fp``), as ``kernels/algorithms/solid`` does.
"""

import warp as wp

from ordito.kernels import polyline as kernel_polyline
from ordito.kernels.algorithms.solid import pseudo_normal, safe_normalize, same_face
from ordito.kernels.array import append_slot
from ordito.kernels.halfedge import halfedge_next, halfedge_prev
from ordito.kernels.predicates import project

wp.set_module_options({"enable_backward": False, "fuse_fp": False})


# -- topology simplification (``edge_op.cpp``) -----------------------------------------------------


@wp.struct
class HalfedgeMesh:
    """The result as Manifold's ``Halfedges`` with its per-triangle references, grown in place."""

    start: wp.array[wp.int32]
    pair: wp.array[wp.int32]
    tri_mesh: wp.array[wp.int32]
    tri_coplanar: wp.array[wp.int32]
    tri_normal: wp.array[wp.vec3d]
    # Each triangle's face in the mesh a solid was built from (Manifold's ``triRef.faceID`` as
    # ordito uses it), or empty where nothing reads it back.
    tri_source: wp.array[wp.int32]
    pos: wp.array[wp.vec3d]
    # [halfedge count, vertex count, halfedge capacity, vertex capacity]
    sizes: wp.array[wp.int32]
    # Per vertex, set where an edit changed a triangle around it since ``remove_degenerates``
    # listed its candidates; empty everywhere else, and then nothing is marked.
    dirty: wp.array[wp.int32]


@wp.func
def hm_end(m: HalfedgeMesh, h: wp.int32) -> wp.int32:
    return m.start[halfedge_next(h)]


@wp.func
def hm_copy_source(m: HalfedgeMesh, to_tri: wp.int32, from_tri: wp.int32) -> None:
    # A triangle taking another's ``triRef`` takes its source face too, where sources are kept.
    if m.tri_source.shape[0] > 0:
        m.tri_source[to_tri] = m.tri_source[from_tri]


@wp.func
def hm_mark(m: HalfedgeMesh, tri: wp.int32) -> None:
    # Mark the vertices of a triangle about to change, or just changed.
    if m.dirty.shape[0] > 0 and tri >= 0:
        for i in range(3):
            v = m.start[3 * tri + i]
            if v >= 0:
                m.dirty[v] = 1


@wp.func
def hm_pair_up(m: HalfedgeMesh, a: wp.int32, b: wp.int32):
    m.pair[a] = b
    m.pair[b] = a
    hm_mark(m, a // 3)
    hm_mark(m, b // 3)


@wp.func
def hm_same_face(m: HalfedgeMesh, t0: wp.int32, t1: wp.int32) -> wp.bool:
    return same_face(m.tri_mesh, m.tri_coplanar, t0, t1)


@wp.func
def hm_nan() -> wp.vec3d:
    nan = wp.float64(0.0) / wp.float64(0.0)
    return wp.vec3d(nan, nan, nan)


@wp.func
def hm_new_vert(m: HalfedgeMesh, copy_of: wp.int32) -> wp.int32:
    v = m.sizes[1]
    if v >= m.sizes[3]:
        return copy_of
    m.sizes[1] = v + 1
    m.pos[v] = m.pos[copy_of]
    return v


@wp.func
def hm_update_vert(m: HalfedgeMesh, vert: wp.int32, start_edge: wp.int32, end_edge: wp.int32):
    # ``UpdateVert``: walk CW from start_edge to end_edge, pointing each edge at ``vert``.
    current = start_edge
    steps = wp.int32(0)
    limit = m.sizes[0]
    while current != end_edge and current >= 0 and steps < limit:
        steps += 1
        hm_mark(m, current // 3)
        m.start[halfedge_next(current)] = vert
        current = halfedge_next(current)
        m.start[current] = vert
        hm_mark(m, current // 3)
        current = m.pair[current]


@wp.func
def hm_remove_if_folded(m: HalfedgeMesh, edge: wp.int32):
    # ``RemoveIfFolded``: a pair of triangles folded onto each other across ``edge`` goes.
    if edge < 0 or m.pair[edge] < 0:
        return
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    p = m.pair[edge]
    t1 = wp.vec3i(p, halfedge_next(p), halfedge_next(halfedge_next(p)))
    if m.pair[t0[1]] == -1:
        return
    if m.start[t0[2]] == m.start[t1[2]]:
        if m.pair[t0[1]] == t1[2]:
            if m.pair[t0[2]] == t1[1]:
                for i in range(3):
                    m.pos[m.start[t0[i]]] = hm_nan()
            else:
                m.pos[m.start[t0[1]]] = hm_nan()
        else:
            if m.pair[t0[2]] == t1[1]:
                m.pos[m.start[t1[1]]] = hm_nan()
        hm_pair_up(m, m.pair[t0[1]], m.pair[t1[2]])
        hm_pair_up(m, m.pair[t0[2]], m.pair[t1[1]])
        hm_mark(m, t0[0] // 3)
        hm_mark(m, t1[0] // 3)
        for i in range(3):
            m.start[t0[i]] = -1
            m.pair[t0[i]] = -1
            m.start[t1[i]] = -1
            m.pair[t1[i]] = -1


@wp.func
def hm_form_loop(m: HalfedgeMesh, current: wp.int32, end: wp.int32):
    # ``FormLoop``: where a collapse would make an edge non-manifold, duplicate its two vertices
    # and attach the sheets the other way across it.
    start_vert = hm_new_vert(m, m.start[current])
    end_vert = hm_new_vert(m, hm_end(m, current))
    old_match = m.pair[current]
    new_match = m.pair[end]
    hm_update_vert(m, start_vert, old_match, new_match)
    hm_update_vert(m, end_vert, end, current)
    hm_pair_up(m, current, new_match)
    hm_pair_up(m, end, old_match)
    hm_remove_if_folded(m, end)


@wp.func
def hm_collapse_tri(m: HalfedgeMesh, tri: wp.vec3i):
    # ``CollapseTri``.
    if m.pair[tri[1]] == -1:
        return
    hm_pair_up(m, m.pair[tri[1]], m.pair[tri[2]])
    hm_mark(m, tri[0] // 3)
    for i in range(3):
        m.start[tri[i]] = -1
        m.pair[tri[i]] = -1


@wp.func
def hm_project(m: HalfedgeMesh, tri: wp.int32, p: wp.vec3d) -> wp.vec2d:
    return project(m.tri_normal[tri], p)


@wp.func
def hm_collapse_edge(
    m: HalfedgeMesh,
    edge: wp.int32,
    edges: wp.array[wp.int32],
    tol: wp.float64,
    first_new_vert: wp.int32,
    eps: wp.float64,
) -> wp.bool:
    # ``CollapseEdge``: remove ``edge``'s start vertex into its end, unless that would invert a
    # triangle or move a vertex off a feature; may split the mesh where it would pinch.
    pair = m.pair[edge]
    if edge < 0 or pair < 0:
        return False
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair)))
    start_vert = m.start[t0[0]]
    end_vert = m.start[t0[1]]
    p_new = m.pos[end_vert]
    p_old = m.pos[start_vert]
    delta = p_new - p_old
    max_len = eps * eps
    if end_vert < first_new_vert:
        max_len = tol * tol
    short_edge = wp.dot(delta, delta) < max_len
    limit = m.sizes[0]
    start = m.pair[t1[1]]
    current = t1[2]
    if not short_edge:
        current = start
        ref_check = pair // 3
        p_last = m.pos[m.start[t1[2]]]
        steps = wp.int32(0)
        while current != t1[0] and steps < limit:
            steps += 1
            current = halfedge_next(current)
            p_next = m.pos[hm_end(m, current)]
            tri = current // 3
            if not hm_same_face(m, tri, ref_check):
                old_ref = ref_check
                ref_check = edge // 3
                if not hm_same_face(m, tri, ref_check):
                    return False
                if m.tri_mesh[tri] != m.tri_mesh[old_ref] or wp.dot(
                    m.tri_normal[pair // 3], m.tri_normal[tri]
                ) < wp.float64(-0.5):
                    if (
                        kernel_polyline.ccw(
                            hm_project(m, tri, p_last),
                            hm_project(m, tri, p_old),
                            hm_project(m, tri, p_new),
                            tol,
                        )
                        != 0
                    ):
                        return False
            if (
                kernel_polyline.ccw(
                    hm_project(m, tri, p_next),
                    hm_project(m, tri, p_last),
                    hm_project(m, tri, p_new),
                    eps,
                )
                < 0
            ):
                return False
            p_last = p_next
            current = m.pair[current]
    # Orbit the end vertex.
    n_edges = wp.int32(0)
    current = m.pair[t0[1]]
    steps = wp.int32(0)
    while current != t1[2] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        if n_edges < edges.shape[0]:
            edges[n_edges] = current
            n_edges += 1
        current = m.pair[current]
    m.pos[start_vert] = hm_nan()
    hm_collapse_tri(m, t1)
    # Orbit the start vertex.
    current = start
    steps = wp.int32(0)
    while current != t0[2] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        vert = hm_end(m, current)
        nxt = m.pair[current]
        for i in range(n_edges):
            if vert == hm_end(m, edges[i]):
                hm_form_loop(m, edges[i], current)
                start = nxt
                n_edges = i
                break
        current = nxt
    hm_update_vert(m, end_vert, start, t0[2])
    hm_collapse_tri(m, t0)
    hm_remove_if_folded(m, start)
    return True


@wp.func
def is01_longest(v0: wp.vec2d, v1: wp.vec2d, v2: wp.vec2d) -> wp.bool:
    e0 = v1 - v0
    e1 = v2 - v1
    e2 = v0 - v2
    l0 = wp.dot(e0, e0)
    return l0 > wp.dot(e1, e1) and l0 > wp.dot(e2, e2)


@wp.func
def hm_dedupe_edge(m: HalfedgeMesh, edge: wp.int32):
    # ``DedupeEdge``: make a 4-manifold edge two edges by duplicating its end vertex, adding two
    # triangles where the duplicates share a sheet, and its start vertex if that pinches it.
    next_edge = halfedge_next(edge)
    start_vert = m.start[edge]
    end_vert = m.start[next_edge]
    current = m.pair[next_edge]
    limit = m.sizes[0]
    steps = wp.int32(0)
    while current != edge and current >= 0 and steps < limit:
        steps += 1
        vert = m.start[current]
        if vert == start_vert:
            # One sheet: two faces split it.
            n_h = m.sizes[0]
            if n_h + 6 > m.sizes[2]:
                return
            new_vert = hm_new_vert(m, end_vert)
            current = m.pair[halfedge_next(current)]
            opposite = m.pair[next_edge]
            hm_update_vert(m, new_vert, current, opposite)
            old_face = current // 3
            outside = m.start[current]
            m.start[n_h] = end_vert
            m.start[n_h + 1] = new_vert
            m.start[n_h + 2] = outside
            m.pair[n_h] = -1
            m.pair[n_h + 1] = -1
            m.pair[n_h + 2] = -1
            hm_pair_up(m, n_h + 2, m.pair[current])
            hm_pair_up(m, n_h + 1, current)
            m.tri_mesh[n_h // 3] = m.tri_mesh[old_face]
            m.tri_coplanar[n_h // 3] = m.tri_coplanar[old_face]
            m.tri_normal[n_h // 3] = m.tri_normal[old_face]
            hm_copy_source(m, n_h // 3, old_face)
            n2 = n_h + 3
            old_face = opposite // 3
            outside = m.start[opposite]
            m.start[n2] = new_vert
            m.start[n2 + 1] = end_vert
            m.start[n2 + 2] = outside
            m.pair[n2] = -1
            m.pair[n2 + 1] = -1
            m.pair[n2 + 2] = -1
            hm_pair_up(m, n2 + 2, m.pair[opposite])
            hm_pair_up(m, n2 + 1, opposite)
            hm_pair_up(m, n2, n2 - 3)
            m.tri_mesh[n2 // 3] = m.tri_mesh[old_face]
            m.tri_coplanar[n2 // 3] = m.tri_coplanar[old_face]
            m.tri_normal[n2 // 3] = m.tri_normal[old_face]
            hm_copy_source(m, n2 // 3, old_face)
            m.sizes[0] = n_h + 6
            break
        current = m.pair[halfedge_next(current)]
    if current == edge:
        # Separate sheets need no new faces.
        new_vert = hm_new_vert(m, end_vert)
        first = halfedge_next(current)
        c = first
        steps = wp.int32(0)
        while steps < limit:
            steps += 1
            c = halfedge_next(m.pair[c])
            m.start[c] = new_vert
            m.start[halfedge_next(m.pair[c])] = new_vert
            if c == first:
                break
    # Orbit the start vertex: split it if the split above pinched it.
    pair = m.pair[edge]
    current = m.pair[halfedge_next(pair)]
    steps = wp.int32(0)
    while current != pair and current >= 0 and steps < limit:
        steps += 1
        if m.start[current] == end_vert:
            break
        current = m.pair[halfedge_next(current)]
    if current == pair:
        new_vert = hm_new_vert(m, end_vert)
        first = halfedge_next(current)
        c = first
        steps = wp.int32(0)
        while steps < limit:
            steps += 1
            c = halfedge_next(m.pair[c])
            m.start[c] = new_vert
            m.start[halfedge_next(m.pair[c])] = new_vert
            if c == first:
                break


@wp.func
def hm_swap_edge(m: HalfedgeMesh, t0: wp.vec3i, t1: wp.vec3i) -> wp.bool:
    # ``RecursiveEdgeSwap``'s ``SwapEdge``: turn the shared edge of the two triangles. Returns
    # whether the new edge already existed (the mesh was split there instead).
    v0 = m.start[t0[2]]
    v1 = m.start[t1[2]]
    hm_mark(m, t0[0] // 3)
    hm_mark(m, t1[0] // 3)
    m.start[t0[0]] = v1
    m.start[halfedge_next(t0[2])] = v1
    m.start[t1[0]] = v0
    m.start[halfedge_next(t1[2])] = v0
    hm_pair_up(m, t0[0], m.pair[t1[2]])
    hm_pair_up(m, t1[0], m.pair[t0[2]])
    hm_pair_up(m, t0[2], t1[2])
    tri0 = t0[0] // 3
    tri1 = t1[0] // 3
    m.tri_normal[tri0] = m.tri_normal[tri1]
    m.tri_mesh[tri0] = m.tri_mesh[tri1]
    m.tri_coplanar[tri0] = m.tri_coplanar[tri1]
    hm_copy_source(m, tri0, tri1)
    current = m.pair[t1[0]]
    end_vert = hm_end(m, t1[1])
    limit = m.sizes[0]
    steps = wp.int32(0)
    while current != t0[1] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        if hm_end(m, current) == end_vert:
            hm_form_loop(m, t0[2], current)
            hm_remove_if_folded(m, t0[2])
            return True
        current = m.pair[current]
    return False


@wp.func
def hm_recursive_edge_swap(
    m: HalfedgeMesh,
    edge: wp.int32,
    tag: wp.int32,
    visited: wp.array[wp.int32],
    stack: wp.array[wp.int32],
    top: wp.int32,
    edges: wp.array[wp.int32],
    tolerance: wp.float64,
    eps: wp.float64,
) -> wp.vec2i:
    # ``RecursiveEdgeSwap`` for one edge: swap the long edge of a degenerate triangle, pushing the
    # edges that may have become swappable. Returns (stack top, tag).
    if edge < 0:
        return wp.vec2i(top, tag)
    pair = m.pair[edge]
    if pair < 0:
        return wp.vec2i(top, tag)
    if visited[edge] == tag and visited[pair] == tag:
        return wp.vec2i(top, tag)
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair)))
    tri = edge // 3
    a0 = hm_project(m, tri, m.pos[m.start[t0[0]]])
    a1 = hm_project(m, tri, m.pos[m.start[t0[1]]])
    a2 = hm_project(m, tri, m.pos[m.start[t0[2]]])
    if kernel_polyline.ccw(a0, a1, a2, tolerance) > 0 or not is01_longest(a0, a1, a2):
        return wp.vec2i(top, tag)
    ptri = pair // 3
    v0 = hm_project(m, ptri, m.pos[m.start[t0[0]]])
    v1 = hm_project(m, ptri, m.pos[m.start[t0[1]]])
    v2 = hm_project(m, ptri, m.pos[m.start[t0[2]]])
    v3 = hm_project(m, ptri, m.pos[m.start[t1[2]]])
    new_tag = tag
    new_top = top
    if kernel_polyline.ccw(v1, v0, v3, tolerance) <= 0:
        if not is01_longest(v1, v0, v3):
            return wp.vec2i(top, tag)
        # Two facing, long-edge degenerates can swap. (A swap that splits the mesh instead
        # returns from ``SwapEdge`` alone; the caller goes on, as here.)
        hm_swap_edge(m, t0, t1)
        e23 = v3 - v2
        if wp.dot(e23, e23) < tolerance * tolerance:
            new_tag += 1
            hm_collapse_edge(m, t0[2], edges, eps, 0, eps)
        else:
            visited[edge] = new_tag
            visited[pair] = new_tag
            if new_top + 4 <= stack.shape[0]:
                stack[new_top] = t1[1]
                stack[new_top + 1] = t1[0]
                stack[new_top + 2] = t0[1]
                stack[new_top + 3] = t0[0]
                new_top += 4
        return wp.vec2i(new_top, new_tag)
    if (
        kernel_polyline.ccw(v0, v3, v2, tolerance) <= 0
        or kernel_polyline.ccw(v1, v2, v3, tolerance) <= 0
    ):
        return wp.vec2i(top, tag)
    hm_swap_edge(m, t0, t1)
    visited[edge] = new_tag
    visited[pair] = new_tag
    if new_top + 2 <= stack.shape[0]:
        stack[new_top] = m.pair[t1[0]]
        stack[new_top + 1] = m.pair[t0[1]]
        new_top += 2
    return wp.vec2i(new_top, new_tag)


@wp.kernel
def flag_pinched_fans(
    m: HalfedgeMesh, out_fan_min: wp.array[wp.int32], out_vertex_min: wp.array[wp.int32]
) -> None:
    # ``SplitPinchedVerts``, parallel: each halfedge finds the least halfedge of its fan around
    # its start vertex; each fan's least halfedge bids for its vertex, the least fan keeping it.
    h = wp.int32(wp.tid())
    least = h
    if m.start[h] < 0:
        out_fan_min[h] = -1
        return
    current = h
    steps = wp.int32(0)
    limit = m.sizes[0]
    while steps < limit:
        steps += 1
        p = m.pair[current]
        if p < 0:
            break
        current = halfedge_next(p)
        least = wp.min(least, current)
        if current == h:
            break
    out_fan_min[h] = least
    if least == h:
        wp.atomic_min(out_vertex_min, m.start[h], h)


@wp.kernel
def count_pinched_fans(
    m: HalfedgeMesh,
    fan_min: wp.array[wp.int32],
    vertex_min: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # A fan that is its vertex's second or later, in index order, takes a vertex of its own.
    h = wp.int32(wp.tid())
    out_flags[h] = wp.where(
        fan_min[h] == h and vertex_min[m.start[h]] != h, wp.int32(1), wp.int32(0)
    )


@wp.kernel
def split_pinched_fans(m: HalfedgeMesh, ranks: wp.array[wp.int32], n_verts: wp.int32) -> None:
    # Each such fan's halfedges move to a fresh copy of the vertex, numbered in fan order.
    h = wp.int32(wp.tid())
    rank = ranks[h]
    if rank == ranks[h + 1]:
        return
    vert = n_verts + rank
    m.pos[vert] = m.pos[m.start[h]]
    current = h
    steps = wp.int32(0)
    limit = m.sizes[0]
    while steps < limit:
        steps += 1
        current = halfedge_next(m.pair[current])
        m.start[current] = vert
        m.start[halfedge_next(m.pair[current])] = vert
        if current == h:
            break


@wp.kernel
def flag_duplicate_edges(m: HalfedgeMesh, out_flags: wp.array[wp.int32]) -> None:
    # ``DedupeEdges``' test: a halfedge whose start and end another, lesser halfedge shares.
    h = wp.int32(wp.tid())
    out_flags[h] = 0
    if m.start[h] < 0:
        return
    end = hm_end(m, h)
    if end < 0:
        return
    current = h
    steps = wp.int32(0)
    limit = m.sizes[0]
    while steps < limit:
        steps += 1
        p = m.pair[current]
        if p < 0:
            break
        current = halfedge_next(p)
        if current == h:
            break
        if current < h and m.start[current] >= 0 and hm_end(m, current) == end:
            out_flags[h] = 1
            break


@wp.func
def hm_short_edge(
    m: HalfedgeMesh, h: wp.int32, first_new_vert: wp.int32, tol: wp.float64, eps: wp.float64
) -> wp.bool:
    # ``CollapseShortEdges``' test: a paired edge touching a new vertex, shorter than ``eps`` (or
    # ``tol`` where it ends at an old vertex).
    if m.pair[h] < 0:
        return False
    start = m.start[h]
    end = hm_end(m, h)
    if start < first_new_vert and end < first_new_vert:
        return False
    delta = m.pos[end] - m.pos[start]
    max_len = eps * eps
    if end < first_new_vert:
        max_len = tol * tol
    return wp.dot(delta, delta) < max_len


@wp.kernel
def flag_short_edges(
    m: HalfedgeMesh,
    first_new_vert: wp.int32,
    tol: wp.float64,
    eps: wp.float64,
    out_flags: wp.array[wp.int32],
) -> None:
    h = wp.int32(wp.tid())
    out_flags[h] = wp.where(hm_short_edge(m, h, first_new_vert, tol, eps), 1, 0)


@wp.kernel
def flag_colinear_edges(
    m: HalfedgeMesh, first_new_vert: wp.int32, out_flags: wp.array[wp.int32]
) -> None:
    # ``CollapseColinearEdges``' test: a new vertex surrounded by triangles of at most two
    # original faces.
    edge = wp.int32(wp.tid())
    out_flags[edge] = 0
    pair = m.pair[edge]
    if pair < 0 or m.start[edge] < first_new_vert:
        return
    ref0 = edge // 3
    current = halfedge_next(pair)
    ref1 = current // 3
    ref1_updated = not hm_same_face(m, ref0, ref1)
    steps = wp.int32(0)
    limit = m.sizes[0]
    while current != edge and steps < limit:
        steps += 1
        p = m.pair[current]
        if p < 0:
            return
        current = halfedge_next(p)
        tri = current // 3
        if not hm_same_face(m, tri, ref0) and not hm_same_face(m, tri, ref1):
            if not ref1_updated:
                ref1 = tri
                ref1_updated = True
            else:
                return
    out_flags[edge] = 1


@wp.func
def hm_swappable_projected(
    m: HalfedgeMesh, edge: wp.int32, a0: wp.vec2d, a1: wp.vec2d, a2: wp.vec2d, tolerance: wp.float64
) -> wp.bool:
    # ``SwapDegenerates``' test past its new-vertex gate, given ``edge``'s triangle's corners from
    # ``edge``'s start on projected onto its plane: the long edge of a degenerate triangle whose
    # neighbour across it is not degenerate the same way.
    if kernel_polyline.ccw(a0, a1, a2, tolerance) > 0 or not is01_longest(a0, a1, a2):
        return False
    pair = m.pair[edge]
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair)))
    ptri = pair // 3
    b0 = hm_project(m, ptri, m.pos[m.start[t1[0]]])
    b1 = hm_project(m, ptri, m.pos[m.start[t1[1]]])
    b2 = hm_project(m, ptri, m.pos[m.start[t1[2]]])
    return kernel_polyline.ccw(b0, b1, b2, tolerance) > 0 or is01_longest(b0, b1, b2)


@wp.kernel
def flag_swappable_edges(
    m: HalfedgeMesh, first_new_vert: wp.int32, tolerance: wp.float64, out_flags: wp.array[wp.int32]
) -> None:
    # ``SwapDegenerates``' test: the long edge of a degenerate triangle touching a new vertex.
    edge = wp.int32(wp.tid())
    pair = m.pair[edge]
    if pair < 0:
        out_flags[edge] = 0
        return
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    if (
        m.start[t0[0]] < first_new_vert
        and m.start[t0[1]] < first_new_vert
        and m.start[t0[2]] < first_new_vert
        and m.start[halfedge_next(halfedge_next(pair))] < first_new_vert
    ):
        out_flags[edge] = 0
        return
    tri = edge // 3
    a0 = hm_project(m, tri, m.pos[m.start[t0[0]]])
    a1 = hm_project(m, tri, m.pos[m.start[t0[1]]])
    a2 = hm_project(m, tri, m.pos[m.start[t0[2]]])
    out_flags[edge] = wp.where(hm_swappable_projected(m, edge, a0, a1, a2, tolerance), 1, 0)


@wp.kernel
def count_corner_outgoing(faces: wp.array[wp.int32], out_outgoing: wp.array[wp.int32]) -> None:
    # Each vertex's outgoing halfedges, for ``flag_ingest_defects``' pinch test.
    h = wp.int32(wp.tid())
    wp.atomic_add(out_outgoing, faces[h], 1)


@wp.kernel
def flag_ingest_defects(
    pair: wp.array[wp.int32],
    first_halfedge: wp.array[wp.int32],
    outgoing: wp.array[wp.int32],
    out_found: wp.array[wp.int32],
) -> None:
    # Whether the ``MeshGL`` constructor's cleanup has anything to do on a freshly paired mesh: a
    # vertex unused (no outgoing halfedge, ``RemoveUnreferencedVerts``) or pinched (the fan from
    # its least outgoing halfedge holds fewer than its ``outgoing`` count, the test
    # ``count_pinched_fans`` makes fan by fan). A plain store, every writer storing 1.
    i = wp.int32(wp.tid())
    h = first_halfedge[i]
    found = False
    if h == 2147483647:
        found = True
    else:
        fan = wp.int32(1)
        current = halfedge_next(pair[h])
        while current != h and fan <= outgoing[i]:
            fan += 1
            current = halfedge_next(pair[current])
        found = fan != outgoing[i]
    if found:
        out_found[0] = 1


@wp.kernel
def fan_order_keys(
    m: HalfedgeMesh,
    flagged: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_flagged: wp.array[wp.int32],
) -> None:
    # Where ``DedupeEdges``' serial collection meets each flagged halfedge: the fans by their least
    # halfedge, and within a fan the order of the walk from it, which comes to it last
    # (``ForVert``). Pinched vertices are split by now, so a vertex has one fan.
    i = wp.int32(wp.tid())
    h = flagged[i]
    least = h
    least_step = wp.int32(0)
    current = h
    steps = wp.int32(0)
    limit = m.sizes[0]
    while steps < limit:
        steps += 1
        p = m.pair[current]
        if p < 0:
            break
        current = halfedge_next(p)
        if current == h:
            break
        if current < least:
            least = current
            least_step = steps
    out_keys[i] = (wp.uint64(least) << wp.uint64(32)) | wp.uint64(steps - least_step)
    out_flagged[i] = h


@wp.func
def hm_is_duplicated(m: HalfedgeMesh, edge: wp.int32) -> wp.bool:
    # ``IsDuplicated``: another halfedge leaving ``edge``'s start also ends at its end.
    if m.start[edge] < 0:
        return False
    end = hm_end(m, edge)
    current = edge
    limit = m.sizes[0]
    steps = wp.int32(0)
    while steps < limit:
        steps += 1
        p = m.pair[current]
        if p < 0:
            return False
        current = halfedge_next(p)
        if current == edge:
            return False
        if hm_end(m, current) == end:
            return True
    return False


@wp.kernel
def dedupe_flagged(m: HalfedgeMesh, flagged: wp.array[wp.int32], count: wp.int32) -> None:
    # ``DedupeEdges``' serial pass over the flagged edges, in the order given. An entry an earlier
    # repair of the pass already resolved is skipped (``IsDuplicated``): the next pass collects
    # again.
    for i in range(count):
        if hm_is_duplicated(m, flagged[i]):
            hm_dedupe_edge(m, flagged[i])


@wp.kernel
def collapse_flagged(
    m: HalfedgeMesh,
    flagged: wp.array[wp.int32],
    count: wp.int32,
    tol: wp.float64,
    first_new_vert: wp.int32,
    eps: wp.float64,
    edges: wp.array[wp.int32],
    out_collapsed: wp.array[wp.int32],
) -> None:
    # ``CollapseShortEdges`` / ``CollapseColinearEdges``' serial pass, in index order.
    collapsed = wp.int32(0)
    for i in range(count):
        if hm_collapse_edge(m, flagged[i], edges, tol, first_new_vert, eps):
            collapsed += 1
    out_collapsed[0] = collapsed


@wp.kernel
def swap_flagged(
    m: HalfedgeMesh,
    flagged: wp.array[wp.int32],
    count: wp.int32,
    tolerance: wp.float64,
    eps: wp.float64,
    visited: wp.array[wp.int32],
    stack: wp.array[wp.int32],
    edges: wp.array[wp.int32],
) -> None:
    # ``SwapDegenerates``' serial pass, each flagged edge's swaps run to exhaustion off the stack.
    # ``visited`` arrives filled with -1.
    tag = wp.int32(0)
    for i in range(count):
        tag += 1
        state = hm_recursive_edge_swap(m, flagged[i], tag, visited, stack, 0, edges, tolerance, eps)
        top = state[0]
        tag = state[1]
        steps = wp.int32(0)
        while top > 0 and steps < 64 * m.sizes[0] + 64:
            steps += 1
            top -= 1
            state = hm_recursive_edge_swap(
                m, stack[top], tag, visited, stack, top, edges, tolerance, eps
            )
            top = state[0]
            tag = state[1]


# -- ``RemoveDegenerates`` (``edge_op.cpp``, v4.0.0) ----------------------------------------------


@wp.func
def hm_valid(m: HalfedgeMesh, edge: wp.int32) -> wp.bool:
    # ``Halfedges::Valid``: a halfedge is live while it has a pair.
    return m.pair[edge] >= 0


@wp.func
def hm_continuous(m: HalfedgeMesh, edge: wp.int32) -> wp.bool:
    # ``Continuous``: both sides of the edge come from one mesh's face (``triRef`` meshID and
    # faceID); a solid built from a mesh carries no face ids or properties, so the mesh alone.
    return m.tri_mesh[edge // 3] == m.tri_mesh[m.pair[edge] // 3]


@wp.func
def is_colinear(long_edge: wp.vec3d, short_edge: wp.vec3d, eps: wp.float64) -> wp.bool:
    # ``IsColinear``: the short edge lies within ``eps`` of the long one's line.
    c = wp.cross(long_edge, short_edge)
    return wp.dot(c, c) <= wp.dot(long_edge, long_edge) * eps * eps


@wp.func
def hm_copy_ref(m: HalfedgeMesh, to_tri: wp.int32, from_tri: wp.int32) -> None:
    # A triangle taking another's ``triRef``.
    m.tri_mesh[to_tri] = m.tri_mesh[from_tri]
    m.tri_coplanar[to_tri] = m.tri_coplanar[from_tri]
    hm_copy_source(m, to_tri, from_tri)


@wp.func
def hm_collapse_degenerate(m: HalfedgeMesh, edge: wp.int32, edges: wp.array[wp.int32]) -> None:
    # ``CollapseDegenerate``: remove ``edge``'s start vertex into its end, unconditionally; may
    # split the mesh where the collapse would make an edge non-manifold.
    pair = m.pair[edge]
    if pair < 0:
        return
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair)))
    start_vert = m.start[t0[0]]
    end_vert = m.start[t0[1]]
    limit = m.sizes[0]
    # Orbit the end vertex.
    n_edges = wp.int32(0)
    current = m.pair[t0[1]]
    steps = wp.int32(0)
    while current != t1[2] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        if n_edges < edges.shape[0]:
            edges[n_edges] = current
            n_edges += 1
        current = m.pair[current]
    start = m.pair[t1[1]]
    m.pos[start_vert] = hm_nan()
    hm_collapse_tri(m, t1)
    # Orbit the start vertex.
    current = start
    steps = wp.int32(0)
    while current != t0[2] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        vert = hm_end(m, current)
        nxt = m.pair[current]
        for i in range(n_edges):
            if vert == hm_end(m, edges[i]):
                hm_form_loop(m, edges[i], current)
                start = nxt
                n_edges = i
                break
        current = nxt
    hm_update_vert(m, end_vert, start, t0[2])
    hm_collapse_tri(m, t0)
    hm_remove_if_folded(m, start)


@wp.func
def hm_aligned(
    m: HalfedgeMesh,
    current: wp.int32,
    p_next: wp.vec3d,
    p_new: wp.vec3d,
    p_old: wp.vec3d,
    eps: wp.float64,
) -> wp.bool:
    # ``Colinear``'s ``alignedProps``: the edge is continuous, or the old vertex lies on the line
    # from the new one across it.
    if hm_continuous(m, current):
        return True
    across = p_next - p_new
    c = wp.cross(across, p_old - p_new)
    return wp.dot(c, c) <= eps * eps * wp.dot(across, across)


@wp.func
def hm_colinear(m: HalfedgeMesh, edge: wp.int32, eps: wp.float64) -> wp.bool:
    # ``Colinear``: whether collapsing ``edge``'s start into its end moves no surface by more than
    # ``eps`` and inverts no triangle.
    pair = m.pair[edge]
    t0 = wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge)))
    t1 = wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair)))
    p_new = m.pos[m.start[t0[1]]]
    p_old = m.pos[m.start[t0[0]]]
    start = m.pair[t1[1]]
    p_last = m.pos[m.start[t1[2]]]
    if not hm_aligned(m, start, p_last, p_new, p_old, eps):
        return False
    current = start
    limit = m.sizes[0]
    steps = wp.int32(0)
    while current != t0[2] and current >= 0 and steps < limit:
        steps += 1
        current = halfedge_next(current)
        p_next = m.pos[hm_end(m, current)]
        tri = current // 3
        normal = m.tri_normal[tri]
        if wp.abs(wp.dot(p_new - p_old, normal)) > eps:
            return False
        turn = kernel_polyline.ccw(
            project(normal, p_next), project(normal, p_last), project(normal, p_new), eps
        )
        if turn <= 0 or not hm_aligned(m, current, p_next, p_new, p_old, eps):
            return False
        p_last = p_next
        current = m.pair[current]
    return True


@wp.func
def hm_is_degenerate(m: HalfedgeMesh, tri: wp.int32, eps: wp.float64) -> wp.vec2i:
    # ``IsDegenerate``: (whether the triangle is colinear within ``eps``, its longest edge).
    if not hm_valid(m, 3 * tri):
        return wp.vec2i(1, -1)
    v0 = m.pos[m.start[3 * tri]]
    v1 = m.pos[m.start[3 * tri + 1]]
    v2 = m.pos[m.start[3 * tri + 2]]
    e0 = v0 - v1
    e1 = v1 - v2
    e2 = v2 - v0
    l0 = wp.dot(e0, e0)
    l1 = wp.dot(e1, e1)
    l2 = wp.dot(e2, e2)
    # ``argmax``: the first strict maximum.
    edge = wp.int32(0)
    long_len = l0
    if l1 > long_len:
        edge = 1
        long_len = l1
    if l2 > long_len:
        edge = 2
    colinear = wp.int32(0)
    if edge == 0:
        colinear = wp.where(is_colinear(e0, e1, eps), 1, 0)
    elif edge == 1:
        colinear = wp.where(is_colinear(e1, e2, eps), 1, 0)
    else:
        colinear = wp.where(is_colinear(e2, e0, eps), 1, 0)
    return wp.vec2i(colinear, edge)


@wp.func
def hm_is_flat(m: HalfedgeMesh, tri: wp.int32, normal: wp.vec3d, eps: wp.float64) -> wp.bool:
    # ``IsFlat``: the triangle has no area within half ``eps`` along ``normal``'s projection.
    a = project(normal, m.pos[m.start[3 * tri]])
    b = project(normal, m.pos[m.start[3 * tri + 1]])
    c = project(normal, m.pos[m.start[3 * tri + 2]])
    return kernel_polyline.ccw(a, b, c, eps / wp.float64(2.0)) == 0


@wp.func
def hm_set_tri(m: HalfedgeMesh, tri: wp.int32, a: wp.int32, b: wp.int32, c: wp.int32) -> None:
    m.start[3 * tri] = a
    m.start[3 * tri + 1] = b
    m.start[3 * tri + 2] = c


@wp.func
def hm_split_quad(m: HalfedgeMesh, edge: wp.int32, next_diag: wp.bool, eps: wp.float64) -> wp.bool:
    # ``SplitQuad``: a new vertex along ``edge`` nearest the centre of the quad's far side; the
    # quad becomes three triangles fanned around it and the triangle across ``edge`` two. Returns
    # whether it split (not where the result would stay degenerate, nor past the capacity).
    pair = m.pair[edge]
    next0 = halfedge_next(edge)
    prev0 = halfedge_next(next0)
    dp = m.pair[prev0]
    if next_diag:
        dp = m.pair[next0]
    h1 = halfedge_next(dp)
    if next_diag:
        h1 = halfedge_next(halfedge_next(dp))
    next_p0 = halfedge_next(pair)
    prev_p0 = halfedge_next(next_p0)
    edge_start = m.start[edge]
    edge_end = m.start[next0]
    base = edge_start
    end = m.start[prev0]
    last = edge_end
    nxt = hm_end(m, h1)
    if next_diag:
        base = m.start[prev0]
        end = edge_end
        last = edge_start
        nxt = m.start[h1]
    c = m.start[prev_p0]
    if c == nxt:
        return False
    if is_colinear(m.pos[end] - m.pos[last], m.pos[nxt] - m.pos[last], eps):
        return False
    ps = m.pos[edge_start]
    edge_vec = m.pos[edge_end] - ps
    center = (m.pos[m.start[h1]] + m.pos[hm_end(m, h1)]) / wp.float64(2.0)
    len2 = wp.dot(edge_vec, edge_vec)
    t = wp.float64(0.5)
    if len2 > wp.float64(0.0):
        t = wp.clamp(wp.dot(center - ps, edge_vec) / len2, wp.float64(0.0), wp.float64(1.0))
    one = wp.float64(1.0)
    if t * t * len2 <= eps * eps or (one - t) * (one - t) * len2 <= eps * eps:
        return False
    n_h = m.sizes[0]
    new_vert = m.sizes[1]
    if n_h + 6 > m.sizes[2] or new_vert >= m.sizes[3]:
        return False
    m.pos[new_vert] = ps + t * edge_vec
    m.sizes[1] = new_vert + 1
    ext_c0 = m.pair[prev_p0]
    ext_c1 = m.pair[next_p0]
    ext_a = m.pair[next0]
    ext_b0 = m.pair[halfedge_next(halfedge_next(dp))]
    if next_diag:
        ext_a = m.pair[prev0]
        ext_b0 = m.pair[halfedge_next(dp)]
    ext_b1 = m.pair[h1]
    tri_a = edge // 3
    tri_b = h1 // 3
    tri_c = pair // 3
    tri_n = n_h // 3
    tri_s = tri_n + 1
    hm_mark(m, tri_a)
    hm_mark(m, tri_b)
    hm_mark(m, tri_c)
    for i in range(6):
        m.start[n_h + i] = -1
        m.pair[n_h + i] = -1
    m.sizes[0] = n_h + 6
    hm_copy_ref(m, tri_b, tri_a)
    hm_copy_ref(m, tri_n, tri_a)
    hm_copy_ref(m, tri_s, tri_c)
    normal_a = m.tri_normal[tri_a]
    normal_c = m.tri_normal[tri_c]
    m.tri_normal[tri_b] = normal_a
    m.tri_normal[tri_n] = normal_a
    m.tri_normal[tri_s] = normal_c
    hm_set_tri(m, tri_c, edge_end, new_vert, c)
    hm_set_tri(m, tri_s, new_vert, edge_start, c)
    hm_pair_up(m, 3 * tri_c + 2, ext_c0)
    hm_pair_up(m, 3 * tri_s + 1, ext_c1)
    hm_pair_up(m, 3 * tri_c + 1, 3 * tri_s + 2)
    if next_diag:
        hm_set_tri(m, tri_a, last, new_vert, base)
        hm_set_tri(m, tri_b, new_vert, end, nxt)
        hm_set_tri(m, tri_n, new_vert, nxt, base)
        hm_pair_up(m, 3 * tri_a, 3 * tri_s)
        hm_pair_up(m, 3 * tri_a + 1, 3 * tri_n + 2)
        hm_pair_up(m, 3 * tri_a + 2, ext_a)
        hm_pair_up(m, 3 * tri_b, 3 * tri_c)
        hm_pair_up(m, 3 * tri_b + 1, ext_b0)
        hm_pair_up(m, 3 * tri_b + 2, 3 * tri_n)
        hm_pair_up(m, 3 * tri_n + 1, ext_b1)
    else:
        hm_set_tri(m, tri_a, new_vert, last, end)
        hm_set_tri(m, tri_b, base, new_vert, nxt)
        hm_set_tri(m, tri_n, new_vert, end, nxt)
        hm_pair_up(m, 3 * tri_a, 3 * tri_c)
        hm_pair_up(m, 3 * tri_a + 1, ext_a)
        hm_pair_up(m, 3 * tri_a + 2, 3 * tri_n)
        hm_pair_up(m, 3 * tri_b, 3 * tri_s)
        hm_pair_up(m, 3 * tri_b + 1, 3 * tri_n + 2)
        hm_pair_up(m, 3 * tri_b + 2, ext_b0)
        hm_pair_up(m, 3 * tri_n + 1, ext_b1)
    return True


@wp.func
def hm_push(stack: wp.array[wp.int32], top: wp.int32, tri: wp.int32) -> wp.int32:
    # Push onto the swap stack; a full stack drops the entry (its capacity is sized not to fill).
    if top < stack.shape[0]:
        stack[top] = tri
        return top + 1
    return top


# ``kMaxSwapsPerEdge``: guards against swap cycles between coincident triangulations.
SWAP_LIMIT_PER_EDGE = wp.int32(255)


@wp.func
def hm_edge_candidate(m: HalfedgeMesh, edge: wp.int32, candidates: wp.array[wp.int32]) -> wp.bool:
    # Whether ``edge`` can be short or colinear: flagged when the candidates were listed, or its
    # start vertex has had a triangle around it changed since.
    if candidates[edge] != 0:
        return True
    v = m.start[edge]
    return v >= 0 and m.dirty[v] != 0


@wp.func
def hm_tri_candidate(m: HalfedgeMesh, tri: wp.int32, candidates: wp.array[wp.int32]) -> wp.bool:
    # Whether ``tri`` can be degenerate or flat, as ``hm_edge_candidate``.
    if candidates[3 * tri] != 0:
        return True
    for i in range(3):
        v = m.start[3 * tri + i]
        if v >= 0 and m.dirty[v] != 0:
            return True
    return False


@wp.func
def hm_swap_degenerate_edges(
    m: HalfedgeMesh,
    eps: wp.float64,
    near_flat_only: wp.bool,
    swap_count: wp.array[wp.int32],
    stack: wp.array[wp.int32],
    near_flat: wp.array[wp.int32],
    member: wp.array[wp.int32],
    candidates: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    outside: wp.int32,
    escaped: wp.array[wp.int32],
) -> None:
    # ``SwapDegenerateEdges``: swap each colinear triangle's longest edge (or split the quad where
    # the swap would leave the other triangle colinear), working the triangles off a stack.
    n_tri = m.sizes[0] // 3
    for h in range(m.sizes[2]):
        swap_count[h] = 0
    if near_flat_only:
        for v in range(m.sizes[1]):
            near_flat[v] = 0
        for tri in range(n_tri):
            if (
                hm_tri_candidate(m, tri, candidates)
                and hm_valid(m, 3 * tri)
                and hm_is_flat(m, tri, m.tri_normal[tri], eps)
            ):
                for i in range(3):
                    near_flat[m.start[3 * tri + i]] = 1
        # Membership is that of the pass's start: the swaps below move vertices.
        for tri in range(n_tri):
            member[tri] = 0
            if hm_valid(m, 3 * tri):
                for i in range(3):
                    if near_flat[m.start[3 * tri + i]] != 0:
                        member[tri] = 1
    splits_left = n_tri + outside
    # Manifold stacks every triangle and pops them last first, draining what each one pushes
    # before the next: the same walk, taking the candidates alone.
    top = wp.int32(0)
    for k in range(n_tri):
        root = n_tri - 1 - k
        if near_flat_only and member[root] == 0:
            continue
        if not hm_tri_candidate(m, root, candidates):
            continue
        top = hm_push(stack, top, root)
        while top > 0:
            if top == stack.shape[0]:
                escaped[0] = 1
            top -= 1
            t = stack[top]
            if not hm_valid(m, 3 * t):
                continue
            tri_result = hm_is_degenerate(m, t, eps)
            if tri_result[0] == 0:
                continue
            edge = 3 * t + tri_result[1]
            pair = m.pair[edge]
            if pair < 0:
                continue
            slot = wp.min(edge, pair)
            if swap_count[slot] >= SWAP_LIMIT_PER_EDGE:
                continue
            pair_result = hm_is_degenerate(m, pair // 3, eps)
            if pair_result[0] != 0 and pair_result[1] != pair % 3:
                continue
            neighbor0 = m.pair[halfedge_next(edge)] // 3
            neighbor1 = m.pair[halfedge_prev(edge)] // 3
            neighbor2 = m.pair[halfedge_next(pair)] // 3
            neighbor3 = m.pair[halfedge_prev(pair)] // 3
            new_center = halfedge_prev(edge)
            new_center_pair = halfedge_prev(pair)
            p_next = m.pos[m.start[new_center]]
            p_last = m.pos[m.start[new_center_pair]]
            base = m.pos[m.start[edge]]
            end = m.pos[hm_end(m, edge)]
            if pair_result[0] == 0:
                new_diag = p_next - p_last
                if is_colinear(new_diag, base - p_last, eps) or is_colinear(
                    new_diag, end - p_last, eps
                ):
                    long_edge = 3 * (pair // 3) + pair_result[1]
                    if long_edge != pair and wp.dot(p_last - base, end - p_next) < wp.float64(0.0):
                        if splits_left == 0:
                            continue
                        if hm_split_quad(m, long_edge, halfedge_next(long_edge) == pair, eps):
                            splits_left -= 1
                            swap_count[slot] = swap_count[slot] + 1
                            n_now = m.sizes[0] // 3
                            top = hm_push(stack, top, t)
                            top = hm_push(stack, top, pair // 3)
                            top = hm_push(stack, top, n_now - 1)
                            top = hm_push(stack, top, n_now - 2)
                            top = hm_push(stack, top, neighbor0)
                            top = hm_push(stack, top, neighbor1)
                            top = hm_push(stack, top, neighbor2)
                            top = hm_push(stack, top, neighbor3)
                            continue
            hm_swap_edge(
                m,
                wp.vec3i(edge, halfedge_next(edge), halfedge_next(halfedge_next(edge))),
                wp.vec3i(pair, halfedge_next(pair), halfedge_next(halfedge_next(pair))),
            )
            swap_count[slot] = swap_count[slot] + 1
            d = p_next - p_last
            if wp.dot(d, d) < eps * eps:
                hm_collapse_degenerate(m, new_center, edges)
            top = hm_push(stack, top, t)
            top = hm_push(stack, top, pair // 3)
            top = hm_push(stack, top, neighbor0)
            top = hm_push(stack, top, neighbor1)
            top = hm_push(stack, top, neighbor2)
            top = hm_push(stack, top, neighbor3)


@wp.func
def hm_collapse_short_edges(
    m: HalfedgeMesh,
    eps: wp.float64,
    keep_new_verts: wp.bool,
    candidates: wp.array[wp.int32],
    edges: wp.array[wp.int32],
) -> None:
    # ``collapseShortEdges``: every live edge no longer than ``eps`` collapses, toward its greater
    # vertex with ``keep_new_verts`` (forward halfedges) and toward its lesser one without.
    n_h = m.sizes[0]
    for edge in range(n_h):
        if not hm_edge_candidate(m, edge, candidates) or not hm_valid(m, edge):
            continue
        d = m.pos[hm_end(m, edge)] - m.pos[m.start[edge]]
        if wp.dot(d, d) > eps * eps:
            continue
        forward = m.start[edge] < hm_end(m, edge)
        if forward == keep_new_verts:
            hm_collapse_degenerate(m, edge, edges)
        else:
            hm_collapse_degenerate(m, m.pair[edge], edges)


@wp.func
def hm_replace_flat_normals(
    m: HalfedgeMesh, eps: wp.float64, candidates: wp.array[wp.int32]
) -> None:
    # ``replaceFlatNormals``: a triangle flat along its face normal but not along its own normal
    # takes its own.
    for tri in range(m.sizes[0] // 3):
        if not hm_tri_candidate(m, tri, candidates) or not hm_valid(m, 3 * tri):
            continue
        if not hm_is_flat(m, tri, m.tri_normal[tri], eps):
            continue
        v0 = m.pos[m.start[3 * tri]]
        normal = safe_normalize(
            wp.cross(m.pos[m.start[3 * tri + 1]] - v0, m.pos[m.start[3 * tri + 2]] - v0)
        )
        nonzero = normal[0] != wp.float64(0.0) or normal[1] != wp.float64(0.0)
        if (nonzero or normal[2] != wp.float64(0.0)) and not hm_is_flat(m, tri, normal, eps):
            m.tri_normal[tri] = normal
            hm_mark(m, tri)


@wp.func
def hm_reaches_cut(
    m: HalfedgeMesh,
    candidates: wp.array[wp.int32],
    cut: wp.array[wp.int32],
    near_cut: wp.array[wp.int32],
) -> wp.bool:
    # Whether ``remove_degenerates`` on a piece of a mesh may have read past the piece's edge: a
    # vertex it worked at (a listed triangle's, or a dirty one) within two edges of a ``cut``
    # vertex, one missing triangles. A listed or dirty vertex's triangles are all an item's
    # triangle can be, an item walks its triangle's and the one across's vertices, and an edge on
    # the way that has gone since left its ends dirty.
    for v in range(m.sizes[1]):
        near_cut[v] = 0
        if v < cut.shape[0] and cut[v] != 0:
            near_cut[v] = 1
            if m.dirty[v] != 0:
                return True
    n_tri = m.sizes[0] // 3
    for level in range(1, 3):
        for tri in range(n_tri):
            if not hm_valid(m, 3 * tri):
                continue
            near = wp.bool(False)
            for i in range(3):
                mark = near_cut[m.start[3 * tri + i]]
                near = near or (mark != 0 and mark <= level)
            if near:
                for i in range(3):
                    v = m.start[3 * tri + i]
                    if near_cut[v] == 0:
                        near_cut[v] = level + 1
    for tri in range(n_tri):
        if not hm_valid(m, 3 * tri):
            continue
        listed = wp.bool(False)
        for i in range(3):
            listed = listed or candidates[3 * tri + i] != 0
        for i in range(3):
            v = m.start[3 * tri + i]
            if near_cut[v] != 0 and (listed or m.dirty[v] != 0):
                return True
    # No room left to grow: an edit may have been refused for it.
    return m.sizes[0] + 6 > m.sizes[2] or m.sizes[1] >= m.sizes[3]


@wp.kernel
def remove_degenerates(
    m: HalfedgeMesh,
    eps: wp.float64,
    colinear: wp.int32,
    candidates: wp.array[wp.int32],
    dirty: wp.array[wp.int32],
    swap_count: wp.array[wp.int32],
    stack: wp.array[wp.int32],
    near_flat: wp.array[wp.int32],
    member: wp.array[wp.int32],
    edges: wp.array[wp.int32],
    outside: wp.int32,
    cut: wp.array[wp.int32],
    out_escaped: wp.array[wp.int32],
) -> None:
    # ``RemoveDegenerates`` after ``CleanupTopology``, one thread: short edges collapse keeping
    # the new vertices, colinear triangles swap, colinear edges collapse (unless ``colinear`` is
    # zero), short edges collapse keeping the old vertices, and the triangles still flat swap
    # again, their normals replaced around it. Each pass runs in Manifold's order and asks its
    # predicate only of the candidates ``flag_degenerate_work`` listed and of what the edits have
    # since touched (``dirty``, which arrives zero): nothing else can answer yes.
    # On a piece of a mesh, ``outside`` is the triangles left out and ``cut`` flags the vertices
    # missing some of theirs; ``out_escaped`` is then set where the answer may not be the whole
    # mesh's. On a whole mesh ``cut`` is empty.
    m.dirty = dirty
    hm_collapse_short_edges(m, eps, True, candidates, edges)
    hm_swap_degenerate_edges(
        m, eps, False, swap_count, stack, near_flat, member, candidates, edges, outside, out_escaped
    )
    if colinear != 0:
        edge = wp.int32(0)
        while edge < m.sizes[0]:
            if (
                hm_edge_candidate(m, edge, candidates)
                and hm_valid(m, edge)
                and hm_colinear(m, edge, eps)
            ):
                hm_collapse_degenerate(m, edge, edges)
            edge += 1
    hm_collapse_short_edges(m, eps, False, candidates, edges)
    hm_replace_flat_normals(m, eps, candidates)
    hm_swap_degenerate_edges(
        m, eps, True, swap_count, stack, near_flat, member, candidates, edges, outside, out_escaped
    )
    hm_replace_flat_normals(m, eps, candidates)
    if cut.shape[0] > 0 and hm_reaches_cut(m, candidates, cut, near_flat):
        out_escaped[0] = 1


# ``remove_degenerates`` on the piece of a mesh around its candidates: the triangles within
# ``PIECE_DEPTH`` edges of a listed one's vertices, cut out in order (so every pass meets its
# items in the whole mesh's order), worked on the host and put back. Every cut is closed by
# triangles to one more vertex, so the piece is a closed mesh and no walk can leave its arrays,
# one that crosses a cut (and is then thrown away) included.

PIECE_DEPTH = 5
PIECE_FAR = wp.int32(1 << 30)


@wp.kernel
def seed_piece_depth(
    m: HalfedgeMesh, candidates: wp.array[wp.int32], out_depth: wp.array[wp.int32]
) -> None:
    edge = wp.int32(wp.tid())
    if candidates[edge] != 0:
        tri = edge // 3
        for i in range(3):
            out_depth[m.start[3 * tri + i]] = 0


@wp.kernel
def grow_piece_depth(
    m: HalfedgeMesh, level: wp.int32, depth: wp.array[wp.int32], out_kept: wp.array[wp.int32]
) -> None:
    # The triangles around a vertex under ``level`` edges from the seeds, and their vertices'
    # depths; after the last level those triangles are the piece.
    tri = wp.int32(wp.tid())
    kept = wp.int32(0)
    if hm_valid(m, 3 * tri):
        for i in range(3):
            if depth[m.start[3 * tri + i]] < level:
                kept = 1
        if kept != 0:
            for i in range(3):
                v = m.start[3 * tri + i]
                if depth[v] > level:
                    depth[v] = level
    out_kept[tri] = kept


@wp.kernel
def flag_piece_vertices(depth: wp.array[wp.int32], out_kept: wp.array[wp.int32]) -> None:
    v = wp.int32(wp.tid())
    out_kept[v] = wp.where(depth[v] < PIECE_FAR, 1, 0)


@wp.kernel
def cut_piece_triangles(
    m: HalfedgeMesh,
    candidates: wp.array[wp.int32],
    tri_offsets: wp.array[wp.int32],
    vert_offsets: wp.array[wp.int32],
    out_piece: HalfedgeMesh,
    out_candidates: wp.array[wp.int32],
    out_triangles: wp.array[wp.int32],
    out_n_closing: wp.array[wp.int32],
) -> None:
    # A halfedge whose pair is left out is paired with the first of its closing triangle, which
    # ``close_piece`` writes. A triangle has at most one: both triangles of an edge from a vertex
    # under the last depth are in the piece.
    tri = wp.int32(wp.tid())
    slot = tri_offsets[tri]
    if tri_offsets[tri + 1] == slot:
        return
    out_triangles[slot] = tri
    for i in range(3):
        h = 3 * tri + i
        pair = m.pair[h]
        other = tri_offsets[pair // 3]
        out_piece.start[3 * slot + i] = vert_offsets[m.start[h]]
        if tri_offsets[pair // 3 + 1] > other:
            out_piece.pair[3 * slot + i] = 3 * other + pair % 3
        else:
            closing = tri_offsets[tri_offsets.shape[0] - 1] + append_slot(out_n_closing, 0)
            out_piece.pair[3 * slot + i] = 3 * closing
        out_candidates[3 * slot + i] = candidates[h]
    out_piece.tri_mesh[slot] = m.tri_mesh[tri]
    out_piece.tri_coplanar[slot] = m.tri_coplanar[tri]
    out_piece.tri_normal[slot] = m.tri_normal[tri]
    if m.tri_source.shape[0] > 0:
        out_piece.tri_source[slot] = m.tri_source[tri]


@wp.kernel
def close_piece(
    n_tris: wp.int32,
    apex: wp.int32,
    piece: HalfedgeMesh,
    out_candidates: wp.array[wp.int32],
    out_triangles: wp.array[wp.int32],
) -> None:
    # The triangle across each cut halfedge ``u v``: ``v u``, ``u apex``, ``apex v``. The one
    # sharing its edge ``u apex`` is found by turning around ``u`` to the next cut.
    h = wp.int32(wp.tid())
    closing = piece.pair[h] // 3
    if closing < n_tris:
        return
    u = piece.start[h]
    piece.start[3 * closing] = piece.start[halfedge_next(h)]
    piece.start[3 * closing + 1] = u
    piece.start[3 * closing + 2] = apex
    current = halfedge_prev(h)
    steps = wp.int32(0)
    while piece.pair[current] // 3 < n_tris and steps < 3 * n_tris:
        current = halfedge_prev(piece.pair[current])
        steps += 1
    beside = piece.pair[current] // 3
    piece.pair[3 * closing] = h
    piece.pair[3 * closing + 1] = 3 * beside + 2
    piece.pair[3 * beside + 2] = 3 * closing + 1
    piece.tri_mesh[closing] = 0
    piece.tri_coplanar[closing] = -1
    piece.tri_normal[closing] = wp.vec3d()
    if piece.tri_source.shape[0] > 0:
        piece.tri_source[closing] = -1
    for i in range(3):
        out_candidates[3 * closing + i] = 0
    out_triangles[closing] = -1


@wp.kernel
def cut_piece_vertices(
    m: HalfedgeMesh,
    depth: wp.array[wp.int32],
    vert_offsets: wp.array[wp.int32],
    out_piece: HalfedgeMesh,
    out_cut: wp.array[wp.int32],
    out_vertices: wp.array[wp.int32],
) -> None:
    # The closing triangles' vertex comes last, and is no vertex of the whole mesh.
    v = wp.int32(wp.tid())
    if v == depth.shape[0]:
        apex = vert_offsets[v]
        out_vertices[apex] = -1
        out_piece.pos[apex] = wp.vec3d()
        out_cut[apex] = 1
        return
    slot = vert_offsets[v]
    if vert_offsets[v + 1] > slot:
        out_vertices[slot] = v
        out_piece.pos[slot] = m.pos[v]
        out_cut[slot] = wp.where(depth[v] == PIECE_DEPTH, 1, 0)


@wp.func
def piece_origin(slot: wp.int32, origins: wp.array[wp.int32], n_whole: wp.int32) -> wp.int32:
    # A piece element's index in the whole mesh: its own (``-1`` for what closes the piece), or
    # past the end where the pass added it.
    if slot < origins.shape[0]:
        return origins[slot]
    return n_whole + slot - origins.shape[0]


@wp.kernel
def restore_piece_triangles(
    piece: HalfedgeMesh,
    triangles: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    n_tris: wp.int32,
    n_verts: wp.int32,
    out_mesh: HalfedgeMesh,
) -> None:
    slot = wp.int32(wp.tid())
    tri = piece_origin(slot, triangles, n_tris)
    if tri < 0:
        return
    alive = piece.start[3 * slot] >= 0
    for i in range(3):
        h = 3 * tri + i
        if not alive:
            out_mesh.start[h] = -1
            out_mesh.pair[h] = -1
            continue
        out_mesh.start[h] = piece_origin(piece.start[3 * slot + i], vertices, n_verts)
        # A halfedge on the cut keeps its pair.
        pair = piece.pair[3 * slot + i]
        other = piece_origin(pair // 3, triangles, n_tris)
        if other >= 0:
            out_mesh.pair[h] = 3 * other + pair % 3
    out_mesh.tri_mesh[tri] = piece.tri_mesh[slot]
    out_mesh.tri_coplanar[tri] = piece.tri_coplanar[slot]
    out_mesh.tri_normal[tri] = piece.tri_normal[slot]
    if piece.tri_source.shape[0] > 0:
        out_mesh.tri_source[tri] = piece.tri_source[slot]


@wp.kernel
def restore_piece_vertices(
    piece: HalfedgeMesh, vertices: wp.array[wp.int32], n_verts: wp.int32, out_mesh: HalfedgeMesh
) -> None:
    slot = wp.int32(wp.tid())
    v = piece_origin(slot, vertices, n_verts)
    if v >= 0:
        out_mesh.pos[v] = piece.pos[slot]


@wp.kernel
def flag_degenerate_work(
    m: HalfedgeMesh,
    eps: wp.float64,
    colinear: wp.int32,
    out_candidates: wp.array[wp.int32],
    out_found: wp.array[wp.int32],
) -> None:
    # ``remove_degenerates``' candidates: the short or colinear edges and, in each triangle's first
    # halfedge too, the colinear or flat triangles. Without one every pass of it leaves the mesh as
    # it is.
    edge = wp.int32(wp.tid())
    found = wp.bool(False)
    if hm_valid(m, edge):
        d = m.pos[hm_end(m, edge)] - m.pos[m.start[edge]]
        found = wp.dot(d, d) <= eps * eps
        if not found and colinear != 0:
            found = hm_colinear(m, edge, eps)
        if not found and edge % 3 == 0:
            tri = edge // 3
            found = hm_is_degenerate(m, tri, eps)[0] != 0 or hm_is_flat(
                m, tri, m.tri_normal[tri], eps
            )
    out_candidates[edge] = wp.where(found, 1, 0)
    if found:
        out_found[0] = 1


# -- the simplified result -------------------------------------------------------------------------


@wp.kernel
def mark_kept(
    m: HalfedgeMesh, out_tri_kept: wp.array[wp.int32], out_vert_used: wp.array[wp.int32]
) -> None:
    # A triangle survives unless collapsed; a vertex survives if a survivor uses it.
    t = wp.int32(wp.tid())
    kept = m.start[3 * t] >= 0 and m.start[3 * t + 1] >= 0 and m.start[3 * t + 2] >= 0
    out_tri_kept[t] = wp.where(kept, wp.int32(1), wp.int32(0))
    if kept:
        for i in range(3):
            out_vert_used[m.start[3 * t + i]] = 1


@wp.kernel
def write_kept_faces(
    m: HalfedgeMesh,
    tri_ranks: wp.array[wp.int32],
    vert_ranks: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_face_normals: wp.array[wp.vec3d],
    out_face_mesh: wp.array[wp.int32],
    out_face_coplanar: wp.array[wp.int32],
    out_face_source: wp.array[wp.int32],
) -> None:
    # ``out_face_source`` is ``None`` where the mesh carries no sources.
    t = wp.int32(wp.tid())
    r = tri_ranks[t]
    if tri_ranks[t + 1] == r:
        return
    for i in range(3):
        out_faces[3 * r + i] = vert_ranks[m.start[3 * t + i]]
    out_face_normals[r] = m.tri_normal[t]
    out_face_mesh[r] = m.tri_mesh[t]
    out_face_coplanar[r] = m.tri_coplanar[t]
    if out_face_source.shape[0] > 0:
        out_face_source[r] = m.tri_source[t]


@wp.kernel
def write_kept_vertices(
    m: HalfedgeMesh,
    vertex_normals: wp.array[wp.vec3d],
    vert_ranks: wp.array[wp.int32],
    out_positions: wp.array[wp.vec3d],
    out_vertex_normals: wp.array[wp.vec3d],
) -> None:
    v = wp.int32(wp.tid())
    r = vert_ranks[v]
    if vert_ranks[v + 1] != r:
        out_positions[r] = m.pos[v]
        out_vertex_normals[r] = vertex_normals[v]


@wp.kernel
def hm_vertex_normals(
    m: HalfedgeMesh, first: wp.array[wp.int32], out_normals: wp.array[wp.vec3d]
) -> None:
    # Each vertex's pseudo-normal on the simplified result, with the faces' inherited normals.
    v = wp.int32(wp.tid())
    out_normals[v] = pseudo_normal(m.start, m.pair, m.pos, m.tri_normal, first[v], m.sizes[0])
