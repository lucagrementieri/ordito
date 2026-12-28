"""
A serial half-edge mesh builder that adds candidate triangles in a fixed order, keeping the first.

Backs the contested regions of
[`triangulate_point_cloud`][ordito.reconstruction.triangulate_point_cloud]. The triangulation
assembles its candidate triangles one at a time in a sorted order, through the splices of a
half-edge structure, refusing a triangle that would repeat a directed edge or pinch a vertex and
deferring one whose vertex has no single gap to attach it to. It then deletes the faces that make
a hole pass a vertex twice and adds the remaining triangles again, up to three rounds. Every
decision reads the rings the earlier ones left, so the order is the algorithm: this module runs it
in one thread, splice for splice, a thread for each group of candidates that share no vertex with
another group's (the phase kernels below).

Only the candidates near a conflict reach it. Where every candidate around a vertex forms one fan
with no repeated directed edge the builder adds them all, whatever the order, so
``reconstruction`` keeps those directly and hands this module the faces within a few rings of a
conflict, renumbered locally, in their global order. Its rings are exact where a vertex's whole
star is present (``complete``); the hole walk of the complicating-face test continues past them
through ``hole_next``, the single hole edge leaving each clean vertex, for which those vertices
are renumbered with the region's.

The records are ``kernels/halfedge.HalfEdges``, edited through that module's splice functions.

The same linking rule builds the host half-edge structure of ``ordito._serial_mesh``, whose edge ids
the ``method="meshlib"`` options break their ties by: ``link_triangles`` adds a triangle list face
by face, and ``build_by_corners`` numbers a large manifold list by its corners instead. Both run in
one thread on the CPU device; ``link_corner_fans`` and its neighbours write the second one's records
on a CUDA device, a thread a corner.
"""

import warp as wp

from ordito.kernels.array import edge_twin
from ordito.kernels.halfedge import HalfEdges, find_edge, make_edge, set_left, set_org, splice
from ordito.kernels.predicates import vector_angle
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})

# ``add_face``'s answer: added, retry after other faces, or never.
ADD_SUCCESS = wp.int32(0)
ADD_TRY_LATER = wp.int32(1)
ADD_FAIL = wp.int32(2)

# A candidate's state: outside the current region, waiting to be added, added, deleted.
FACE_OUTSIDE = wp.int32(0)
FACE_PENDING = wp.int32(1)
FACE_ADDED = wp.int32(2)
FACE_DELETED = wp.int32(3)

# The triangulation runs at most this many delete-and-add rounds.
COMPLICATING_ROUNDS = 3
# ``vacant``'s codes in ``delete_marked_faces``: kept, vacated now, lone before.
EDGE_KEPT = wp.int32(0)
EDGE_VACATED = wp.int32(1)
EDGE_LONE = wp.int32(2)


@wp.func
def only_left_hole(t: HalfEdges, a: wp.int32) -> wp.int32:
    # The edge from ``a`` with no left face when it is the only such edge (``a`` has one gap),
    # else -1.
    e0 = t.edge_per_vertex[a]
    if e0 < 0:
        return -1
    eh = e0
    while t.left[eh] >= 0:
        eh = t.next[eh]
        if eh == e0:
            return -1
    e = t.next[eh]
    while e != e0:
        if t.left[e] < 0:
            return -1
        e = t.next[e]
    return eh


@wp.func
def open_edge(t: HalfEdges, o: wp.int32, d: wp.int32) -> wp.int32:
    # The first half-edge from ``o`` to ``d`` in the ring of ``o`` that has no left face, else -1.
    # Both ends' rings are walked in step: every edge joining them is in each, so where the ring of
    # ``d`` closes first it answers, unless several edges join the two (their order around ``o``
    # decides then). A fan's hub thus costs its rim vertices' rings, not its own.
    e0 = t.edge_per_vertex[o]
    h0 = t.edge_per_vertex[d]
    if e0 < 0 or h0 < 0:
        return -1
    e = e0
    h = h0
    joining = wp.int32(0)
    found = wp.int32(-1)
    far = wp.bool(True)
    while True:
        if t.org[edge_twin(e)] == d and t.left[e] < 0:
            return e
        e = t.next[e]
        if e == e0:
            return -1
        if far:
            if t.org[edge_twin(h)] == o:
                joining += 1
                found = edge_twin(h)
            h = t.next[h]
            if h == h0:
                if joining == 0:
                    return -1
                if joining == 1:
                    return wp.where(t.left[found] < 0, found, -1)
                far = False
    return -1


@wp.func
def add_face(t: HalfEdges, f: wp.int32, vs: wp.vec3i, refuse_repeats: wp.bool) -> wp.int32:
    # Add one triangle, its checks in this order: a repeated
    # vertex fails, two existing edges at a vertex that are not consecutive in its ring fail, a
    # vertex that shares no edge with the face and has not exactly one gap defers. A directed edge
    # that already has a left face fails first under ``refuse_repeats``; without it the edge counts
    # as absent, as in the triangle-list builder of the reference.
    if vs[0] == vs[1] or vs[0] == vs[2] or vs[1] == vs[2]:
        return ADD_FAIL
    simple = wp.vec3i(0, 0, 0)
    e = wp.vec3i(-1, -1, -1)
    hole = wp.vec3i(-1, -1, -1)
    for i in range(3):
        i1 = (i + 1) % 3
        if t.edge_per_vertex[vs[i]] < 0:
            simple[i] = 1
        else:
            ei = wp.int32(-1)
            if refuse_repeats:
                ei = find_edge(t, vs[i], vs[i1])
                if ei >= 0 and t.left[ei] >= 0:
                    return ADD_FAIL
            else:
                ei = open_edge(t, vs[i], vs[i1])
            e[i] = ei
            if ei >= 0:
                simple[i] = 1
                simple[i1] = 1
    for i in range(3):
        i2 = (i + 2) % 3
        if e[i] >= 0 and e[i2] >= 0:
            if t.next[e[i]] != edge_twin(e[i2]):
                return ADD_FAIL
        if simple[i] == 0:
            h = only_left_hole(t, vs[i])
            hole[i] = h
            if h < 0:
                return ADD_TRY_LATER
    for i in range(3):
        if e[i] < 0:
            e[i] = make_edge(t)
    for i in range(3):
        i2 = (i + 2) % 3
        ei = e[i]
        if t.org[ei] == vs[i] and t.org[edge_twin(e[i2])] == vs[i]:
            continue
        if hole[i] >= 0 and hole[i] != ei:
            splice(t, hole[i], ei)
        splice(t, ei, t.prev[edge_twin(e[i2])])
        set_org(t, ei, vs[i])
    set_left(t, e[0], f)
    return ADD_SUCCESS


@wp.func
def add_pending_faces(
    t: HalfEdges,
    tris: wp.array2d[wp.int32],
    state: wp.array[wp.int32],
    active: wp.array[wp.int32],
    first_face: wp.int32,
    end_face: wp.int32,
) -> wp.int32:
    # Add the pending faces of ``[first_face, end_face)``: ascending, pass after pass until a pass
    # adds nothing. A deferred face stays in the pass list (``active`` from ``first_face``); one
    # that fails leaves it but stays pending, so the next call retries both.
    n_active = wp.int32(0)
    for f in range(first_face, end_face):
        if state[f] == FACE_PENDING:
            active[first_face + n_active] = f
            n_active += 1
    total = wp.int32(0)
    while True:
        added = wp.int32(0)
        kept = wp.int32(0)
        for k in range(n_active):
            face = active[first_face + k]
            result = add_face(t, face, wp.vec3i(tris[face, 0], tris[face, 1], tris[face, 2]), True)
            if result == ADD_TRY_LATER:
                active[first_face + kept] = face
                kept += 1
            elif result == ADD_SUCCESS:
                state[face] = FACE_ADDED
                added += 1
        n_active = kept
        if added == 0:
            break
        total += added
    return total


@wp.func
def same_hole_returns(
    t: HalfEdges, g: wp.int32, complete: wp.array[wp.int32], hole_next: wp.array[wp.int32]
) -> wp.bool:
    # Whether the hole behind hole edge ``g`` (no left face, from ``v``) leaves ``v`` again by
    # another edge before it closes: ``v`` is then repeated on that hole. The walk is the hole's
    # left ring, ``prev(edge_twin(h))``, read from the records where the vertex's star is complete
    # and from the clean vertex's single hole edge (``hole_next``) elsewhere. It takes each hole
    # edge once at most: the bound only ends a walk caught in a cycle that misses ``v``.
    v = t.org[g]
    o = v
    d = t.org[edge_twin(g)]
    d0 = d
    limit = t.org.shape[0] + hole_next.shape[0] + 8
    for _ in range(limit):
        nd = hole_next[d]
        if complete[d] != 0:
            nd = t.org[edge_twin(t.prev[find_edge(t, d, o)])]
        o = d
        d = nd
        if o == v:
            return d != d0
        if d < 0:
            return False
    return False


@wp.func
def wedge_angle(t: HalfEdges, points: wp.array[wp.vec3], e0: wp.int32) -> wp.float32:
    # The angle the faces after hole edge ``e0`` span around its origin, rotating clockwise to
    # the next gap, each angle ``predicates.vector_angle``'s.
    total = wp.float32(0.0)
    e = e0
    while t.left[edge_twin(e)] >= 0:
        d1 = points[t.org[edge_twin(e)]] - points[t.org[e]]
        e = t.prev[e]
        d0 = points[t.org[edge_twin(e)]] - points[t.org[e]]
        total += vector_angle(d0, d1)
    return total


@wp.func
def mark_wedge(t: HalfEdges, e0: wp.int32, marked: wp.array[wp.int32]) -> wp.int32:
    count = wp.int32(0)
    e = e0
    while t.left[edge_twin(e)] >= 0:
        marked[t.left[edge_twin(e)]] = 1
        count += 1
        e = t.prev[e]
    return count


@wp.func
def mark_complicating_faces(
    t: HalfEdges,
    points: wp.array[wp.vec3],
    complete: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    marked: wp.array[wp.int32],
) -> wp.int32:
    # At every vertex of ``vertices[first_vertex:end_vertex]`` a hole passes twice, keep the widest
    # fan between two gaps (the first in ring order on a tie) and mark the faces of every other
    # one.
    n_marked = wp.int32(0)
    for k in range(first_vertex, end_vertex):
        v = vertices[k]
        e0 = t.edge_per_vertex[v]
        if e0 < 0 or complete[v] == 0:
            continue
        repeated = wp.bool(False)
        a = e0
        while True:
            if t.left[a] < 0 and not repeated:
                repeated = same_hole_returns(t, a, complete, hole_next)
            a = t.next[a]
            if a == e0:
                break
        if not repeated:
            continue
        widest = wp.int32(-1)
        widest_angle = wp.float32(-1.0)
        e = e0
        while True:
            if t.left[e] < 0:
                angle = wedge_angle(t, points, e)
                if angle <= widest_angle:
                    n_marked += mark_wedge(t, e, marked)
                else:
                    if widest >= 0:
                        n_marked += mark_wedge(t, widest, marked)
                    widest = e
                    widest_angle = angle
            e = t.next[e]
            if e == e0:
                break
    return n_marked


@wp.func
def delete_marked_faces(
    t: HalfEdges,
    state: wp.array[wp.int32],
    marked: wp.array[wp.int32],
    vacant: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    first_face: wp.int32,
    end_face: wp.int32,
    first_edge: wp.int32,
) -> None:
    # Delete the marked faces, in these passes: an edge is vacated when no face
    # beside it survives, a vertex keeps an edge that survives or is dropped, the surviving
    # records skip the vacated edges in their rings, and the vacated edges become lone. Over one
    # group's vertices, faces and half-edges (from ``first_edge`` to its count): every ring a pass
    # follows is a vertex's, in its group.
    n_half = t.count[0]
    for ue in range(first_edge // 2, n_half // 2):
        a = 2 * ue
        b = a + 1
        code = EDGE_VACATED
        if (
            t.left[a] < 0
            and t.org[a] < 0
            and t.next[a] == a
            and t.prev[a] == a
            and t.left[b] < 0
            and t.org[b] < 0
            and t.next[b] == b
            and t.prev[b] == b
        ):
            code = EDGE_LONE
        else:
            if t.left[a] >= 0:
                if marked[t.left[a]] == 0:
                    code = EDGE_KEPT
            if t.left[b] >= 0:
                if marked[t.left[b]] == 0:
                    code = EDGE_KEPT
        vacant[ue] = code
    for k in range(first_vertex, end_vertex):
        v = vertices[k]
        e0 = t.edge_per_vertex[v]
        if e0 < 0:
            continue
        found = wp.int32(-1)
        e = e0
        while True:
            if vacant[e // 2] == EDGE_KEPT:
                found = e
                break
            e = t.next[e]
            if e == e0:
                break
        if found < 0:
            t.edge_per_vertex[v] = -1
        elif vacant[e0 // 2] != EDGE_KEPT:
            t.edge_per_vertex[v] = found
    for f in range(first_face, end_face):
        if marked[f] != 0:
            t.edge_per_face[f] = -1
            state[f] = FACE_DELETED
    for h in range(first_edge, n_half):
        if vacant[h // 2] != EDGE_KEPT:
            continue
        n = t.next[h]
        while vacant[n // 2] != EDGE_KEPT:
            n = t.next[n]
        p = t.prev[h]
        while vacant[p // 2] != EDGE_KEPT:
            p = t.prev[p]
        t.next[h] = n
        t.prev[h] = p
        if t.left[h] >= 0:
            if marked[t.left[h]] != 0:
                t.left[h] = -1
    for h in range(first_edge, n_half):
        if vacant[h // 2] == EDGE_VACATED:
            t.next[h] = h
            t.prev[h] = h
            t.org[h] = -1
            t.left[h] = -1
    for f in range(first_face, end_face):
        marked[f] = 0


# The assembly in three kernels, each a group of the candidates in one thread: the faces of a group
# are a range, ascending in the global order, its vertices a range of ``vertices``, its half-edges a
# range from ``first_edge`` (``t.count`` holds its own end). Groups share no vertex, so the adds and
# the deletes of one never read another's rings, and a group's passes past its last change are
# no-ops; the marking only reads, so its hole walks may cross into another group's rings, whose
# state is the serial order's at that point. The rounds' two stopping tests are global: the
# caller sums the groups' counts between kernels. One group is the serial assembly.
@wp.func
def start_group(
    tris: wp.array2d[wp.int32],
    first_face: wp.int32,
    rep3_face: wp.int32,
    end_face: wp.int32,
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    first_edge: wp.int32,
    t: HalfEdges,
    active: wp.array[wp.int32],
    marked: wp.array[wp.int32],
    state: wp.array[wp.int32],
):
    # The triangles three fans agree on (the group's faces below ``rep3_face``), then those left
    # with the ones two fans agree on.
    t.count[0] = first_edge
    for k in range(first_vertex, end_vertex):
        t.edge_per_vertex[vertices[k]] = -1
    for f in range(first_face, end_face):
        t.edge_per_face[f] = -1
        marked[f] = 0
        state[f] = wp.where(f < rep3_face, FACE_PENDING, FACE_OUTSIDE)
    add_pending_faces(t, tris, state, active, first_face, end_face)
    for f in range(rep3_face, end_face):
        state[f] = FACE_PENDING
    add_pending_faces(t, tris, state, active, first_face, end_face)


@wp.kernel(enable_backward=False)
def build_candidate_mesh(
    points: wp.array[wp.vec3],
    tris: wp.array2d[wp.int32],
    n_rep3: wp.int32,
    complete: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    t: HalfEdges,
    active: wp.array[wp.int32],
    marked: wp.array[wp.int32],
    vacant: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # dim=1. One group holding every candidate, its phases and rounds in one launch: the serial
    # assembly, for a region too small to split.
    n_faces = tris.shape[0]
    n_vertices = vertices.shape[0]
    start_group(tris, 0, n_rep3, n_faces, vertices, 0, n_vertices, 0, t, active, marked, out_state)
    for _ in range(COMPLICATING_ROUNDS):
        if (
            mark_complicating_faces(t, points, complete, hole_next, vertices, 0, n_vertices, marked)
            == 0
        ):
            break
        delete_marked_faces(t, out_state, marked, vacant, vertices, 0, n_vertices, 0, n_faces, 0)
        if add_pending_faces(t, tris, out_state, active, 0, n_faces) == 0:
            break


@wp.kernel(enable_backward=False)
def start_candidate_group(
    tris: wp.array2d[wp.int32],
    first_face: wp.int32,
    rep3_face: wp.int32,
    end_face: wp.int32,
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    first_edge: wp.int32,
    t: HalfEdges,
    active: wp.array[wp.int32],
    marked: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
) -> None:
    # dim=1. ``start_group`` for one group.
    start_group(
        tris,
        first_face,
        rep3_face,
        end_face,
        vertices,
        first_vertex,
        end_vertex,
        first_edge,
        t,
        active,
        marked,
        out_state,
    )


@wp.kernel(enable_backward=False)
def mark_candidate_group(
    points: wp.array[wp.vec3],
    complete: wp.array[wp.int32],
    hole_next: wp.array[wp.int32],
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    group: wp.int32,
    t: HalfEdges,
    marked: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # dim=1. A round's complicating faces at the group's vertices, their count in
    # ``out_counts[group]``.
    out_counts[group] = mark_complicating_faces(
        t, points, complete, hole_next, vertices, first_vertex, end_vertex, marked
    )


@wp.kernel(enable_backward=False)
def renew_candidate_group(
    tris: wp.array2d[wp.int32],
    first_face: wp.int32,
    end_face: wp.int32,
    vertices: wp.array[wp.int32],
    first_vertex: wp.int32,
    end_vertex: wp.int32,
    first_edge: wp.int32,
    group: wp.int32,
    t: HalfEdges,
    active: wp.array[wp.int32],
    marked: wp.array[wp.int32],
    vacant: wp.array[wp.int32],
    out_state: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # dim=1. A round's deletes in the group and its pending faces added again, the count added in
    # ``out_counts[group]``.
    delete_marked_faces(
        t,
        out_state,
        marked,
        vacant,
        vertices,
        first_vertex,
        end_vertex,
        first_face,
        end_face,
        first_edge,
    )
    out_counts[group] = add_pending_faces(t, tris, out_state, active, first_face, end_face)


@wp.kernel(enable_backward=False, module="unique")
def link_triangles(t: HalfEdges, tris: wp.array2d[wp.int32], waiting: wp.array[wp.int32]) -> None:
    """
    Link the triangles listed in ``waiting``, pass after pass until a pass places none.

    A triangle whose placement is ambiguous waits for the next pass, and a degenerate or
    non-manifold one is dropped; ``waiting`` is scratch. One launch of one thread: each placement
    reads the rings the earlier ones left.
    """
    n_active = waiting.shape[0]
    while True:
        added = wp.int32(0)
        kept = wp.int32(0)
        for k in range(n_active):
            f = waiting[k]
            vs = wp.vec3i(tris[f, 0], tris[f, 1], tris[f, 2])
            result = ADD_FAIL + wp.int32(0)
            if wp.min(vs) >= 0:
                result = add_face(t, f, vs, False)
            if result == ADD_TRY_LATER:
                waiting[kept] = f
                kept += 1
            elif result == ADD_SUCCESS:
                added += 1
        n_active = kept
        if added == 0:
            break


@wp.func
def next_corner(c: wp.int32) -> wp.int32:
    return wp.where(c % 3 == 2, c - 2, c + 1)


@wp.func
def prev_corner(c: wp.int32) -> wp.int32:
    return wp.where(c % 3 == 0, c + 2, c - 1)


@wp.func
def corner_twin(
    corner_vertex: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    c: wp.int32,
) -> wp.int32:
    # The corner whose half-edge runs back along the one leaving ``c`` for the next corner, -1 for
    # none, -2 when two corners' half-edges run either way. Either end's corners hold every
    # triangle on the edge, so the end with fewer answers.
    v = corner_vertex[c]
    n = corner_vertex[next_corner(c)]
    at_v = starts[v + 1] - starts[v] <= starts[n + 1] - starts[n]
    end = wp.where(at_v, v, n)
    other = wp.where(at_v, n, v)
    twin = wp.int32(-1)
    for k in range(starts[end], starts[end + 1]):
        leaving = ring[k]
        entering = prev_corner(leaving)
        same = wp.where(at_v, leaving, entering)
        back = wp.where(at_v, entering, leaving)
        if corner_vertex[wp.where(at_v, next_corner(leaving), entering)] == other and same != c:
            return -2
        if corner_vertex[wp.where(at_v, entering, next_corner(leaving))] == other:
            if twin >= 0:
                return -2
            twin = back
    return twin


@wp.func
def write_corner_record(
    t: HalfEdges,
    corner_vertex: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    fan_next: wp.array[wp.int32],
    corner: wp.int32,
) -> None:
    """Write the half-edge leaving ``corner``, and the open one entering it where it ends a fan."""
    e = corner_edge[corner]
    t.org[e] = corner_vertex[corner]
    t.left[e] = corner // 3
    entering = prev_corner(corner)
    h = corner_edge[entering] ^ 1
    t.next[e] = h
    t.prev[h] = e
    if twin[entering] < 0:
        t.org[h] = corner_vertex[corner]
        t.left[h] = -1
        s = corner_edge[fan_next[corner]]
        t.next[h] = s
        t.prev[s] = h


@wp.kernel(enable_backward=False, module="unique")
def build_by_corners(
    t: HalfEdges,
    corner_vertex: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    fan_next: wp.array[wp.int32],
) -> None:
    """
    Write a manifold triangle list's records, numbered by its corners, in one thread.

    A corner's half-edge runs from its vertex to the next corner's. An edge belongs to the lower of
    its two corners, edges are numbered in corner order, and a vertex's stored edge leaves its
    lowest corner. ``t.count`` takes the half-edge count, or -1 when the list is not manifold: an
    edge used twice the same way, or a vertex that is neither one closed fan nor one or two open
    ones. A triangle repeating a vertex or naming a negative one is skipped. The remaining
    arguments are scratch: ``starts`` zeroed, of two entries more than there are vertices.
    """
    n_corners = corner_vertex.shape[0]
    n_vertices = starts.shape[0] - 2
    t.count[0] = -1
    # Every vertex's corners in corner order, counted one slot ahead so the fill leaves the starts.
    for f in range(n_corners // 3):
        a = corner_vertex[3 * f]
        b = corner_vertex[3 * f + 1]
        c = corner_vertex[3 * f + 2]
        skipped = a == b or b == c or a == c or a < 0 or b < 0 or c < 0
        for side in range(3):
            corner = 3 * f + side
            twin[corner] = wp.where(skipped, -3, -1)
            if not skipped:
                starts[corner_vertex[corner] + 2] += 1
    for v in range(n_vertices):
        starts[v + 2] += starts[v + 1]
    for corner in range(n_corners):
        if twin[corner] != -3:
            slot = starts[corner_vertex[corner] + 1]
            ring[slot] = corner
            starts[corner_vertex[corner] + 1] = slot + 1
    n_half = wp.int32(0)
    # Each edge is paired from the lower of its corners, which numbers it.
    for corner in range(n_corners):
        if twin[corner] == -3:
            corner_edge[corner] = -1
        elif twin[corner] == -1:
            back = corner_twin(corner_vertex, starts, ring, corner)
            if back == -2:
                return
            corner_edge[corner] = n_half
            if back >= 0:
                twin[corner] = back
                twin[back] = corner
                corner_edge[back] = n_half + 1
            n_half += 2
    # The corner after ``c`` around its vertex is the twin of ``c``'s previous corner; an open fan
    # starts at a corner whose own half-edge has no twin. ``fan_next`` takes, at each open fan's
    # last corner, the first of the vertex's next fan.
    for v in range(n_vertices):
        begin = starts[v]
        size = starts[v + 1] - begin
        if size == 0:
            continue
        n_fans = wp.int32(0)
        first = wp.int32(-1)
        last = wp.int32(-1)
        reached = wp.int32(0)
        for k in range(begin, begin + size):
            corner = ring[k]
            if twin[corner] >= 0:
                continue
            n_fans += 1
            if n_fans > 2:
                return
            if first < 0:
                first = corner
            else:
                fan_next[last] = corner
            i = corner
            reached += 1
            while twin[prev_corner(i)] >= 0 and reached <= size:
                i = twin[prev_corner(i)]
                reached += 1
            last = i
        if n_fans > 0:
            fan_next[last] = first
        else:
            i = ring[begin]
            while reached <= size:
                i = twin[prev_corner(i)]
                reached += 1
                if i == ring[begin]:
                    break
        if reached != size:
            return
    for v in range(n_vertices):
        t.edge_per_vertex[v] = -1
        if starts[v + 1] > starts[v]:
            t.edge_per_vertex[v] = corner_edge[ring[starts[v]]]
    for f in range(n_corners // 3):
        t.edge_per_face[f] = corner_edge[3 * f]
    for corner in range(n_corners):
        if corner_edge[corner] >= 0:
            write_corner_record(t, corner_vertex, twin, corner_edge, fan_next, corner)
    t.count[0] = n_half


@wp.kernel(enable_backward=False, module="unique")
def serial_triangles(t: HalfEdges, out_triangles: wp.array2d[wp.int32]) -> None:
    """Write every face's corners from its entry edge on, ``-1`` for an invalid face."""
    for f in range(out_triangles.shape[0]):
        e = t.edge_per_face[f]
        if e >= 0:
            out_triangles[f, 0] = t.org[e]
            out_triangles[f, 1] = t.org[e ^ 1]
            out_triangles[f, 2] = t.org[t.prev[e ^ 1] ^ 1]
        else:
            for side in range(3):
                out_triangles[f, side] = -1


# ``build_by_corners`` over a device: the twins come from ``halfedge.halfedge_twins``, and each
# kernel runs a thread a corner. ``status`` counts, past the twins' two rejections, whatever else
# sends the list back to the host build: a repeated corner, a vertex whose fans the host build
# refuses, or a fan of more than ``DEVICE_FAN_CORNERS`` corners, whose serial walk is the host's.
DEVICE_BUILD_REFUSED = 2
DEVICE_FAN_CORNERS = wp.int32(512)


@wp.kernel(enable_backward=False)
def mark_edge_owners(
    corner_vertex: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    out_owners: wp.array[wp.int32],
    out_vertex_corners: wp.array[wp.vec4i],
    out_status: wp.array[wp.int32],
) -> None:
    """
    Flag the lower corner of every edge, and gather each vertex's corners.

    ``out_owners`` has one entry more than there are corners, zero, for the scan that numbers the
    edges. A vertex's row, zeroed, takes its corner count, how many of them start an open fan, the
    sum of those, and the negated complement of its lowest corner.
    """
    corner = wp.int32(wp.tid())
    n_corners = corner_vertex.shape[0]
    if corner == n_corners:
        out_owners[corner] = 0
        return
    v = corner_vertex[corner]
    if v == corner_vertex[next_corner(corner)]:
        wp.atomic_add(out_status, DEVICE_BUILD_REFUSED, 1)
    back = twin[corner]
    out_owners[corner] = wp.int32(back < 0 or corner < back)
    opens = wp.int32(back < 0)
    wp.atomic_add(out_vertex_corners, v, wp.vec4i(1, opens, opens * corner, 0))
    # A maximum over a zeroed slot, of a value that is positive for every corner.
    wp.atomic_max(out_vertex_corners, v, wp.vec4i(0, 0, 0, n_corners - corner))


@wp.kernel(enable_backward=False)
def link_corner_fans(
    corner_vertex: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    edge_ids: wp.array[wp.int32],
    vertex_corners: wp.array[wp.vec4i],
    out_corner_edge: wp.array[wp.int32],
    out_fan_next: wp.array[wp.int32],
    out_reached: wp.array[wp.int32],
    out_status: wp.array[wp.int32],
) -> None:
    """
    Write the number of a corner's half-edge, and walk the fan that starts at it.

    ``out_reached``, zeroed, takes how many corners the walks from each vertex pass, and
    ``out_fan_next`` as in ``build_by_corners``.
    """
    corner = wp.int32(wp.tid())
    v = corner_vertex[corner]
    back = twin[corner]
    owned = back < 0 or corner < back
    out_corner_edge[corner] = wp.where(
        owned, 2 * edge_ids[corner], 2 * edge_ids[wp.max(back, 0)] + 1
    )
    at = vertex_corners[v]
    lowest = corner_vertex.shape[0] - at[3]
    if back >= 0 and (at[1] > 0 or corner != lowest):
        return
    if at[0] > DEVICE_FAN_CORNERS or at[1] > 2:
        wp.atomic_add(out_status, DEVICE_BUILD_REFUSED, 1)
        return
    last = corner
    reached = wp.int32(1)
    while reached <= at[0]:
        following = twin[prev_corner(last)]
        if following < 0 or following == corner:
            break
        last = following
        reached += 1
    wp.atomic_add(out_reached, v, reached)
    if back < 0:
        out_fan_next[last] = wp.where(at[1] == 2, at[2] - corner, corner)


@wp.kernel(enable_backward=False)
def write_corner_records(
    t: HalfEdges,
    corner_vertex: wp.array[wp.int32],
    twin: wp.array[wp.int32],
    corner_edge: wp.array[wp.int32],
    fan_next: wp.array[wp.int32],
    vertex_corners: wp.array[wp.vec4i],
    reached: wp.array[wp.int32],
) -> None:
    """
    Write one corner's records, its face's entry edge and, from its lowest corner, its vertex's.

    ``t.count`` is the build's status. ``fan_next`` starts at 0, so that a refused list writes
    records in range.
    """
    corner = wp.int32(wp.tid())
    v = corner_vertex[corner]
    if corner % 3 == 0:
        t.edge_per_face[corner // 3] = corner_edge[corner]
    if corner == corner_vertex.shape[0] - vertex_corners[v][3]:
        t.edge_per_vertex[v] = corner_edge[corner]
        if reached[v] != vertex_corners[v][0]:
            wp.atomic_add(t.count, DEVICE_BUILD_REFUSED, 1)
    write_corner_record(t, corner_vertex, twin, corner_edge, fan_next, corner)


# The part of a mesh the rim smoothing of ``smooth_region_boundary(method="meshlib")`` reads and
# edits, cut out of the records ``write_corner_records`` left on the device: every face touching a
# vertex of the rim band (one in a region face and in another) or of the band's first ring. The host
# steps walk only those vertices' rings, whole in the piece, and a flip joins two of them. Edges,
# vertices and faces keep their order, which is what breaks the steps' ties, and a link that leaves
# the piece points its half-edge at itself.
REGION_SIDE = wp.int32(1)
OTHER_SIDE = wp.int32(2)
BOTH_SIDES = wp.int32(3)


@wp.kernel(enable_backward=False)
def mark_vertex_sides(
    faces: wp.array[wp.int32], region: wp.array[wp.bool], out_sides: wp.array[wp.int32]
) -> None:
    """Mark, in zeroed ``out_sides``, whether each vertex has a face in the region and one not."""
    f = wp.int32(wp.tid())
    side = wp.where(region[f], REGION_SIDE, OTHER_SIDE)
    for k in range(3):
        wp.atomic_or(out_sides, faces[3 * f + k], side)


@wp.kernel(enable_backward=False)
def mark_rim_ring(
    faces: wp.array[wp.int32], sides: wp.array[wp.int32], out_ring: wp.array[wp.int32]
) -> None:
    """Mark, in zeroed ``out_ring``, the rim band's vertices and their first ring."""
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    if sides[a] == BOTH_SIDES or sides[b] == BOTH_SIDES or sides[c] == BOTH_SIDES:
        out_ring[a] = 1
        out_ring[b] = 1
        out_ring[c] = 1


@wp.kernel(enable_backward=False)
def mark_rim_piece(
    t: HalfEdges,
    faces: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    n_edges: wp.int32,
    out_slots: wp.array[wp.int32],
) -> None:
    """
    Flag what the piece keeps: the mesh's edges, then its vertices, then its faces, for one scan.

    ``out_slots`` is zeroed, one longer than the three together.
    """
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    if ring[a] == 0 and ring[b] == 0 and ring[c] == 0:
        return
    out_slots[n_edges + a] = 1
    out_slots[n_edges + b] = 1
    out_slots[n_edges + c] = 1
    out_slots[n_edges + ring.shape[0] + f] = 1
    e = t.edge_per_face[f]
    for _side in range(3):
        out_slots[e // 2] = 1
        e = t.prev[edge_twin(e)]


@wp.func
def piece_half_edge(slots: wp.array[wp.int32], h: wp.int32, outside: wp.int32) -> wp.int32:
    # Half-edge ``h``'s number in the piece, ``outside`` where the piece leaves it out.
    slot = slots[h // 2]
    return wp.where(slots[h // 2 + 1] > slot, 2 * slot + h % 2, outside)


@wp.kernel(enable_backward=False)
def write_rim_piece(
    t: HalfEdges,
    vertices: wp.array[wp.vec3],
    region: wp.array[wp.bool],
    sides: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    n_edges: wp.int32,
    out_piece: HalfEdges,
    out_vertices: wp.array[wp.vec3],
    out_vertex_ids: wp.array[wp.int32],
    out_vertex_sides: wp.array[wp.int32],
    out_face_region: wp.array[wp.int32],
) -> None:
    """Write the piece's renumbered records, positions and marks; a thread an edge, vertex, face."""
    i = wp.int32(wp.tid())
    first_vertex = n_edges
    first_face = n_edges + vertices.shape[0]
    if i < n_edges and slots[i + 1] > slots[i]:
        for side in range(2):
            h = 2 * i + side
            local = 2 * slots[i] + side
            out_piece.next[local] = piece_half_edge(slots, t.next[h], local)
            out_piece.prev[local] = piece_half_edge(slots, t.prev[h], local)
            out_piece.org[local] = slots[first_vertex + t.org[h]] - slots[first_vertex]
            f = t.left[h]
            out_piece.left[local] = -1
            if f >= 0:
                slot = slots[first_face + f]
                if slots[first_face + f + 1] > slot:
                    out_piece.left[local] = slot - slots[first_face]
    if i < vertices.shape[0]:
        slot = slots[first_vertex + i]
        if slots[first_vertex + i + 1] > slot:
            v = slot - slots[first_vertex]
            out_piece.edge_per_vertex[v] = piece_half_edge(slots, t.edge_per_vertex[i], -1)
            out_vertices[v] = vertices[i]
            out_vertex_ids[v] = i
            out_vertex_sides[v] = sides[i]
    if i < region.shape[0]:
        slot = slots[first_face + i]
        if slots[first_face + i + 1] > slot:
            f = slot - slots[first_face]
            out_piece.edge_per_face[f] = piece_half_edge(slots, t.edge_per_face[i], -1)
            out_face_region[f] = wp.int32(region[i])


@wp.kernel(enable_backward=False)
def place_rim_piece(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    n_edges: wp.int32,
    piece_vertices: wp.array[wp.vec3],
    piece_faces: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    """Write the mesh with the edited piece in its place; a thread a vertex and a face."""
    i = wp.int32(wp.tid())
    if i < vertices.shape[0]:
        slot = slots[n_edges + i]
        if slots[n_edges + i + 1] > slot:
            out_vertices[i] = piece_vertices[slot - slots[n_edges]]
        else:
            out_vertices[i] = vertices[i]
    if i < faces.shape[0] // 3:
        first_face = n_edges + vertices.shape[0]
        slot = slots[first_face + i]
        kept = slots[first_face + i + 1] > slot
        for k in range(3):
            if kept:
                out_faces[3 * i + k] = piece_faces[3 * (slot - slots[first_face]) + k]
            else:
                out_faces[3 * i + k] = faces[3 * i + k]
