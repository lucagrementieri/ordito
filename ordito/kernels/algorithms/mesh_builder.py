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
"""

import warp as wp

from ordito.kernels.array import edge_twin
from ordito.kernels.halfedge import HalfEdges, find_edge, make_edge, set_left, set_org, splice
from ordito.kernels.predicates import vector_angle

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
def add_face(t: HalfEdges, f: wp.int32, vs: wp.vec3i) -> wp.int32:
    # Add one triangle, its checks in this order: a repeated
    # vertex or a directed edge that already has a left face fails, two existing edges at a vertex
    # that are not consecutive in its ring fail, a vertex that shares no edge with the face and has
    # not exactly one gap defers.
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
            ei = find_edge(t, vs[i], vs[i1])
            e[i] = ei
            if ei >= 0:
                if t.left[ei] >= 0:
                    return ADD_FAIL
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
            result = add_face(t, face, wp.vec3i(tris[face, 0], tris[face, 1], tris[face, 2]))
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
