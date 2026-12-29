import warp as wp

from ordito.constants import FLOAT32_INF_CONSTANT
from ordito.kernels.algorithms.connected_components import ecl_hook_pair
from ordito.kernels.array import (
    binary_search_index_left,
    declare_map_signatures,
    map_probe,
    pack_directed_key,
    pack_edge_key,
    scanned_count,
)
from ordito.kernels.halfedge import halfedge_endpoints
from ordito.kernels.predicates import vector_angle
from ordito.kernels.scatter import claim_row_slot
from ordito.kernels.triangles import (
    corner_triple,
    face_normals_and_area,
    face_pair_angle,
    ordered_normal_angle,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def write_face_edge_keys(
    faces: wp.array[wp.int32],
    f: wp.int32,
    slot: wp.int32,
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
) -> None:
    # The three undirected edge keys of face ``f``, in corner order, at ``slot .. slot + 2``.
    # Every caller here but ``selection.compact_submesh`` passes ``slot = 3f``: edge
    # ``3f + k`` then belongs to face ``f``, which is what lets ``edge_pairs_to_face_pairs`` and
    # ``edge_endpoints`` recover everything else from an edge index alone.
    #
    # ``pack_edge_key`` is byte-identical to what ``pack_indices`` produces for the sorted edge row
    # ``[min, max]``, which is what keeps the radix sort's key order -- and so the adjacency row
    # order -- the same as the composed ``faces_to_edges`` + ``pack_indices`` path.
    i0, i1, i2 = corner_triple(faces, f)
    out_keys[slot + 0] = pack_edge_key(i0, i1, base)
    out_keys[slot + 1] = pack_edge_key(i1, i2, base)
    out_keys[slot + 2] = pack_edge_key(i2, i0, base)


@wp.kernel
def face_edge_keys(
    faces: wp.array[wp.int32], base: wp.uint64, out_keys: wp.array[wp.uint64]
) -> None:
    # One launch in place of ``faces_to_edges`` + ``pack_indices``, so the intermediate
    # ``(3F, 2)`` edge rows are never materialized. ``remesh.begin_decimation_pass`` writes the same
    # keys over a fixed-capacity buffer, differing only in a sentinel key past the live faces.
    f = wp.int32(wp.tid())
    write_face_edge_keys(faces, f, 3 * f, base, out_keys)


@wp.func
def write_face_edge_keys_and_order(
    faces: wp.array[wp.int32],
    f: wp.int32,
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # Face ``f``'s three edge keys at ``3f .. 3f + 2`` and the identity payload beside them
    # (``face_edge_keys_and_order``; ``remesh.compact_surviving_faces`` writes the compacted faces'
    # keys for the next pass's sort as it moves them).
    write_face_edge_keys(faces, f, 3 * f, base, out_keys)
    for k in range(3):
        out_order[3 * f + k] = 3 * f + k


@wp.kernel
def face_edge_keys_and_order(
    faces: wp.array[wp.int32],
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``face_edge_keys`` plus the identity payload ``radix_sort_pairs`` carries, written
    # straight into the first half of the sort's double-width buffers: no key copy, and no
    # separate identity fill. The upper halves are sort scratch and are never initialized.
    f = wp.int32(wp.tid())
    write_face_edge_keys_and_order(faces, f, base, out_keys, out_order)


@wp.func
def edge_endpoints(faces: wp.array[wp.int32], edge_index: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The sorted endpoints of edge ``3f + c``, recovered from the edge index alone: halfedge
    # ``3f + c`` (``halfedge.halfedge_endpoints``) spans ``(v[c], v[(c + 1) % 3])``, matching
    # ``kernels/edges.py:faces_to_edges``, so this reproduces exactly the row
    # ``faces_to_edges(sorted=True)`` would have written there.
    a, b = halfedge_endpoints(faces, edge_index)
    return wp.min(a, b), wp.max(a, b)


# The most edges of a bucket of ``bucketed_edge_ranks``, whose every entry reads all of its bucket:
# a vertex with more keeps the radix sort.
EDGE_BUCKET_LIMIT = 128
# Faces a sampled one of ``count_edge_buckets_by_end``'s test of the index order.
EDGE_ORDER_STRIDE = 1024


@wp.kernel
def count_edge_buckets_by_end(
    faces: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_counts: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # The sizes of ``bucketed_edge_ranks``' buckets, a vertex's the edges it is the higher end of,
    # counted a slot late so that an inclusive scan from the second leaves the buckets' starts.
    # ``out_findings[0]`` is set where the buckets will not do: an index outside
    # ``[0, n_vertices)`` or a bucket over ``EDGE_BUCKET_LIMIT``. ``out_findings[1]`` counts the
    # sampled faces whose next one lies far off in the index order.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    if wp.min(a, wp.min(b, c)) < 0 or wp.max(a, wp.max(b, c)) >= n_vertices:
        out_findings[0] = 1
        return
    fullest = wp.atomic_add(out_counts, wp.max(a, b) + 1, 1)
    fullest = wp.max(fullest, wp.atomic_add(out_counts, wp.max(b, c) + 1, 1))
    fullest = wp.max(fullest, wp.atomic_add(out_counts, wp.max(c, a) + 1, 1))
    if fullest >= EDGE_BUCKET_LIMIT:
        out_findings[0] = 1
    if f % EDGE_ORDER_STRIDE == 0 and 3 * f + 3 < faces.shape[0]:
        if wp.abs(faces[3 * f + 3] - a) > n_vertices // 16:
            wp.atomic_add(out_findings, 1, 1)


@wp.kernel
def scatter_edges_by_end(
    faces: wp.array[wp.int32],
    findings: wp.array[wp.int32],
    cursors: wp.array[wp.int32],
    out_buckets: wp.array[wp.vec2i],
) -> None:
    # Each halfedge as ``(lower end, halfedge)`` in the bucket of its higher end, in any order.
    # ``cursors`` holds the bucket starts and is advanced in place to their ends. Nothing is written
    # where ``count_edge_buckets_by_end`` found the buckets unfit.
    if findings[0] != 0:
        return
    h = wp.int32(wp.tid())
    low, high = edge_endpoints(faces, h)
    out_buckets[wp.atomic_add(cursors, high, 1)] = wp.vec2i(low, h)


@wp.kernel
def bucketed_edge_ranks(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    base: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``face_edge_keys_and_order`` sorted as the radix sort leaves it: the key's high digit is the
    # edge's higher end, so an entry's place is its bucket's start and its rank there by
    # ``(lower end, halfedge)``. A thread an entry, not a bucket: 0.5x on ``dragon``.
    entry = buckets[wp.int32(wp.tid())]
    low = entry[0]
    h = entry[1]
    _low, high = edge_endpoints(faces, h)
    place = wp.int32(0)
    if high > 0:
        place = ends[high - 1]
    for slot in range(place, ends[high]):
        other = buckets[slot]
        if other[0] < low or (other[0] == low and other[1] < h):
            place += 1
    out_keys[place] = pack_directed_key(low, high, base)
    out_order[place] = h


@wp.func
def edge_bucket(
    faces: wp.array[wp.int32], ends: wp.array[wp.int32], h: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # The higher end of halfedge ``h``'s edge, and the slots ``[start, end)`` of its bucket.
    _low, high = edge_endpoints(faces, h)
    start = wp.int32(0)
    if high > 0:
        start = ends[high - 1]
    return high, start, ends[high]


@wp.kernel
def mark_bucketed_edges(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    findings: wp.array[wp.int32],
    exact: wp.int32,
    buckets: wp.array[wp.vec2i],
    out_edges: wp.array[wp.int32],
) -> None:
    # Of the slots of ``scatter_edges_by_end``'s buckets holding one edge, the first is marked by
    # its halfedge ``h`` turned to ``-1 - h``, where the edge has ``exact`` halfedges (any number
    # for 0), and counted a slot late among its bucket's: an inclusive scan from the second leaves
    # ``emit_bucketed_unique_edges``' first edge of every bucket. Unfit buckets were not written.
    if findings[0] != 0:
        return
    i = wp.int32(wp.tid())
    entry = buckets[i]
    high, start, end = edge_bucket(faces, ends, entry[1])
    if exact != 0:
        count = wp.int32(0)
        for slot in range(start, end):
            if buckets[slot][0] == entry[0]:
                count += 1
        if count != exact:
            return
    for slot in range(start, i):
        if buckets[slot][0] == entry[0]:
            return
    buckets[i] = wp.vec2i(entry[0], -1 - entry[1])
    wp.atomic_add(out_edges, high + 1, 1)


@wp.func
def bucketed_edge(
    faces: wp.array[wp.int32],
    ends: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    edges: wp.array[wp.int32],
    i: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32, wp.int32, wp.int32]:
    # Slot ``i``'s edge after ``mark_bucketed_edges``: ``(h, low, high, e, count, mate)``, its
    # halfedge, its ends, its place among the marked edges in ascending key order, its halfedges'
    # count and another one of them (``h`` where there is none).
    low = buckets[i][0]
    h = buckets[i][1]
    h = wp.where(h < 0, -1 - h, h)
    high, start, end = edge_bucket(faces, ends, h)
    e = edges[high]
    count = wp.int32(0)
    mate = h + 0
    for slot in range(start, end):
        other = buckets[slot]
        if other[0] == low:
            count += 1
            if slot != i:
                mate = wp.where(other[1] < 0, -1 - other[1], other[1])
        elif other[0] < low and other[1] < 0:
            e += 1
    return h, low, high, e, count, mate


@wp.func
def write_edge_row(
    faces: wp.array[wp.int32], edge_index: wp.int32, row: wp.int32, out_edges: wp.array2d[wp.int32]
) -> None:
    # Write edge ``edge_index``'s sorted endpoints (``edge_endpoints``) as row ``row`` of an
    # ``(m, 2)`` edge table: how every kernel emitting a unique-edge row from a representative
    # corner fills it, with no ``(3 * n_faces, 2)`` table to gather from.
    a, b = edge_endpoints(faces, edge_index)
    out_edges[row, 0] = a
    out_edges[row, 1] = b


@wp.func
def sorted_pair_faces(edge_0: wp.int32, edge_1: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The faces owning two grouped halfedges, lower first: edge ``e`` belongs to face ``e // 3``,
    # and the ascending pair is the row ``face_adjacency`` writes for them.
    f0 = edge_0 // 3
    f1 = edge_1 // 3
    return wp.min(f0, f1), wp.max(f0, f1)


@wp.func
def write_adjacency_row(
    faces: wp.array[wp.int32],
    edges_sorted: wp.array2d[wp.int32],
    edge_0: wp.int32,
    edge_1: wp.int32,
    row: wp.int32,
    out_adjacency: wp.array2d[wp.int32],
    out_edges: wp.array2d[wp.int32],
) -> None:
    # Two halfedge indices sharing a key -> row ``row`` of ``face_adjacency``: the ascending pair
    # of faces owning them, and with ``out_edges`` (a null descriptor otherwise) the shared edge.
    # The owning face of edge ``e`` is just ``e // 3``, and ordering two values needs no sort
    # kernel. The shared edge is the first halfedge's sorted endpoints: from a caller-supplied
    # ``edges_sorted`` row when one is given (a null descriptor otherwise), else recovered from
    # the halfedge index through ``edge_endpoints``, so no ``(3 * n_faces, 2)`` edge table has to
    # exist to gather it from. Both selectors are warp-uniform.
    low, high = sorted_pair_faces(edge_0, edge_1)
    out_adjacency[row, 0] = low
    out_adjacency[row, 1] = high
    if out_edges.shape[0] > 0:
        if edges_sorted.shape[0] > 0:
            out_edges[row, 0] = edges_sorted[edge_0, 0]
            out_edges[row, 1] = edges_sorted[edge_0, 1]
        else:
            write_edge_row(faces, edge_0, row, out_edges)


@wp.kernel
def edge_pairs_to_face_pairs(
    faces: wp.array[wp.int32],
    edges_sorted: wp.array2d[wp.int32],
    edge_groups: wp.array2d[wp.int32],
    out_adjacency: wp.array2d[wp.int32],
    out_edges: wp.array2d[wp.int32],
) -> None:
    # ``write_adjacency_row`` for every row of an ``(m, 2)`` halfedge-pair table.
    tid = wp.int32(wp.tid())
    write_adjacency_row(
        faces, edges_sorted, edge_groups[tid, 0], edge_groups[tid, 1], tid, out_adjacency, out_edges
    )


@wp.func
def shared_edge_pair(
    faces: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    i: wp.int32,
) -> tuple[wp.int32, wp.int32, wp.int32]:
    # The adjacency row at position ``i`` of ``adjacency._shared_edge_pairs``' tables and the two
    # halfedges on its edge, lower first, or row ``-1`` where no edge of exactly two starts there.
    #
    # Given ``buckets``, those of ``mark_bucketed_edges`` at ``exact`` two: ``starts`` their ends
    # and ``order`` each one's first row. Without, the sorted halfedge keys: ``starts`` the in-place
    # inclusive scan of the exact-pair starts (``grouping.mark_group_starts`` at length two), so a
    # position starts a pair exactly where the scan steps and the exclusive offset is the pair's
    # row -- ``grouping.emit_groups``' compaction. The rows are in ascending key order either way.
    if buckets.shape[0] == 0:
        row, count = scanned_count(starts, i)
        if count == 0:
            return -1, 0, 0
        return row, order[i], order[i + 1]
    if buckets[i][1] >= 0:
        return -1, 0, 0
    h, _low, _high, e, _count, mate = bucketed_edge(faces, starts, buckets, order, i)
    return e, wp.min(h, mate), wp.max(h, mate)


@wp.kernel
def emit_sorted_face_pairs(
    faces: wp.array[wp.int32],
    edges_sorted: wp.array2d[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    out_adjacency: wp.array2d[wp.int32],
    out_edges: wp.array2d[wp.int32],
) -> None:
    # ``write_adjacency_row`` a shared edge (``shared_edge_pair``), the pair's faces and edge
    # written in the launch that compacts them rather than from an intermediate ``(m, 2)`` table.
    row, h0, h1 = shared_edge_pair(faces, starts, order, buckets, wp.int32(wp.tid()))
    if row >= 0:
        write_adjacency_row(faces, edges_sorted, h0, h1, row, out_adjacency, out_edges)


@wp.func
def mate_pair_faces(mates: wp.array[wp.int32], h: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The face-adjacency graph as one edge per halfedge, for a union-find: the lower halfedge of a
    # pair (``halfedge.halfedge_mates``) gives the ``edge_pairs_to_face_pairs`` pair, every other
    # halfedge a self-loop on its own face, which the union-find ignores. No pair table is
    # compacted, so nothing is sized by a host read, and the labels -- each component's smallest
    # face id -- are the ones the compacted adjacency gives.
    f0 = h // 3
    f1 = f0
    mate = mates[h]
    if mate > h:
        f1 = mate // 3
    return f0, f1


@wp.kernel
def mate_pair_prehook(mates: wp.array[wp.int32], out_parents: wp.array[wp.int32]) -> None:
    # ``connected_components.ecl_init_parent_edges`` over ``mate_pair_faces``' edges, formed in
    # the thread, from no identity forest: one thread per face writes its own parent. The edges
    # touching face ``f`` are its halfedges' pairs, each hooked by the pair's lower halfedge, so
    # the smallest face across them is exactly what the ``atomic_min``s over an ``arange`` would
    # have left, without that launch. A mate below ``h`` counts only when it names ``h`` back,
    # the pair ``mate_pair_hook`` hooks from its side, so every edge folded here is a hooked one.
    f = wp.int32(wp.tid())
    parent = f
    for k in range(3):
        h = wp.int32(3) * f + k
        mate = mates[h]
        if mate > h or (mate >= 0 and mates[mate] == h):
            parent = wp.min(parent, mate // 3)
    out_parents[f] = parent


@wp.kernel
def mate_pair_hook(mates: wp.array[wp.int32], parents: wp.array[wp.int32]) -> None:
    # ``connected_components.ecl_hook_edges`` over the same edges, after ``mate_pair_prehook``.
    # A thread per halfedge, two in three a self-loop. A thread per face hooking its own pairs
    # (``mate > h``) gave the same labels at 0.83-0.89x this kernel's device time on dragon to
    # lucy but 1.25-1.3x on bunny, 1-4 % of the call either way (2026-11-06): declined.
    f0, f1 = mate_pair_faces(mates, wp.int32(wp.tid()))
    ecl_hook_pair(parents, f0, f1)


@wp.func
def unshared_vertex(
    v0: wp.int32, v1: wp.int32, v2: wp.int32, e0: wp.int32, e1: wp.int32
) -> wp.int32:
    result = wp.int32(-1)
    count = wp.int32(0)
    if v0 != e0 and v0 != e1:
        result = v0
        count = count + wp.int32(1)
    if v1 != e0 and v1 != e1:
        if count == wp.int32(0):
            result = v1
        count = count + wp.int32(1)
    if v2 != e0 and v2 != e1:
        if count == wp.int32(0):
            result = v2
        count = count + wp.int32(1)
    if count != wp.int32(1):
        return wp.int32(-1)
    return result


@wp.kernel
def face_adjacency_unshared(
    faces: wp.array[wp.int32],
    face_adjacency: wp.array2d[wp.int32],
    face_adjacency_edges: wp.array2d[wp.int32],
    out_unshared: wp.array2d[wp.int32],
) -> None:
    tid = wp.int32(wp.tid())
    a0, a1, a2 = corner_triple(faces, face_adjacency[tid, 0])
    b0, b1, b2 = corner_triple(faces, face_adjacency[tid, 1])
    e0 = face_adjacency_edges[tid, 0]
    e1 = face_adjacency_edges[tid, 1]
    out_unshared[tid, 0] = unshared_vertex(a0, a1, a2, e0, e1)
    out_unshared[tid, 1] = unshared_vertex(b0, b1, b2, e0, e1)


@wp.func
def edge_pair_topology(
    faces: wp.array[wp.int32], edge_0: wp.int32, edge_1: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32, wp.int32, wp.int32]:
    # Everything a manifold edge's two grouped halfedge indices determine: the sorted endpoints of
    # the edge they share, the two faces owning them, and each face's opposite apex. No edge table
    # and no adjacency table is read -- a halfedge index already encodes its face as ``edge // 3``.
    #
    # Shared with ``remesh.emit_flip_topology``, which wants the identical six values and differs
    # only in where it puts them: a scan-derived slot rather than a thread row, plus the adjacency
    # pair itself. It lives here because the quantity is edge topology, not a remeshing step.
    shared_a, shared_b = edge_endpoints(faces, edge_0)
    face_0 = edge_0 // 3
    face_1 = edge_1 // 3
    i0, i1, i2 = corner_triple(faces, face_0)
    j0, j1, j2 = corner_triple(faces, face_1)
    unshared_0 = unshared_vertex(i0, i1, i2, shared_a, shared_b)
    unshared_1 = unshared_vertex(j0, j1, j2, shared_a, shared_b)
    return shared_a, shared_b, face_0, face_1, unshared_0, unshared_1


@wp.kernel
def emit_sorted_unshared(
    faces: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    out_unshared: wp.array2d[wp.int32],
) -> None:
    # Same answer as ``face_adjacency_unshared`` with no edge table and no adjacency table,
    # compacted off the sorted halfedge keys exactly as ``emit_sorted_face_pairs`` compacts the
    # pairs, so the rows align with ``face_adjacency``'s. Column order follows that kernel, which
    # emits the face pair ascending.
    row, h0, h1 = shared_edge_pair(faces, starts, order, buckets, wp.int32(wp.tid()))
    if row < 0:
        return
    _shared_a, _shared_b, face_0, face_1, unshared_0, unshared_1 = edge_pair_topology(faces, h0, h1)
    if face_0 <= face_1:
        out_unshared[row, 0] = unshared_0
        out_unshared[row, 1] = unshared_1
    else:
        out_unshared[row, 0] = unshared_1
        out_unshared[row, 1] = unshared_0


@wp.func
def normal_pair_angle(face_normals: wp.array[wp.vec3], f0: wp.int32, f1: wp.int32) -> wp.float32:
    # The angle between two faces' held unit normals: what ``face_adjacency_angles`` returns for a
    # row, whether the row comes from a table (``face_adjacency_angles``) or off the sorted keys
    # (``emit_sorted_normal_angles``), lower face first (``triangles.ordered_normal_angle``).
    return ordered_normal_angle(f0, face_normals[f0], f1, face_normals[f1])


@wp.kernel
def face_adjacency_angles(
    face_normals: wp.array[wp.vec3],
    face_adjacency: wp.array2d[wp.int32],
    out_angles: wp.array[wp.float32],
) -> None:
    tid = wp.int32(wp.tid())
    out_angles[tid] = normal_pair_angle(
        face_normals, face_adjacency[tid, 0], face_adjacency[tid, 1]
    )


@wp.kernel
def emit_sorted_normal_angles(
    face_normals: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    out_angles: wp.array[wp.float32],
) -> None:
    # ``face_adjacency_angles`` for a caller holding normals but no table: the pairs compacted off
    # the sorted halfedge keys as ``emit_sorted_face_pairs`` compacts them, lower face first, so
    # the rows align with ``face_adjacency``'s and no pair table is written. ``emit_sorted_angles``
    # is the same emit forming the normals from the positions.
    row, h0, h1 = shared_edge_pair(faces, starts, order, buckets, wp.int32(wp.tid()))
    if row < 0:
        return
    low, high = sorted_pair_faces(h0, h1)
    out_angles[row] = normal_pair_angle(face_normals, low, high)


@wp.kernel
def face_adjacency_angles_from_positions(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_adjacency: wp.array2d[wp.int32],
    out_angles: wp.array[wp.float32],
) -> None:
    # ``face_adjacency_angles`` for a caller with the pair table but no normals: each normal is
    # ``face_normals_and_area``'s, the one ``triangles.face_normals_and_areas`` would have stored,
    # formed here where it is read, so the angles are bit-identical and no per-face table is built.
    # The two kernels differ only in where a normal comes from.
    tid = wp.int32(wp.tid())
    out_angles[tid] = face_pair_angle(
        vertices, faces, face_adjacency[tid, 0], face_adjacency[tid, 1]
    )


@wp.kernel
def scatter_vertex_faces(
    faces: wp.array[wp.int32], out_offsets: wp.array[wp.int32], out_vertex_faces: wp.array[wp.int32]
) -> None:
    # Vertex-to-face CSR payload. Row order is arrival order and therefore arbitrary: the wrapper's
    # path when ``ordito.config`` does not ask for reproducible results (``corner_face`` and
    # ``emit_sorted_vertex_faces`` below are the other). A rotational order would need halfedge
    # twins and would refuse a vertex-non-manifold mesh, which the decimator that consumes this
    # must not do.
    #
    # Over an offsets buffer holding each row's start in entry ``v + 1``, which the claims advance
    # to the row's end (``scatter.claim_row_slot``): ``adjacency.vertex_face_adjacency`` counts the
    # corners into ``out_offsets[2:]`` and scans them there, and
    # ``vertex_face_adjacency_from_counts`` scans the caller's counts exclusively in behind entry 0
    # and zeroes nothing, so entry 0 is written here. ``graph.scatter_neighbor_lists`` is the same
    # fill with the other endpoint of an edge as the payload.
    f = wp.int32(wp.tid())
    if f == 0:
        out_offsets[0] = 0
    for k in range(3):
        v = faces[f * 3 + k]
        out_vertex_faces[claim_row_slot(out_offsets, v)] = f


@wp.func
def corner_face(corner: wp.int32) -> wp.int32:
    """Return the face a flat face-buffer corner belongs to."""
    # Mapped over the stable sort of the face buffer, it gives ``scatter_vertex_faces``' payload
    # with every row in ascending face order: its reproducible form on the CPU
    # (``emit_sorted_vertex_faces`` is CUDA's).
    return corner // 3


@wp.kernel
def emit_sorted_vertex_faces(
    sorted_vertices: wp.array[wp.int32],
    order: wp.array[wp.int32],
    out_vertex_faces: wp.array[wp.int32],
    out_offsets: wp.array[wp.int32],
) -> None:
    # ``scatter_vertex_faces``' CSR in its reproducible form on CUDA, off one stable sort of the
    # face buffer: sorted position ``i`` is corner ``order[i]`` (``corner_face``), so the payload
    # lists every row in ascending face order, and row ``v`` starts at the first sorted position
    # whose vertex reaches ``v``. Launched over ``max(3 * n_faces, n_vertices + 1)``, so the corner
    # counts, their scan and a separate payload map are never needed. Each start is searched: a
    # fill from the sorted side (``polyline.init_ear_clip``) writes a run of unreferenced
    # vertices from one thread.
    #
    # Not on the CPU, which keeps the counts, their scan and the ``corner_face`` map: there the
    # searches cost 1.4-1.6x the call from 20 k faces, a serial walk over the sorted corners
    # 1.1x, and even this kernel launched for the payload alone 1.08-1.10x the map (a body the CPU
    # compiler no longer inlines into its per-thread loop).
    t = wp.int32(wp.tid())
    if t < sorted_vertices.shape[0]:
        out_vertex_faces[t] = corner_face(order[t])
    if t < out_offsets.shape[0]:
        out_offsets[t] = binary_search_index_left(sorted_vertices, t)


@wp.func
def unshared_projection(
    vertices: wp.array[wp.vec3], normal: wp.vec3, origin: wp.int32, other: wp.int32
) -> wp.float32:
    # Signed distance of a face pair's second unshared vertex ``other`` above the first face's
    # plane, measured from the shared edge's first endpoint ``origin``: the convexity rule
    # ``face_adjacency_convex`` thresholds and ``curvature.face_pair_dihedrals`` signs its angle by.
    #
    # ``unshared_vertex`` returns -1 for a degenerate second face (it does not have exactly one
    # vertex off the shared edge), and that sentinel is not a valid index into ``vertices`` --
    # reading it would be an out-of-bounds access. There is
    # no meaningful projection for a degenerate face, so it reports as never locally convex
    # (+inf is never < TOLERANCE_MERGE) rather than being read as an arbitrary finite value.
    if other < wp.int32(0):
        return FLOAT32_INF_CONSTANT
    return wp.dot(vertices[other] - vertices[origin], normal)


@wp.func
def adjacency_projection(
    vertices: wp.array[wp.vec3],
    face_normals: wp.array[wp.vec3],
    face_adjacency: wp.array2d[wp.int32],
    face_adjacency_edges: wp.array2d[wp.int32],
    face_adjacency_unshared: wp.array2d[wp.int32],
    row: wp.int32,
) -> wp.float32:
    # ``unshared_projection`` for adjacency row ``row``, read from the precomputed tables: the
    # quantity ``face_adjacency_projections`` returns and ``face_adjacency_convex`` thresholds.
    return unshared_projection(
        vertices,
        face_normals[face_adjacency[row, 0]],
        face_adjacency_edges[row, 0],
        face_adjacency_unshared[row, 1],
    )


@wp.func
def store_projection(
    row: wp.int32,
    projection: wp.float32,
    tolerance: wp.float32,
    out_projections: wp.array[wp.float32],
    out_convex: wp.array[wp.bool],
) -> None:
    # A pair's projection into ``out_projections`` and its ``< tolerance`` convexity into
    # ``out_convex``, each a null descriptor or not: ``face_adjacency_projections`` and
    # ``face_adjacency_convex`` are one kernel, the threshold taken in the launch where the
    # wrapper once wrote the ``(m,)`` projections and ``wp.map``ped a comparison over them.
    if out_projections.shape[0] > 0:
        out_projections[row] = projection
    if out_convex.shape[0] > 0:
        out_convex[row] = projection < tolerance


@wp.kernel
def face_adjacency_projections(
    vertices: wp.array[wp.vec3],
    face_normals: wp.array[wp.vec3],
    face_adjacency: wp.array2d[wp.int32],
    face_adjacency_edges: wp.array2d[wp.int32],
    face_adjacency_unshared: wp.array2d[wp.int32],
    tolerance: wp.float32,
    out_projections: wp.array[wp.float32],
    out_convex: wp.array[wp.bool],
) -> None:
    # Each table row's projection and convexity (``store_projection``).
    tid = wp.int32(wp.tid())
    projection = adjacency_projection(
        vertices, face_normals, face_adjacency, face_adjacency_edges, face_adjacency_unshared, tid
    )
    store_projection(tid, projection, tolerance, out_projections, out_convex)


@wp.func
def sorted_pair_normals_and_projection(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], edge_0: wp.int32, edge_1: wp.int32
) -> tuple[wp.vec3, wp.vec3, wp.float32]:
    # A pair's two face normals, lower face first, and its ``unshared_projection``, straight from
    # the two grouped halfedges: what ``adjacency_projection`` and ``face_adjacency_angles`` read
    # from the ``face_adjacency`` / ``face_adjacency_edges`` / ``face_adjacency_unshared`` /
    # ``face_normals`` tables, formed in the thread instead. The normals are
    # ``face_normals_and_area``'s, the ones ``triangles.face_normals_and_areas`` writes, and the
    # unshared columns follow ``emit_sorted_unshared``, so every value is bit-identical.
    shared_a, _shared_b, face_0, face_1, unshared_0, unshared_1 = edge_pair_topology(
        faces, edge_0, edge_1
    )
    low = wp.min(face_0, face_1)
    high = wp.max(face_0, face_1)
    other = wp.where(face_0 <= face_1, unshared_1, unshared_0)
    normal_low, _area_low = face_normals_and_area(vertices, faces, low)
    normal_high, _area_high = face_normals_and_area(vertices, faces, high)
    projection = unshared_projection(vertices, normal_low, shared_a, other)
    return normal_low, normal_high, projection


@wp.kernel
def emit_sorted_projections(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    tolerance: wp.float32,
    out_projections: wp.array[wp.float32],
    out_convex: wp.array[wp.bool],
) -> None:
    # ``face_adjacency_projections`` with no table supplied, compacted off the sorted halfedge keys
    # exactly as ``emit_sorted_face_pairs`` compacts the pairs, so the rows align with
    # ``face_adjacency``'s.
    row, h0, h1 = shared_edge_pair(faces, starts, order, buckets, wp.int32(wp.tid()))
    if row < 0:
        return
    _normal_low, _normal_high, projection = sorted_pair_normals_and_projection(
        vertices, faces, h0, h1
    )
    store_projection(row, projection, tolerance, out_projections, out_convex)


@wp.kernel
def emit_sorted_angles(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    order: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    out_angles: wp.array[wp.float32],
) -> None:
    # ``face_adjacency_angles`` with nothing supplied: ``vector_angle`` of the pair's two normals,
    # lower face first, as the table kernel reads them.
    row, h0, h1 = shared_edge_pair(faces, starts, order, buckets, wp.int32(wp.tid()))
    if row < 0:
        return
    normal_low, normal_high, _projection = sorted_pair_normals_and_projection(
        vertices, faces, h0, h1
    )
    out_angles[row] = vector_angle(normal_low, normal_high)


def _declare_map_kernels() -> None:
    """
    Pre-declare this module's forking ``wp.map`` signatures so each builds one module, not three.

    See ``kernels/array.py::declare_map_signatures`` for why this exists, how the table was
    derived and what forks a ``wp.map`` module. ``corner_face`` maps a corner permutation, whose
    length is a multiple of three, so only the dense form is reachable.
    """
    declare_map_signatures([(corner_face, (map_probe(wp.int32),), wp.int32)])


_declare_map_kernels()
