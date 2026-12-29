import warp as wp

from ordito.kernels.array import (
    pack_directed_key,
    pack_index_triple,
    rotate_min_first,
    splitmix64_finalize,
    to_vec3d,
)
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})


@wp.func
def mapped_corner(
    vertex_map: wp.array[wp.int32], index: wp.int32, n_vertices: wp.int32
) -> tuple[wp.int32, wp.int32]:
    # A corner index read through ``vertex_map`` (the identity when it is ``None``), with ``1`` in
    # the second slot when the index is outside ``[0, n_vertices)``. Through a map such a corner is
    # read as ``0``, so the gather stays inside the map; the identity keeps it as it is. Either way
    # a caller holding a flag answers ``False`` whatever key the face then packs.
    bad = wp.where(index < 0 or index >= n_vertices, wp.int32(1), wp.int32(0))
    if vertex_map.shape[0] == 0:
        return index, bad
    if bad != 0:
        return wp.int32(0), bad
    return vertex_map[index], bad


@wp.func
def canonical_corner_triple(
    faces: wp.array[wp.int32], vertex_map: wp.array[wp.int32], f: wp.int32, n_vertices: wp.int32
) -> tuple[wp.int32, wp.int32, wp.int32, wp.int32]:
    # Face ``f``'s corners mapped through ``vertex_map`` and rotated to start at the smallest, which
    # keeps the winding; the fourth slot is non-zero when a corner was out of range. Shared by the
    # key pass and the emit, which must write exactly the row the key ordered.
    i0, i1, i2 = corner_triple(faces, f)
    a, bad_a = mapped_corner(vertex_map, i0, n_vertices)
    b, bad_b = mapped_corner(vertex_map, i1, n_vertices)
    c, bad_c = mapped_corner(vertex_map, i2, n_vertices)
    r0, r1, r2 = rotate_min_first(a, b, c)
    return r0, r1, r2, bad_a + bad_b + bad_c


# The most rows of a bucket of ``claim_canonical_rows`` and ``rank_canonical_rows``, whose every
# reader walks the bucket it lands in: a longer one (a hub vertex) leaves the call to the sort.
ROW_BUCKET_LIMIT = 128


@wp.kernel
def count_canonical_rows(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_counts: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # The faces led by each vertex (their smallest corner), counted a slot late so that an inclusive
    # scan from the second leaves the buckets' starts. ``out_findings[0]`` is raised by a corner out
    # of range, ``out_findings[1]`` by a bucket over ``ROW_BUCKET_LIMIT``: plain stores, since every
    # writer stores the same value.
    a, _b, _c, bad = canonical_corner_triple(faces, vertex_map, wp.int32(wp.tid()), n_vertices)
    if bad != 0:
        out_findings[0] = 1
        return
    if wp.atomic_add(out_counts, a + 1, 1) >= ROW_BUCKET_LIMIT:
        out_findings[1] = 1


@wp.kernel
def scatter_canonical_rows(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    cursors: wp.array[wp.int32],
    out_rows: wp.array[wp.int32],
) -> None:
    # Each face's last two corners, a pair a slot, in the bucket of its first, in any order.
    # ``cursors`` holds the buckets' starts and is advanced in place to their ends.
    a, b, c, bad = canonical_corner_triple(faces, vertex_map, wp.int32(wp.tid()), n_vertices)
    if bad != 0:
        return
    slot = wp.atomic_add(cursors, a, 1)
    out_rows[2 * slot] = b
    out_rows[2 * slot + 1] = c


@wp.func
def row_bucket(ends: wp.array[wp.int32], bucket: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The slots ``[start, end)`` of ``bucket``, with a negative ``end`` where it is over
    # ``ROW_BUCKET_LIMIT``: a loop over it runs no slot.
    start = wp.int32(0)
    if bucket > 0:
        start = ends[bucket - 1]
    end = ends[bucket]
    return start, wp.where(end - start > ROW_BUCKET_LIMIT, wp.int32(-1), end)


@wp.kernel
def claim_canonical_rows(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    ends: wp.array[wp.int32],
    rows: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # Face ``f`` of the other side takes the first slot of its bucket holding its row that no other
    # face took, the slot's first corner turned negative; ``out_findings[0]`` is raised where none
    # is left. The sides have as many faces, so they hold the same rows where every claim succeeds,
    # whatever order the claims came in. A bucket too long to walk claims and raises nothing.
    a, b, c, bad = canonical_corner_triple(faces, vertex_map, wp.int32(wp.tid()), n_vertices)
    if bad == 0:
        start, end = row_bucket(ends, a)
        if end < 0:
            return
        for slot in range(start, end):
            if rows[2 * slot] == b and rows[2 * slot + 1] == c:
                if wp.atomic_cas(rows, 2 * slot, b, -1 - b) == b:
                    return
    out_findings[0] = 1


@wp.kernel
def rank_canonical_rows(
    ends: wp.array[wp.int32], rows: wp.array[wp.int32], out_faces: wp.array[wp.vec3i]
) -> None:
    # Bucket ``a``'s rows in ascending order, each at its rank among them; equal rows, which are
    # interchangeable, apart by slot.
    a = wp.int32(wp.tid())
    start, end = row_bucket(ends, a)
    for slot in range(start, end):
        b = rows[2 * slot]
        c = rows[2 * slot + 1]
        place = start + 0
        for other in range(start, end):
            other_b = rows[2 * other]
            if other_b != b:
                place += wp.where(other_b < b, 1, 0)
            else:
                other_c = rows[2 * other + 1]
                if other_c < c or (other_c == c and other < slot):
                    place += 1
        out_faces[place] = wp.vec3i(a, b, c)


@wp.kernel
def canonical_face_keys(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    whole_row: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
    out_invalid: wp.array[wp.int32],
) -> None:
    # The sort key of face ``f``'s canonical row, with the identity payload, into the leading halves
    # of the radix sort's double-width buffers. ``whole_row`` (warp-uniform) packs the three corners
    # into one key, which fits while ``n_vertices ** 3 <= 2 ** 64``; otherwise the key is the last
    # two corners only and ``leading_corner_keys`` orders the first in a second, stable pass.
    # ``out_invalid`` (``None`` when the caller trusts its faces) is raised by an out-of-range
    # corner: a plain store, since every writer stores the same value.
    f = wp.int32(wp.tid())
    a, b, c, bad = canonical_corner_triple(faces, vertex_map, f, n_vertices)
    if bad != 0 and out_invalid.shape[0] > 0:
        out_invalid[0] = wp.int32(1)
    base = wp.uint64(n_vertices)
    if whole_row != 0:
        out_keys[f] = pack_index_triple(c, b, a, base)
    else:
        out_keys[f] = pack_directed_key(c, b, wp.uint64(1) << wp.uint64(32))
    out_order[f] = f


@wp.kernel
def leading_corner_keys(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    order: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # The second pass of a two-pass lexicographic sort: the leading corner of the face at sorted
    # position ``i`` as the key, and that face as the payload, into the second sort's buffers.
    i = wp.int32(wp.tid())
    f = order[i]
    a, _b, _c, _bad = canonical_corner_triple(faces, vertex_map, f, n_vertices)
    out_keys[i] = a
    out_order[i] = f


@wp.kernel
def emit_canonical_faces(
    faces: wp.array[wp.int32],
    vertex_map: wp.array[wp.int32],
    n_vertices: wp.int32,
    order: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
) -> None:
    # Row ``i`` of the canonical buffer: the face at sorted position ``i``, rotated as it was keyed.
    i = wp.int32(wp.tid())
    a, b, c, _bad = canonical_corner_triple(faces, vertex_map, order[i], n_vertices)
    base = i * wp.int32(3)
    out_faces[base] = a
    out_faces[base + wp.int32(1)] = b
    out_faces[base + wp.int32(2)] = c


@wp.kernel
def flag_unequal_canonical_rows(
    faces_a: wp.array[wp.int32],
    vertex_map_a: wp.array[wp.int32],
    order_a: wp.array[wp.int32],
    faces_b: wp.array[wp.int32],
    vertex_map_b: wp.array[wp.int32],
    order_b: wp.array[wp.int32],
    n_vertices: wp.int32,
    out_unequal: wp.array[wp.int32],
) -> None:
    # ``emit_canonical_faces`` of both sides fused with their row comparison: raise
    # ``out_unequal[0]`` where canonical row ``i`` differs, no canonical buffer written. A plain
    # store: every writer stores the same value.
    i = wp.int32(wp.tid())
    a0, a1, a2, _bad_a = canonical_corner_triple(faces_a, vertex_map_a, order_a[i], n_vertices)
    b0, b1, b2, _bad_b = canonical_corner_triple(faces_b, vertex_map_b, order_b[i], n_vertices)
    if a0 != b0 or a1 != b1 or a2 != b2:
        out_unequal[0] = wp.int32(1)


@wp.func
def point_unmatched(point: wp.vec3, target: wp.vec3, rtol: wp.float32, atol: wp.float32) -> wp.bool:
    # The one tolerance test of the module: ``point`` lies farther than
    # ``atol + rtol * |target|`` from ``target``. Vertices and triangle corners take it alike.
    return wp.length(point - target) > atol + rtol * wp.length(target)


@wp.func
def checked_face_corners(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32
) -> tuple[wp.vec3, wp.vec3, wp.vec3, wp.int32]:
    # Face ``f``'s corner positions, with ``1`` in the last slot when a corner index is outside
    # ``[0, n_vertices)``. Such a face reads vertex 0 at every corner, so no load leaves the buffer;
    # its caller raises a flag, and the positions then decide nothing. ``n_vertices > 0``.
    n = vertices.shape[0]
    a, b, c = corner_triple(faces, f)
    if a < 0 or a >= n or b < 0 or b >= n or c < 0 or c >= n:
        origin = vertices[0]
        return origin, origin, origin, wp.int32(1)
    return vertices[a], vertices[b], vertices[c], wp.int32(0)


@wp.kernel
def checked_face_centroids(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    rtol: wp.float32,
    atol: wp.float32,
    out_centroids: wp.array[wp.vec3],
    out_radii: wp.array[wp.float32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # Every face's barycentre, the point ``triangles_allclose`` matches faces by; a face naming a
    # vertex outside the buffer raises ``out_unequal[0]`` (a plain store: every writer stores 1).
    # With ``out_radii``, also how far off a matching triangle's barycentre can lie.
    f = wp.int32(wp.tid())
    v0, v1, v2, bad = checked_face_corners(vertices, faces, f)
    if bad != 0:
        out_unequal[0] = wp.int32(1)
    # The barycentre summed in ``float64``, where three ``float32`` corners add exactly (short of an
    # exponent spread past 29 bits), so every rotation of a face rounds to one ``float32`` centroid
    # and a face and its rotated twin match each other. A ``float32`` sum moved the centroid by an
    # ulp under rotation on 30-50 % of the scan meshes' faces.
    total = to_vec3d(v0) + to_vec3d(v1) + to_vec3d(v2)
    out_centroids[f] = wp.vec3(total / wp.float64(3.0))
    if out_radii:
        # Corners ``a`` and ``b`` match within ``atol + rtol |b|``, and ``|b| <= (|a| + atol) /
        # (1 - rtol)`` then; the barycentres are no farther apart than the corners are at most. A
        # hundredth and 8 ulps of the coordinates cover the rounding.
        reach = wp.max(wp.max(wp.length(v0), wp.length(v1)), wp.length(v2))
        radius = wp.float32(wp.inf)
        if rtol < 0.5:
            radius = 1.01 * (atol + rtol * (reach + atol) / (1.0 - rtol)) + 1.0e-6 * reach
        out_radii[f] = radius


@wp.func
def rotation_unmatched(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    b0: wp.vec3,
    b1: wp.vec3,
    b2: wp.vec3,
    rtol: wp.float32,
    atol: wp.float32,
) -> wp.bool:
    # Some corner of ``(a0, a1, a2)`` is out of tolerance of the same corner of ``(b0, b1, b2)``.
    return (
        point_unmatched(a0, b0, rtol, atol)
        or point_unmatched(a1, b1, rtol, atol)
        or point_unmatched(a2, b2, rtol, atol)
    )


@wp.func
def triangle_unmatched(
    a0: wp.vec3,
    a1: wp.vec3,
    a2: wp.vec3,
    b0: wp.vec3,
    b1: wp.vec3,
    b2: wp.vec3,
    rtol: wp.float32,
    atol: wp.float32,
) -> wp.bool:
    # No rotation of ``(a0, a1, a2)``, the winding kept, puts every corner within tolerance of the
    # same corner of ``(b0, b1, b2)``. A reflection is not tried: a reversed face is another face.
    return (
        rotation_unmatched(a0, a1, a2, b0, b1, b2, rtol, atol)
        and rotation_unmatched(a1, a2, a0, b0, b1, b2, rtol, atol)
        and rotation_unmatched(a2, a0, a1, b0, b1, b2, rtol, atol)
    )


@wp.kernel
def flag_unmatched_triangles(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    match: wp.array[wp.int32],
    rtol: wp.float32,
    atol: wp.float32,
    hits: wp.array[wp.int32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # The fast path of ``triangles_allclose``: face ``f`` of ``a`` is matched when its triangle is
    # within tolerance of its nearest-centroid ``b`` face's and no other ``a`` face took that face
    # (the ticket on ``hits``, as in ``flag_unmatched_vertices``, which matches points where this
    # matches triangles). A miss raises ``out_unequal[1]``, not ``[0]``: a triangle listed twice,
    # or beside its reversed twin, sends two faces to one nearest centroid, and only
    # ``claim_matching_triangles`` over several candidates tells that from a real difference.
    f = wp.int32(wp.tid())
    m = match[f]
    if m < 0:
        out_unequal[1] = wp.int32(1)
        return
    a0, a1, a2, bad_a = checked_face_corners(vertices_a, faces_a, f)
    b0, b1, b2, bad_b = checked_face_corners(vertices_b, faces_b, m)
    if bad_a != 0 or bad_b != 0:
        out_unequal[0] = wp.int32(1)
        return
    if triangle_unmatched(a0, a1, a2, b0, b1, b2, rtol, atol):
        out_unequal[1] = wp.int32(1)
        return
    if wp.atomic_add(hits, m, wp.int32(1)) != wp.int32(0):
        out_unequal[1] = wp.int32(1)


@wp.kernel
def claim_matching_triangles(
    vertices_a: wp.array[wp.vec3],
    faces_a: wp.array[wp.int32],
    vertices_b: wp.array[wp.vec3],
    faces_b: wp.array[wp.int32],
    candidates: wp.array2d[wp.int32],
    rtol: wp.float32,
    atol: wp.float32,
    claimed: wp.array[wp.int32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # The tie path of ``triangles_allclose``: face ``f`` of ``a`` claims the first of its
    # nearest-centroid candidates (nearest first, ``-1`` past the cloud) that its triangle is
    # within tolerance of and no other face claimed; with none left it raises ``out_unequal[0]``.
    # Faces listing one triangle are interchangeable and a reversed twin matches only its own kind,
    # so the claims' arrival order cannot change the answer.
    f = wp.int32(wp.tid())
    a0, a1, a2, bad_a = checked_face_corners(vertices_a, faces_a, f)
    if bad_a == 0:
        for j in range(candidates.shape[1]):
            m = candidates[f, j]
            if m >= 0:
                b0, b1, b2, bad_b = checked_face_corners(vertices_b, faces_b, m)
                if bad_b == 0 and not triangle_unmatched(a0, a1, a2, b0, b1, b2, rtol, atol):
                    if wp.atomic_cas(claimed, m, wp.int32(0), wp.int32(1)) == wp.int32(0):
                        return
    out_unequal[0] = wp.int32(1)


@wp.kernel
def flag_unmatched_vertices(
    vertices_a: wp.array[wp.vec3],
    vertices_b: wp.array[wp.vec3],
    match: wp.array[wp.int32],
    rtol: wp.float32,
    atol: wp.float32,
    hits: wp.array[wp.int32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # Vertex ``v`` of ``a`` is matched when its nearest ``b`` vertex lies within
    # ``atol + rtol * |b|`` and no other ``a`` vertex took it: the integer ticket on ``hits`` makes
    # the match a bijection, whatever order the threads arrive in.
    v = wp.int32(wp.tid())
    m = match[v]
    if m < 0:
        out_unequal[0] = wp.int32(1)
        return
    if point_unmatched(vertices_a[v], vertices_b[m], rtol, atol):
        out_unequal[0] = wp.int32(1)
        return
    if wp.atomic_add(hits, m, wp.int32(1)) != wp.int32(0):
        out_unequal[0] = wp.int32(1)


@wp.func
def coincidence_class(
    inverse: wp.array[wp.int32], match: wp.array[wp.int32], v: wp.int32
) -> wp.int32:
    # Vertex ``v``'s class of coincident ``b`` vertices: ``inverse`` of its ``b`` match, ``v``
    # itself on the ``b`` side (``match`` is ``None``).
    if match.shape[0] == 0:
        return inverse[v]
    return inverse[match[v]]


@wp.func
def class_corner_word(c0: wp.int32, c1: wp.int32, c2: wp.int32) -> wp.uint64:
    # A face as one corner reads it, in coincidence classes: the three classes from that corner on,
    # mixed into one word. A rotation of the face is another corner's word.
    h = splitmix64_finalize(wp.uint64(c0) + wp.uint64(1))
    h = splitmix64_finalize(h ^ wp.uint64(c1))
    return splitmix64_finalize(h ^ wp.uint64(c2))


@wp.kernel
def coincidence_signatures(
    faces: wp.array[wp.int32],
    inverse: wp.array[wp.int32],
    match: wp.array[wp.int32],
    out_signatures: wp.array[wp.uint64],
) -> None:
    # Each corner adds its face's word to its vertex's signature, which tells apart the coincident
    # copies of a seam or a pinch by the faces they carry. An integer sum, so the arrival order
    # cannot change it. A face with a corner outside the buffer adds nothing: the face comparison
    # rejects it.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    n = out_signatures.shape[0]
    if i0 < 0 or i0 >= n or i1 < 0 or i1 >= n or i2 < 0 or i2 >= n:
        return
    c0 = coincidence_class(inverse, match, i0)
    c1 = coincidence_class(inverse, match, i1)
    c2 = coincidence_class(inverse, match, i2)
    wp.atomic_add(out_signatures, i0, class_corner_word(c0, c1, c2))
    wp.atomic_add(out_signatures, i1, class_corner_word(c1, c2, c0))
    wp.atomic_add(out_signatures, i2, class_corner_word(c2, c0, c1))


@wp.kernel
def coincidence_keys(
    inverse: wp.array[wp.int32],
    match: wp.array[wp.int32],
    signatures: wp.array[wp.uint64],
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # Vertex ``v``'s sort key, its class in the high word and its signature's high half below, with
    # the identity payload, into the leading halves of the radix sort's double-width buffers.
    # ``signatures`` is ``None`` for a point set.
    v = wp.int32(wp.tid())
    key = wp.uint64(coincidence_class(inverse, match, v)) << wp.uint64(32)
    if signatures.shape[0] > 0:
        key = key | (signatures[v] >> wp.uint64(32))
    out_keys[v] = key
    out_order[v] = v


@wp.kernel
def pair_coincident_vertices(
    keys_a: wp.array[wp.uint64],
    order_a: wp.array[wp.int32],
    keys_b: wp.array[wp.uint64],
    order_b: wp.array[wp.int32],
    out_match: wp.array[wp.int32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # Sorted position ``i`` pairs the two sides' vertices there. Equal class sequences make each
    # class's members pair among themselves; any difference raises ``out_unequal[0]`` (a plain
    # store: every writer stores 1).
    i = wp.int32(wp.tid())
    if (keys_a[i] >> wp.uint64(32)) != (keys_b[i] >> wp.uint64(32)):
        out_unequal[0] = wp.int32(1)
    out_match[order_a[i]] = order_b[i]


@wp.kernel
def count_rows(
    rows: wp.array2d[wp.int32],
    mask: wp.int32,
    out_counts: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # ``count_canonical_rows`` of a table's rows, whose buckets are their first entries' low bits:
    # an index names its own, and any other integer shares one.
    if wp.atomic_add(out_counts, (rows[wp.int32(wp.tid()), 0] & mask) + 1, 1) >= ROW_BUCKET_LIMIT:
        out_findings[1] = 1


@wp.kernel
def scatter_rows(
    rows: wp.array2d[wp.int32],
    mask: wp.int32,
    cursors: wp.array[wp.int32],
    out_rows: wp.array2d[wp.int32],
) -> None:
    # The rows gathered by bucket, in any order within one. ``cursors`` as in
    # ``scatter_canonical_rows``.
    i = wp.int32(wp.tid())
    slot = wp.atomic_add(cursors, rows[i, 0] & mask, 1)
    for column in range(rows.shape[1]):
        out_rows[slot, column] = rows[i, column]


@wp.kernel
def claim_rows(
    rows: wp.array2d[wp.int32],
    mask: wp.int32,
    ends: wp.array[wp.int32],
    bucketed: wp.array2d[wp.int32],
    claimed: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # ``claim_canonical_rows`` of a table's rows; their entries may be any integer, so the claims
    # are flags of their own.
    i = wp.int32(wp.tid())
    start, end = row_bucket(ends, rows[i, 0] & mask)
    if end < 0:
        return
    for slot in range(start, end):
        equal = wp.int32(1)
        for column in range(rows.shape[1]):
            if bucketed[slot, column] != rows[i, column]:
                equal = 0
                break
        if equal != 0 and wp.atomic_cas(claimed, slot, 0, 1) == 0:
            return
    out_findings[0] = 1


@wp.kernel
def column_keys(
    rows: wp.array2d[wp.int32],
    column: wp.int32,
    order: wp.array[wp.int32],
    out_keys: wp.array[wp.int32],
    out_order: wp.array[wp.int32],
) -> None:
    # One least-significant-digit pass of a lexicographic row sort: the ``column`` entry of the row
    # at position ``i`` of the order so far (the identity when ``order`` is ``None``), with that row
    # as the payload, into the leading halves of the radix sort's double-width buffers.
    i = wp.int32(wp.tid())
    row = i
    if order.shape[0] > 0:
        row = order[i]
    out_keys[i] = rows[row, column]
    out_order[i] = row


@wp.kernel
def flag_unequal_ordered_rows(
    rows_a: wp.array2d[wp.int32],
    order_a: wp.array[wp.int32],
    rows_b: wp.array2d[wp.int32],
    order_b: wp.array[wp.int32],
    out_unequal: wp.array[wp.int32],
) -> None:
    # Raise ``out_unequal[0]`` where the two tables, each read in its own sorted order, differ.
    i, j = wp.tid()
    if rows_a[order_a[i], j] != rows_b[order_b[i], j]:
        out_unequal[0] = wp.int32(1)


@wp.func
def label_in_table(label: wp.int32, table: wp.array2d[wp.int32]) -> wp.bool:
    return label >= 0 and label < table.shape[1]


@wp.kernel
def label_representatives(
    labels_a: wp.array[wp.int32],
    labels_b: wp.array[wp.int32],
    out_items: wp.array2d[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # An item of every label of each labelling, whichever stored last: any will do.
    # ``out_findings[1]`` is raised by a label with no slot.
    i = wp.int32(wp.tid())
    a = labels_a[i]
    b = labels_b[i]
    if label_in_table(a, out_items) and label_in_table(b, out_items):
        out_items[0, a] = i
        out_items[1, b] = i
    else:
        out_findings[1] = 1


@wp.kernel
def check_representatives(
    labels_a: wp.array[wp.int32],
    labels_b: wp.array[wp.int32],
    items: wp.array2d[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # Raise ``out_findings[0]`` where an item shares a label with its representative in one
    # labelling and not in the other. Items with no slot decide nothing: the caller then sorts.
    i = wp.int32(wp.tid())
    a = labels_a[i]
    b = labels_b[i]
    if label_in_table(a, items) and label_in_table(b, items):
        if labels_b[items[0, a]] != b or labels_a[items[1, b]] != a:
            out_findings[0] = 1


@wp.func
def label_pair_key(major: wp.int32, minor: wp.int32) -> wp.uint64:
    # Two labels packed into one key, injective over all ``int32`` pairs, ``major`` in the high
    # word: sorted, the keys of one ``major`` label form one run.
    return pack_directed_key(minor, major, wp.uint64(1) << wp.uint64(32))


@wp.func
def splits_major_run(keys: wp.array[wp.uint64], i: wp.int32) -> wp.bool:
    # Whether sorted position ``i`` starts a new pair inside a run of one ``major`` label: that
    # label then meets two ``minor`` labels.
    if i == 0:
        return False
    previous = keys[i - 1]
    key = keys[i]
    return key != previous and (key >> wp.uint64(32)) == (previous >> wp.uint64(32))


@wp.kernel
def label_pair_keys(
    labels_a: wp.array[wp.int32],
    labels_b: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_unequal: wp.array[wp.int32],
) -> None:
    # Item ``i``'s pair keyed ``a`` major, for the first of ``partitions_equal``'s two sorts; the
    # first thread clears the flag the checks raise, so it needs no zeroed allocation of its own.
    i = wp.int32(wp.tid())
    out_keys[i] = label_pair_key(labels_a[i], labels_b[i])
    if i == 0:
        out_unequal[0] = wp.int32(0)


@wp.kernel
def check_pairs_and_swap_keys(
    sorted_keys: wp.array[wp.uint64],
    labels_a: wp.array[wp.int32],
    labels_b: wp.array[wp.int32],
    out_keys: wp.array[wp.uint64],
    out_unequal: wp.array[wp.int32],
) -> None:
    # The ``a``-major keys' check fused with writing the ``b``-major keys for the second sort, into
    # another buffer. A plain store of the flag: every writer stores the same value.
    i = wp.int32(wp.tid())
    if splits_major_run(sorted_keys, i):
        out_unequal[0] = wp.int32(1)
    out_keys[i] = label_pair_key(labels_b[i], labels_a[i])


@wp.kernel
def check_pairs(sorted_keys: wp.array[wp.uint64], out_unequal: wp.array[wp.int32]) -> None:
    # The ``b``-major keys' check.
    i = wp.int32(wp.tid())
    if splits_major_run(sorted_keys, i):
        out_unequal[0] = wp.int32(1)
