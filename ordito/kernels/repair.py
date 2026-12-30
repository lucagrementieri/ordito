import warp as wp

from ordito.constants import INDEX_RADIX_PAIR
from ordito.kernels.algorithms.connected_components import (
    ecl_hook_pair,
    ecl_prehook_pair,
    write_corner_component_rank,
)
from ordito.kernels.array import (
    append_slot,
    binary_search_sorted_contains,
    declare_map_signatures,
    indexed_heap_before,
    indexed_heap_pop,
    indexed_heap_sift_up,
    map_probe,
    map_probe_single,
    offset_owner,
    pack_edge_key,
    pack_index_triple,
    pack_ranked_key,
    rotate_min_first,
    scanned_count,
    sort3,
    sorted_run_end,
    sorted_run_start,
    splitmix64_finalize,
    update_argmin_pair,
    walk_item,
)
from ordito.kernels.bounds import packed_box_diagonal
from ordito.kernels.grouping import hash_slot, next_slot, pack_vec3
from ordito.kernels.halfedge import (
    HALFEDGE_DEFECT_NONE,
    halfedge_destination,
    halfedge_next,
    mate_halfedge,
    mate_twin_defect,
    next_boundary_halfedge,
)
from ordito.kernels.predicates import triangle_aspect_ratio, triangle_double_area, triangle_normal
from ordito.kernels.reduce import GroupSumPass, read_group_sum
from ordito.kernels.scatter import ARRIVAL_POOL_PEERS, scatter_add
from ordito.kernels.selection import face_touches_front, mark_submesh_face
from ordito.kernels.triangles import (
    QUALITY_AREA,
    corner_triple,
    face_normals_and_area,
    face_signed_volume,
    face_vertices,
    triangle_nondegenerate,
    triangle_quality,
    write_corner_triple,
    write_corner_triple_reversible,
)
from ordito.kernels.validation import (
    FOLD_ANGLE_OFF,
    face_defective,
    face_mates_edge_manifold,
    face_parity_flip,
)

wp.set_module_options({"enable_backward": False})


@wp.kernel
def mark_referenced(faces: wp.array[wp.int32], out_flags: wp.array[wp.int32]) -> None:
    # A ``1`` flag at every vertex a face names, in the ``int32`` the scan below reads, so no mask
    # has to be converted first. Out-of-range entries -- the ``-1`` sentinels ``repair`` preserves
    # through a remap -- are dropped rather than written off the end.
    # Every writer stores ``1``, so racing threads agree.
    index = faces[wp.int32(wp.tid())]
    if index >= 0 and index < out_flags.shape[0]:
        out_flags[index] = 1


@wp.kernel
def compact_referenced(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    inclusive: wp.array[wp.int32],
    out_remap: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_inverse: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_face_index: wp.array[wp.int32],
) -> None:
    # The old-to-new map, the compacted positions, the new-to-old map and the remapped faces from
    # the in-place scan of the referenced flags, in one pass: ``flatnonzero``, the ``-1`` fill, the
    # index scatter, the position gather and ``array.remap_indices`` would be one launch each.
    # ``out_face_index`` is optional (``None``): the provenance's identity face map, written here
    # rather than by an ``arange`` launch of its own.
    # Launched over ``max(n_vertices, len(faces))``. A face entry reads the scan rather than
    # ``out_remap``, which another thread of this launch writes: every vertex a face names was
    # marked, so its new index is its exclusive scan value, which is what ``out_remap`` holds. A
    # negative sentinel passes through unchanged (``array.gather_1d_skip_negative``).
    t = wp.int32(wp.tid())
    if t < faces.shape[0]:
        index = faces[t]
        if index >= 0:
            index = inclusive[index] - 1
        out_faces[t] = index
    if t < out_face_index.shape[0]:
        out_face_index[t] = t
    if t >= vertices.shape[0]:
        return
    slot, referenced = scanned_count(inclusive, t)
    if referenced == 0:
        out_remap[t] = -1
        return
    out_remap[t] = slot
    out_vertices[slot] = vertices[t]
    out_inverse[slot] = t


@wp.kernel
def bucket_vertex_keys_and_identity(
    vertices: wp.array[wp.vec3], out_keys: wp.array[wp.uint64], out_order: wp.array[wp.int32]
) -> None:
    # ``grouping.hash_vector_rows`` at ``epsilon == 0`` (``grouping.pack_vec3``'s relative buckets)
    # written straight into the leading halves of the radix sort's double-width key and payload
    # buffers with the identity permutation, so no key buffer is filled to be copied into them by
    # ``array.keys_and_identity``.
    i = wp.int32(wp.tid())
    out_keys[i] = pack_vec3(vertices[i])
    out_order[i] = i


@wp.func
def value_word(
    words: wp.array[wp.int32], i: wp.int32, n_words: wp.int32, c: wp.int32, is_float: wp.bool
) -> wp.int32:
    # Word ``c`` of value ``i`` as an exact grouping compares it: a float's ``-0.0`` is read as
    # ``+0.0``, the one pair of distinct bit patterns IEEE-754 calls equal. Shared by the sorted
    # rows (``value_word_rows``) and the ring comparison (``compare_value_words``).
    word = words[i * n_words + c]
    if is_float and word == wp.int32(-2147483648):
        word = wp.int32(0)
    return word


@wp.kernel
def value_word_rows(
    primary: wp.array[wp.int32],
    words: wp.array[wp.int32],
    n_words: wp.int32,
    is_float: wp.bool,
    out_rows: wp.array2d[wp.int32],
) -> None:
    # Row ``i`` of an exact grouping key: the primary key, then the ``n_words`` 32-bit words of
    # value ``i`` (``value_word``).
    i = wp.int32(wp.tid())
    out_rows[i, 0] = primary[i]
    for c in range(n_words):
        out_rows[i, c + 1] = value_word(words, i, n_words, c, is_float)


@wp.kernel
def word_pair_keys(
    rows: wp.array2d[wp.int32],
    order: wp.array[wp.int32],
    high: wp.int32,
    low: wp.int32,
    out_keys: wp.array[wp.uint64],
) -> None:
    # One least-significant-digit pass's key: columns ``high`` and ``low`` of the row now at sorted
    # position ``i``, as one 64-bit key; ``low < 0`` sorts by ``high`` alone.
    i = wp.int32(wp.tid())
    row = order[i]
    key = wp.uint64(wp.uint32(rows[row, high]))
    if low >= 0:
        key = (key << wp.uint64(32)) | wp.uint64(wp.uint32(rows[row, low]))
    out_keys[i] = key


@wp.kernel
def row_run_starts(
    rows: wp.array2d[wp.int32], order: wp.array[wp.int32], out_flags: wp.array[wp.int32]
) -> None:
    # 1 where the row at sorted position ``i`` differs from the one before it in any column: the
    # first of each run of equal rows, which the inclusive scan numbers.
    i = wp.int32(wp.tid())
    start = i == 0
    if not start:
        for c in range(rows.shape[1]):
            if rows[order[i], c] != rows[order[i - 1], c]:
                start = True
    out_flags[i] = wp.where(start, 1, 0)


@wp.kernel
def write_row_classes(
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
) -> None:
    # Each row's class, its run's number, and each class's first row: the stable sorts keep equal
    # rows in index order, so a run's first entry is its lowest-numbered row.
    i = wp.int32(wp.tid())
    label = ranks[i] - 1
    out_inverse[order[i]] = label
    if i == 0 or ranks[i - 1] != ranks[i]:
        out_first[label] = order[i]


# A ring longer than this is left to the sorted grouping: the ring kernels compare every pair of
# its rows, which a hub's ring of thousands would make quadratic in one thread a row.
VALUE_RING_LONG = 64


@wp.func
def compare_value_words(
    words: wp.array[wp.int32], a: wp.int32, b: wp.int32, n_words: wp.int32, is_float: wp.bool
) -> wp.int32:
    # -1, 0 or 1 as value ``a`` sorts before, with or after value ``b`` in the sorted grouping's
    # order: its words as unsigned integers, the first word most significant.
    order = wp.int32(0)
    for c in range(n_words):
        if order == 0:
            wa = wp.uint32(value_word(words, a, n_words, c, is_float))
            wb = wp.uint32(value_word(words, b, n_words, c, is_float))
            if wa < wb:
                order = -1
            elif wa > wb:
                order = 1
    return order


@wp.func
def claim_ring_slot(
    ring_offsets: wp.array[wp.int32],
    p: wp.int32,
    long_counts: wp.array[wp.int32],
    long_index: wp.int32,
) -> wp.int32:
    # A row's slot in the ring of primary key ``p``, counted into the zeroed ring offsets at
    # ``p + 1`` for the in-place scan; the slots' arrival order decides nothing a ring kernel
    # computes. A ring reaching ``VALUE_RING_LONG`` rows counts once into
    # ``long_counts[long_index]``, which the host reads with its total. Shared by the value rings
    # (``count_primary_slots``) and the face rings (``count_face_ring_slots``), which differ by how
    # a row names its key.
    slot = wp.atomic_add(ring_offsets, p + 1, 1)
    if slot == VALUE_RING_LONG:
        wp.atomic_add(long_counts, long_index, 1)
    return slot


@wp.func
def ring_span(ring_offsets: wp.array[wp.int32], p: wp.int32) -> wp.vec2i:
    # The ring of primary key ``p`` in ``ring``, or an empty span when it is long
    # (``VALUE_RING_LONG``): those rows go to the sort instead and nothing is read for them.
    start = ring_offsets[p]
    stop = ring_offsets[p + 1]
    return wp.where(stop - start > VALUE_RING_LONG, wp.vec2i(0, 0), wp.vec2i(start, stop))


@wp.kernel
def count_primary_slots(
    primary: wp.array[wp.int32],
    out_ring_offsets: wp.array[wp.int32],
    out_slots: wp.array[wp.int32],
    out_class_offsets: wp.array[wp.int32],
) -> None:
    # Row ``i``'s slot in its primary key's ring (``claim_ring_slot``); a long ring counts into the
    # trailing slot of the ``(n_primary + 2,)`` class offsets, read with the class total.
    i = wp.int32(wp.tid())
    out_slots[i] = claim_ring_slot(
        out_ring_offsets, primary[i], out_class_offsets, out_class_offsets.shape[0] - 1
    )


@wp.kernel
def place_ring_rows(
    primary: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    out_ring: wp.array[wp.int32],
) -> None:
    # Row ``i`` placed in its primary key's ring at the slot ``count_primary_slots`` gave it.
    i = wp.int32(wp.tid())
    out_ring[ring_offsets[primary[i]] + slots[i]] = i


@wp.func
def value_ring_span(
    primary: wp.array[wp.int32], ring_offsets: wp.array[wp.int32], i: wp.int32
) -> wp.vec2i:
    # Row ``i``'s ring in ``ring`` (``ring_span``).
    return ring_span(ring_offsets, primary[i])


@wp.kernel
def value_ring_representatives(
    primary: wp.array[wp.int32],
    words: wp.array[wp.int32],
    n_words: wp.int32,
    is_float: wp.bool,
    ring_offsets: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    out_representatives: wp.array[wp.int32],
) -> None:
    # Row ``i``'s class representative: the lowest-numbered row of its ring with an equal value,
    # the row the stable sort would put first in its run.
    i = wp.int32(wp.tid())
    span = value_ring_span(primary, ring_offsets, i)
    if span[0] == span[1]:
        return
    representative = i
    for j in range(span[0], span[1]):
        r = ring[j]
        if r < representative:
            if compare_value_words(words, r, i, n_words, is_float) == 0:
                representative = r
    out_representatives[i] = representative


@wp.kernel
def value_ring_ranks(
    primary: wp.array[wp.int32],
    words: wp.array[wp.int32],
    n_words: wp.int32,
    is_float: wp.bool,
    ring_offsets: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    representatives: wp.array[wp.int32],
    out_ranks: wp.array[wp.int32],
    out_class_offsets: wp.array[wp.int32],
) -> None:
    # A representative's class rank within its ring, the number of its ring's distinct values that
    # sort before its own, and at the ring's smallest value its distinct-value count, written at
    # ``primary + 1`` of the zeroed class offsets for the in-place scan: classes numbered primary
    # first and by value within it, as the sorted runs number them.
    i = wp.int32(wp.tid())
    span = value_ring_span(primary, ring_offsets, i)
    if span[0] == span[1] or representatives[i] != i:
        return
    before = wp.int32(0)
    distinct = wp.int32(0)
    for j in range(span[0], span[1]):
        r = ring[j]
        if representatives[r] == r:
            distinct += 1
            if compare_value_words(words, r, i, n_words, is_float) < 0:
                before += 1
    out_ranks[i] = before
    if before == 0:
        out_class_offsets[primary[i] + 1] = distinct


@wp.kernel
def write_value_ring_classes(
    primary: wp.array[wp.int32],
    representatives: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    class_offsets: wp.array[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
) -> None:
    # Each row's class, its primary key's first class plus its representative's rank, and each
    # class's first row, the representative itself: ``write_row_classes``' outputs, bit for bit.
    i = wp.int32(wp.tid())
    representative = representatives[i]
    label = class_offsets[primary[i]] + ranks[representative]
    out_inverse[i] = label
    if representative == i:
        out_first[label] = i


@wp.kernel
def split_corner_outputs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    first: wp.array[wp.int32],
    out_vertices: wp.array[wp.vec3],
    out_source: wp.array[wp.int32],
) -> None:
    # Output vertex ``k`` of an unweld: the position, and the index, of the input vertex its class's
    # first corner names.
    k = wp.int32(wp.tid())
    v = faces[first[k]]
    out_vertices[k] = vertices[v]
    out_source[k] = v


@wp.kernel
def renumber_classes_by_first_occurrence(
    inverse: wp.array[wp.int32],
    first: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_inverse: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
) -> None:
    # Classes numbered by key order renumbered by their first occurrence, the order Open3D's, VTK's
    # and MeshLab's welders emit, and the one that leaves an already-welded mesh unchanged.
    # ``ranks`` is ``array.round_trip_flags`` scanned inclusively, so a class whose first
    # vertex is ``v`` becomes ``ranks[v] - 1``. The pair and its scan cost a flat host overhead:
    # measured 1.12-1.20x the key-order weld on CUDA at 61 k and 983 k soup vertices, both
    # tolerance modes. ``out_inverse`` may be ``inverse`` itself: thread ``i`` reads and writes
    # only entry ``i`` of it.
    i = wp.int32(wp.tid())
    representative = first[inverse[i]]
    label = ranks[representative] - 1
    out_inverse[i] = label
    if representative == i:
        out_first[label] = i


@wp.kernel
def pack_lexicographic_face_keys_and_order(
    faces: wp.array[wp.int32],
    max_index: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``grouping.pack_sorted_face_keys_and_order`` with the digits reversed: the *smallest* sorted
    # corner is the most significant, so ascending keys are the lexicographic order of the sorted
    # rows -- ``np.unique``'s and ``igl::resolve_duplicated_faces``' emission order -- where the
    # grouping key ascends colexicographically. The two kernels differ by that digit order only.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    s0, s1, s2 = sort3(a, b, c)
    out_keys[f] = pack_index_triple(s2, s1, s0, max_index)
    out_order[f] = f


@wp.func
def cyclic_match(
    a0: wp.int32, a1: wp.int32, a2: wp.int32, b0: wp.int32, b1: wp.int32, b2: wp.int32
) -> wp.bool:
    """Whether ``(a0, a1, a2)`` is a cyclic rotation of ``(b0, b1, b2)`` (same orientation)."""
    return (
        (a0 == b0 and a1 == b1 and a2 == b2)
        or (a0 == b1 and a1 == b2 and a2 == b0)
        or (a0 == b2 and a1 == b0 and a2 == b1)
    )


@wp.func
def duplicate_group_keep(
    member_count: wp.int32,
    signed_count: wp.int32,
    first_member: wp.int32,
    first_positive: wp.int32,
    first_negative: wp.int32,
) -> wp.int32:
    # The keep decision of one duplicate group (igl::resolve_duplicated_faces): a singleton stays; a
    # net +1/-1 orientation keeps the first member of the majority sign; a cancelling group drops
    # (``-1``); anything else is non-orientable (``-2``).
    if member_count == 1:
        return first_member
    if signed_count == 1:
        return first_positive
    if signed_count == -1:
        return first_negative
    if signed_count != 0:
        return wp.int32(-2)
    return wp.int32(-1)


@wp.kernel
def resolve_duplicate_runs(
    faces: wp.array[wp.int32],
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    n_faces: wp.int32,
    drop_unorientable: wp.int32,
    input_order: wp.int32,
    out_keep: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # One duplicate group per run of equal orientation-free keys, decided by the thread at the run's
    # first sorted position, which walks the run: ``order`` is the stable sort of the identity, so
    # the run lists the group's faces in ascending index and its first is the group's
    # representative, the first occurrence ``grouping.unique_faces`` keeps. A member's sign is
    # whether it is a cyclic rotation of the representative, and the first member of each sign is
    # the first one the walk meets, so no per-group table is scattered by atomics and read back by
    # a second pass. ``out_flags`` holds the first ``n_faces`` entries of a zeroed buffer whose next
    # entry is the error word. The two orders differ by where the flag lands (a warp-uniform
    # selector): with ``input_order`` it is ``1`` at the kept face's own index, the run start's one
    # store into the zeroed flags, so its scan numbers kept faces in input order and ``out_keep``
    # is not written; without, it is ``1`` at a kept group's run start, ``0`` at every other sorted
    # position, and ``out_keep`` holds the kept face at the run start, so kept groups number in
    # ascending key order (libigl's). A non-orientable group reports its run start reflected,
    # ``n_faces - i``, by ``atomic_max`` into the error word, so the smallest such group wins and
    # zero means none; with ``drop_unorientable`` set it is dropped instead, as libigl's release
    # build does. Launched over the sorted positions.
    i = wp.int32(wp.tid())
    if not sorted_run_start(sorted_keys, i):
        if input_order == 0:
            out_flags[i] = 0
        return
    representative = order[i]
    r0, r1, r2 = corner_triple(faces, representative)
    member_count = wp.int32(0)
    signed_count = wp.int32(0)
    first_positive = wp.int32(-1)
    first_negative = wp.int32(-1)
    for j in range(i, sorted_run_end(sorted_keys, i, n_faces)):
        f = order[j]
        a, b, c = corner_triple(faces, f)
        member_count += 1
        if cyclic_match(a, b, c, r0, r1, r2):
            signed_count += 1
            if first_positive < 0:
                first_positive = f
        else:
            signed_count -= 1
            if first_negative < 0:
                first_negative = f
    keep = duplicate_group_keep(
        member_count, signed_count, representative, first_positive, first_negative
    )
    if keep == -2:
        if drop_unorientable != 0:
            keep = wp.int32(-1)
        else:
            wp.atomic_max(out_flags, n_faces, n_faces - i)
    if input_order != 0:
        if keep >= 0:
            out_flags[keep] = 1
        return
    out_keep[i] = keep
    out_flags[i] = wp.where(keep >= 0, wp.int32(1), wp.int32(0))


@wp.kernel
def compact_kept_duplicate_runs(
    faces: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
) -> None:
    # Each kept group's face, at its row in ascending key order: ``ranks`` is
    # ``resolve_duplicate_runs``' flags scanned in place (inclusive), so a run start whose flag was
    # set is the one whose scan rose, and its exclusive scan is its output row.
    i = wp.int32(wp.tid())
    row, kept = scanned_count(ranks, i)
    if kept == 0:
        return
    f = keep[i]
    out_kept[row] = f
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, row, a, b, c)


@wp.kernel
def pack_face_keys_and_order(
    faces: wp.array[wp.int32],
    max_index: wp.uint64,
    oriented: wp.int32,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # The first-occurrence duplicate rules' face key, with the identity payload in the leading
    # halves of the radix sort's buffers: the corners rotated to start at the smallest
    # (``oriented``, so a face and its reversed twin differ: Open3D's key) or sorted (MeshLab's).
    # ``pack_lexicographic_face_keys_and_order`` is the cancelling rule's key, whose digit order
    # also fixes the output order; here the order is the input's, so any injective packing serves.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    k0, k1, k2 = sort3(a, b, c)
    if oriented != 0:
        k0, k1, k2 = rotate_min_first(a, b, c)
    out_keys[f] = pack_index_triple(k0, k1, k2, max_index)
    out_order[f] = f


@wp.kernel
def flag_first_sorted_members(
    sorted_keys: wp.array[wp.uint64], order: wp.array[wp.int32], out_flags: wp.array[wp.int32]
) -> None:
    # 1 at the input index of each run's first member, 0 at every other: ``order`` is the stable
    # sort of the identity, so that is the class's first occurrence, and as a permutation it
    # writes every entry once, so ``out_flags`` needs no zeroing. Indexed by input face, so its
    # inclusive scan numbers the kept faces in input order.
    i = wp.int32(wp.tid())
    out_flags[order[i]] = wp.where(sorted_run_start(sorted_keys, i), wp.int32(1), wp.int32(0))


@wp.func
def compact_scanned_face(
    inclusive: wp.array[wp.int32],
    f: wp.int32,
    faces: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
) -> wp.int32:
    # Face ``f`` moved to its compact row when its ``0`` / ``1`` flag, scanned in place into
    # ``inclusive``, is set; returns that row, or ``-1`` for a dropped face. The body
    # ``compact_scanned_faces`` and ``compact_scanned_faces_and_indices`` share.
    row, count = scanned_count(inclusive, f)
    if count == 0:
        return wp.int32(-1)
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, row, a, b, c)
    return row


@wp.kernel
def compact_scanned_faces_and_indices(
    inclusive: wp.array[wp.int32],
    faces: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
) -> None:
    # ``compact_scanned_faces`` that also writes each kept face's input index, the second output of
    # ``resolve_duplicated_faces``; the two differ by that one store.
    f = wp.int32(wp.tid())
    row = compact_scanned_face(inclusive, f, faces, out_faces)
    if row >= 0:
        out_kept[row] = f


# Duplicate faces grouped in rings, no sort: a face's ring is its smallest corner's, and two faces
# of one ring are one group when their other two corners agree in the key the rule groups by.
# ``resolve_duplicated_faces`` takes these unless a ring is long, then the sorted forms above.


@wp.func
def face_ring_key(faces: wp.array[wp.int32], f: wp.int32, oriented: wp.int32) -> wp.vec2i:
    # Face ``f``'s key within its ring, the corners after its smallest: in winding order
    # (``rotate_min_first``, Open3D's key) or sorted (every other rule's); with the ring, the same
    # triple ``pack_face_keys_and_order`` and ``pack_lexicographic_face_keys_and_order`` pack.
    a, b, c = corner_triple(faces, f)
    _k0, k1, k2 = sort3(a, b, c)
    if oriented != 0:
        _k0, k1, k2 = rotate_min_first(a, b, c)
    return wp.vec2i(k1, k2)


@wp.func
def face_ring(faces: wp.array[wp.int32], f: wp.int32) -> wp.int32:
    # Face ``f``'s ring: its smallest corner.
    a, b, c = corner_triple(faces, f)
    return wp.min(a, wp.min(b, c))


@wp.kernel
def count_face_ring_slots(
    faces: wp.array[wp.int32],
    long_index: wp.int32,
    out_ring_offsets: wp.array[wp.int32],
    out_slots: wp.array[wp.int32],
    out_long: wp.array[wp.int32],
) -> None:
    # Face ``f``'s slot in its ring (``claim_ring_slot``), a long ring counted at ``long_index``.
    f = wp.int32(wp.tid())
    out_slots[f] = claim_ring_slot(out_ring_offsets, face_ring(faces, f), out_long, long_index)


@wp.kernel
def place_face_ring_rows(
    faces: wp.array[wp.int32],
    slots: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    out_ring: wp.array[wp.int32],
) -> None:
    # Face ``f`` placed in its ring at the slot ``count_face_ring_slots`` gave it.
    f = wp.int32(wp.tid())
    out_ring[ring_offsets[face_ring(faces, f)] + slots[f]] = f


@wp.kernel
def flag_first_face_occurrences(
    faces: wp.array[wp.int32],
    oriented: wp.int32,
    ring_offsets: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # 1 at each group's first face, the lowest-numbered of its ring with an equal key, 0 at every
    # other: ``flag_first_sorted_members``' flags, indexed by input face, with no sort.
    f = wp.int32(wp.tid())
    span = ring_span(ring_offsets, face_ring(faces, f))
    key = face_ring_key(faces, f, oriented)
    first = wp.int32(1)
    for j in range(span[0], span[1]):
        g = ring[j]
        if g < f:
            if face_ring_key(faces, g, oriented) == key:
                first = 0
    out_flags[f] = first


@wp.kernel
def decide_face_ring_groups(
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    drop_unorientable: wp.int32,
    input_order: wp.int32,
    error_index: wp.int32,
    out_keep: wp.array[wp.int32],
    out_error: wp.array[wp.int32],
) -> None:
    # ``resolve_duplicate_runs``' decision over each face's ring. The group's
    # representative is its lowest member; the counts are taken against ``f``'s winding, so they
    # flip sign when the representative is wound the other way. The two orders differ by what
    # ``out_keep`` holds (a warp-uniform selector): with ``input_order`` every face writes ``1``
    # when it is itself its group's kept face and ``0`` otherwise, the flags whose scan numbers
    # kept faces in input order; without, the kept face at a kept group's representative and -1 at
    # every other face, for ``rank_kept_face_groups``' sorted-corner order. A non-orientable group,
    # unless dropped, counts once (at its representative) into ``out_error[error_index]``, and the
    # host then re-runs the sorted form, which names the group. A face of a long ring writes
    # nothing: the host takes the sorted form.
    f = wp.int32(wp.tid())
    # Face ``f``'s duplicate group walked over its ring: the member count, the signed count against
    # ``f``'s own winding, and each ``first`` the lowest member wound as ``f`` (``f`` included) or
    # reversed (``-1`` for none). None of it depends on the walk's order. A long ring's empty span
    # gives no members.
    span = ring_span(ring_offsets, face_ring(faces, f))
    key = face_ring_key(faces, f, 0)
    r0, r1, r2 = corner_triple(faces, f)
    member_count = wp.int32(0)
    signed_count = wp.int32(0)
    first_same = f
    first_opposite = wp.int32(-1)
    for j in range(span[0], span[1]):
        g = ring[j]
        if face_ring_key(faces, g, 0) == key:
            a, b, c = corner_triple(faces, g)
            member_count += 1
            if cyclic_match(a, b, c, r0, r1, r2):
                signed_count += 1
                first_same = wp.min(first_same, g)
            else:
                signed_count -= 1
                if first_opposite < 0 or g < first_opposite:
                    first_opposite = g
    if member_count == 0:
        return
    representative = first_same
    first_positive = first_same
    first_negative = first_opposite
    if first_opposite >= 0 and first_opposite < first_same:
        representative = first_opposite
        signed_count = -signed_count
        first_positive = first_opposite
        first_negative = first_same
    keep = duplicate_group_keep(
        member_count, signed_count, representative, first_positive, first_negative
    )
    if keep == -2:
        if drop_unorientable == 0 and representative == f:
            wp.atomic_add(out_error, error_index, 1)
        keep = wp.int32(-1)
    if input_order != 0:
        out_keep[f] = wp.where(keep == f, wp.int32(1), wp.int32(0))
    else:
        out_keep[f] = wp.where(representative == f, keep, wp.int32(-1))


@wp.kernel
def rank_kept_face_groups(
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    out_ranks: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # A kept group's rank within its ring, the number of kept groups whose sorted corners come
    # before its own, and at the ring's first kept group the ring's kept count, written at
    # ``ring + 1`` of the zeroed counts for the in-place scan: kept groups number in ascending
    # sorted-corner order, as the sorted runs' flags scan them.
    f = wp.int32(wp.tid())
    if keep[f] < 0:
        return
    p = face_ring(faces, f)
    span = ring_span(ring_offsets, p)
    key = face_ring_key(faces, f, 0)
    before = wp.int32(0)
    kept = wp.int32(0)
    for j in range(span[0], span[1]):
        g = ring[j]
        if keep[g] >= 0:
            kept += 1
            other = face_ring_key(faces, g, 0)
            if other[0] < key[0] or (other[0] == key[0] and other[1] < key[1]):
                before += 1
    out_ranks[f] = before
    if before == 0:
        out_counts[p + 1] = kept


@wp.kernel
def compact_kept_face_groups(
    faces: wp.array[wp.int32],
    keep: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
) -> None:
    # Each kept group's face at its row, its ring's first row plus its rank: what
    # ``compact_kept_duplicate_runs`` writes, with the row from the ring scan.
    f = wp.int32(wp.tid())
    kept_face = keep[f]
    if kept_face < 0:
        return
    row = counts[face_ring(faces, f)] + ranks[f]
    out_kept[row] = kept_face
    a, b, c = corner_triple(faces, kept_face)
    write_corner_triple(out_faces, row, a, b, c)


@wp.kernel
def reduce_largest_group(counts: wp.array[wp.int32], out_best: wp.array[wp.int64]) -> None:
    # The group with the most members, ties going to the lowest group index, reduced into one
    # ``int64`` by ``pack_ranked_key`` so the whole answer is a single ``wp.atomic_max``. Launch
    # over the group domain; ``out_best`` is one element seeded to ``-1``, which every real key
    # exceeds.
    #
    # An empty group contributes nothing, which matters because the group domain here is the *face*
    # domain -- a connected-component label is a representative face index, so most slots are empty.
    group = wp.int32(wp.tid())
    if counts[group] > 0:
        wp.atomic_max(out_best, 0, pack_ranked_key(counts[group], group))


@wp.kernel
def mark_degeneracy_seeds(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    critical_aspect_ratio: wp.float32,
    tiny_edge_length: wp.float32,
    out_vertex_mask: wp.array[wp.bool],
    out_count: wp.array[wp.int32],
) -> None:
    # Mark the corners of every face ``fix_degeneracies`` must repair -- aspect ratio at or above
    # the critical one, or a side no longer than the tiny length -- and count those faces, so the
    # caller reads one word to learn there is nothing to do. ``out_vertex_mask`` starts cleared;
    # concurrent writes all store ``True``.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    p0 = vertices[i0]
    p1 = vertices[i1]
    p2 = vertices[i2]
    shortest = wp.min(wp.min(wp.length(p1 - p0), wp.length(p2 - p1)), wp.length(p0 - p2))
    # ``not (aspect < critical)`` also takes a NaN ratio as degenerate.
    if triangle_aspect_ratio(p0, p1, p2) < critical_aspect_ratio and shortest > tiny_edge_length:
        return
    out_vertex_mask[i0] = True
    out_vertex_mask[i1] = True
    out_vertex_mask[i2] = True
    append_slot(out_count, 0)


@wp.func
def region_weight(inside: wp.bool) -> wp.float32:
    # A vertex mask as the per-vertex table the collapse passes compact: positive inside.
    return wp.where(inside, wp.float32(1.0), wp.float32(0.0))


@wp.kernel
def faces_in_vertex_region(
    faces: wp.array[wp.int32],
    region: wp.array[wp.float32],
    out_faces: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # A face is in ``fix_degeneracies``' region when its three corners are, the rule the collapse
    # candidates apply (``remesh.edge_faces_in_region``), written as the ``int32`` flags the flip
    # candidates read. The corners are copied beside them into the buffer the flips rewrite in
    # place, so a round needs no separate clone or flag conversion; once that buffer is the call's
    # own, ``out_faces`` is ``faces`` itself and each thread rewrites the corners it read.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    out_faces[3 * f] = i0
    out_faces[3 * f + 1] = i1
    out_faces[3 * f + 2] = i2
    inside = region[i0] > 0.0 and region[i1] > 0.0 and region[i2] > 0.0
    out_flags[f] = wp.where(inside, 1, 0)


@wp.func
def triangle_small(v0: wp.vec3, v1: wp.vec3, v2: wp.vec3, min_dbl_area: wp.float32) -> wp.bool:
    # ``collapse_small_triangles``' test, libigl's: the doubled area below ``min_dbl_area``. Shared
    # by the kernel that collapses the small faces and the remap that counts the ones a collapse
    # pass leaves, so the loop's stopping count is the next pass's own.
    return triangle_double_area(v0, v1, v2) < min_dbl_area


@wp.func
def small_triangle_edge(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32, min_dbl_area: wp.float32
) -> tuple[wp.int32, wp.int32]:
    # The edge face ``f`` collapses (libigl): its shortest edge when its double area is below
    # ``min_dbl_area``, else the self-loop ``(i0, i0)``, which unions nothing.
    i0, i1, i2 = corner_triple(faces, f)
    v0 = vertices[i0]
    v1 = vertices[i1]
    v2 = vertices[i2]
    a = i0
    b = i0
    if triangle_small(v0, v1, v2, min_dbl_area):
        # Shortest of the three edges (0,1), (1,2), (2,0); collapse its endpoints together.
        best = wp.length_sq(v1 - v0)
        b = i1
        update_argmin_pair(best, a, b, wp.length_sq(v2 - v1), i1, i2)
        update_argmin_pair(best, a, b, wp.length_sq(v0 - v2), i2, i0)
    return a, b


@wp.kernel(enable_backward=False)
def union_small_triangle_edges(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    min_dbl_area: wp.float32,
    prehook: wp.int32,
    parents: wp.array[wp.int32],
    out_pairs: wp.array2d[wp.int32],
    out_count: wp.array[wp.int32],
) -> None:
    # Union each small face's collapse edge (``small_triangle_edge``) into the identity forest as it
    # is formed, and count the small faces. ``prehook`` (warp-uniform) picks how:
    #
    # - ``0`` (CUDA) hooks the edge outright and writes no pairs: the forest is all the collapse
    #   reads of them, and the hook finishes in this launch.
    # - ``1`` (CPU) pre-hooks it and writes it as row ``f`` of ``out_pairs`` for
    #   ``ecl_hook_edges``. The CPU's serial threads build long chains along runs of needles
    #   without the pre-hook (1.3-1.5x a call on ``saddle_graded`` and ``dragon``); on CUDA the
    #   pre-hook and its second pass over the pairs cost more than they save (lucy 1.15x a call).
    #
    # ``out_count`` is how many faces were small, which is all the caller's loop reads: one
    # *conditional* append per small face (``append_slot``, one atomic a warp) -- contention
    # scales with the (rare) hits, not with the launch -- in place of a per-face flag buffer the
    # caller would reduce and read back.
    f = wp.int32(wp.tid())
    a, b = small_triangle_edge(vertices, faces, f, min_dbl_area)
    if prehook != 0:
        out_pairs[f, 0] = a
        out_pairs[f, 1] = b
    if a != b:
        if prehook != 0:
            ecl_prehook_pair(parents, a, b)
        else:
            ecl_hook_pair(parents, a, b)
        append_slot(out_count, 0)


@wp.func
def mark_face_fate(
    faces: wp.array[wp.int32],
    f: wp.int32,
    keep: wp.bool,
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    # Record a face's keep decision for the submesh compaction: the mask entry it reads, and, when
    # kept, the face and its three vertices flagged in the zeroed ``(n_faces + n_vertices,)`` rank
    # buffer, as ``selection.mark_submesh_faces_and_vertices`` does from a mask. Shared by the
    # kernels that decide each face's fate inline (``remap_mark_nondegenerate_faces``,
    # ``mark_kept_components``, ``mark_unfolded_faces``); they differ only in the decision.
    out_keep[f] = keep
    if keep:
        mark_submesh_face(faces, out_keep.shape[0], f, out_flags)


@wp.kernel
def face_mate_manifold_flags(
    mates: wp.array[wp.int32],
    allow_boundary: wp.bool,
    out_mask: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    """
    ``validation.mate_manifold_mask`` per face, also writing the mask as a ``0`` / ``1`` flag.

    For ``repair``'s edge-manifold passes, which compact the manifold faces: the flag is what
    ``compact_scanned_faces`` reads once scanned in place, so neither the all-``True`` fill nor a
    bool-to-flag pass sits between the test and the scan. The two kernels differ only in their
    outputs; the per-face rule is ``face_mates_edge_manifold`` in both.
    """
    f = wp.int32(wp.tid())
    keep = face_mates_edge_manifold(mates, f, allow_boundary)
    out_mask[f] = keep
    out_flags[f] = wp.where(keep, wp.int32(1), wp.int32(0))


# A face's fate under ``remove_non_manifold_faces(method="meshlab")``: smallest area first, a face
# on a non-manifold edge is deleted while one of its edges still has more than two live faces.
NON_MANIFOLD_UNDECIDED = wp.int32(0)
NON_MANIFOLD_KEPT = wp.int32(1)
NON_MANIFOLD_DELETED = wp.int32(2)


@wp.func
def non_manifold_edge_root(mates: wp.array[wp.int32], h: wp.int32) -> wp.int32:
    # The lowest halfedge on ``h``'s edge when three or more faces share it (``halfedge_mates``'
    # ``-2 - lowest`` code), else -1. Keys every per-edge table below, and it is the first
    # halfedge of the edge's run in the sorted key order (ties sort by index).
    m = mates[h]
    return wp.where(m <= -2, -2 - m, -1)


@wp.kernel
def non_manifold_edge_runs(
    mates: wp.array[wp.int32],
    key_order: wp.array[wp.int32],
    out_positions: wp.array[wp.int32],
    out_run_lengths: wp.array[wp.int32],
    out_live: wp.array[wp.int32],
) -> None:
    # Each halfedge's slot in the key order, and the number of halfedges on each non-manifold edge
    # (counted at its root, which ``wp.zeros`` started at 0): with the root's slot, the run of
    # halfedges ``key_order[positions[root] : positions[root] + run_lengths[root]]``. The same
    # count goes into ``out_live`` (zeroed too), the live counts the rounds then lower, rather
    # than a copy of the lengths.
    #
    # These three tables are ``3 * n_faces`` wide for the few non-manifold roots. Numbering the
    # roots and launching the rounds over the candidate faces alone would save the tables' memset
    # and the rounds' full-width launches: 0.68 and 0.83 ms of device time (five rounds) on
    # ``lucy``, a 26.6 ms call whose peak is the pairing's sort, not these (2026-11-02): declined.
    i = wp.int32(wp.tid())
    h = key_order[i]
    out_positions[h] = i
    root = non_manifold_edge_root(mates, h)
    if root >= 0:
        wp.atomic_add(out_run_lengths, root, 1)
        wp.atomic_add(out_live, root, 1)


@wp.kernel
def mark_non_manifold_candidates(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    out_states: wp.array[wp.int32],
    out_areas: wp.array[wp.float32],
    out_keep: wp.array[wp.bool],
    out_undecided: wp.array[wp.int32],
) -> None:
    # A face on a non-manifold edge starts undecided and is counted; every other face is kept.
    f = wp.int32(wp.tid())
    candidate = wp.bool(False)
    for k in range(3):
        if non_manifold_edge_root(mates, 3 * f + k) >= 0:
            candidate = True
    out_states[f] = wp.where(candidate, NON_MANIFOLD_UNDECIDED, NON_MANIFOLD_KEPT)
    # The area of the ascending corner triple, so a face and every copy of it, whatever its
    # winding or starting corner, tie bit for bit on both devices and the face index decides.
    i0, i1, i2 = corner_triple(faces, f)
    a, b, c = sort3(i0, i1, i2)
    out_areas[f] = 0.5 * wp.length(wp.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]))
    out_keep[f] = True
    if candidate:
        wp.atomic_add(out_undecided, 0, 1)


@wp.kernel
def decide_non_manifold_faces(
    mates: wp.array[wp.int32],
    key_order: wp.array[wp.int32],
    positions: wp.array[wp.int32],
    run_lengths: wp.array[wp.int32],
    live: wp.array[wp.int32],
    states: wp.array[wp.int32],
    areas: wp.array[wp.float32],
    out_decisions: wp.array[wp.int32],
    out_undecided: wp.array[wp.int32],
) -> None:
    # One round of the smallest-first deletion, read from the state the last commit left. An
    # undecided face is decided once no undecided face visited before it shares one of its
    # non-manifold edges: then every face that could change its edges' live counts has acted, so
    # it is deleted if one of them still has more than two live faces, as the serial visit would.
    # Two faces deciding in one round share no such edge (one would wait for the other), so the
    # commit's decrements never reach a count another decision read.
    f = wp.int32(wp.tid())
    if f == 0:
        out_undecided[0] = 0
    if states[f] != NON_MANIFOLD_UNDECIDED:
        return
    ready = wp.bool(True)
    crowded = wp.bool(False)
    for k in range(3):
        root = non_manifold_edge_root(mates, 3 * f + k)
        if root >= 0:
            start = positions[root]
            for j in range(run_lengths[root]):
                g = key_order[start + j] // 3
                # The visiting order: ascending area, ties by face index.
                if states[g] == NON_MANIFOLD_UNDECIDED and indexed_heap_before(areas, g, f):
                    ready = False
            if live[root] > 2:
                crowded = True
    decision = NON_MANIFOLD_UNDECIDED
    if ready:
        decision = wp.where(crowded, NON_MANIFOLD_DELETED, NON_MANIFOLD_KEPT)
    out_decisions[f] = decision


@wp.kernel
def commit_non_manifold_faces(
    mates: wp.array[wp.int32],
    decisions: wp.array[wp.int32],
    states: wp.array[wp.int32],
    live: wp.array[wp.int32],
    keep: wp.array[wp.bool],
    out_undecided: wp.array[wp.int32],
) -> None:
    # ``decide_non_manifold_faces``' decisions written back: a deleted face leaves its
    # non-manifold edges' live counts, and a face still waiting is counted for the host's stop
    # test. In place on ``states``, ``live`` and ``keep``.
    f = wp.int32(wp.tid())
    if states[f] != NON_MANIFOLD_UNDECIDED:
        return
    decision = decisions[f]
    states[f] = decision
    if decision == NON_MANIFOLD_DELETED:
        keep[f] = False
        for k in range(3):
            root = non_manifold_edge_root(mates, 3 * f + k)
            if root >= 0:
                wp.atomic_sub(live, root, 1)
    elif decision == NON_MANIFOLD_UNDECIDED:
        wp.atomic_add(out_undecided, 0, 1)


@wp.kernel
def nondegenerate_face_flags(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``triangles.face_nondegenerate_mask`` also writing the mask as the ``0`` / ``1`` flag
    # ``compact_scanned_faces`` reads once scanned, for
    # ``remove_degenerate_and_non_manifold_faces``' prefilter: ``mark_nondegenerate_faces`` with a
    # plain flag in place of the submesh marking.
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    keep = triangle_nondegenerate(v0, v1, v2)
    out_keep[f] = keep
    out_flags[f] = wp.where(keep, wp.int32(1), wp.int32(0))


@wp.kernel
def compact_scanned_faces(
    inclusive: wp.array[wp.int32], faces: wp.array[wp.int32], out_faces: wp.array[wp.int32]
) -> None:
    # The faces whose ``0`` / ``1`` flag the caller scanned in place, at their compact rows: the
    # ``scatter.scatter_index_where_scanned`` pass and the row gather it would feed, in one launch
    # with no index buffer between them.
    compact_scanned_face(inclusive, wp.int32(wp.tid()), faces, out_faces)


@wp.kernel
def mark_nondegenerate_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``triangles.face_nondegenerate_mask`` and the submesh compaction's marking in one pass, for
    # ``remove_degenerate_faces``: ``remap_mark_nondegenerate_faces`` without the remap.
    f = wp.int32(wp.tid())
    v0, v1, v2 = face_vertices(vertices, faces, f)
    mark_face_fate(faces, f, triangle_nondegenerate(v0, v1, v2), out_keep, out_flags)


@wp.kernel
def mark_unfolded_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    face_normals: wp.array[wp.vec3],
    mates: wp.array[wp.int32],
    max_fold_angle: wp.float32,
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    # ``validation.face_defective_mask`` at its fold criterion alone and the submesh compaction's
    # marking in one pass, for ``remove_folded_faces``: a face is kept unless it folds. The wrapper
    # passes ``face_normals`` as ``None``, so each normal is formed where the fold test reads it.
    f = wp.int32(wp.tid())
    folded = face_defective(
        vertices,
        faces,
        face_normals,
        mates,
        f,
        wp.float32(-1.0),
        wp.float32(-2.0),
        FOLD_ANGLE_OFF,
        max_fold_angle,
    )
    mark_face_fate(faces, f, not folded, out_keep, out_flags)


@wp.kernel
def remap_mark_nondegenerate_faces(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    min_dbl_area: wp.float32,
    out_faces: wp.array[wp.int32],
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
    out_small: wp.array[wp.int32],
) -> None:
    # One collapse pass after the merge closure: remap each corner to its class label, test the
    # remapped triangle with ``face_nondegenerate_mask``'s predicate, and mark the survivors for the
    # submesh compaction, which reads ``out_faces`` as its face buffer. A survivor that is still
    # small is counted in ``out_small``: the compaction keeps its corners' positions and order, so
    # this is the count the next pass's ``union_small_triangle_edges`` would find, and a pass
    # that leaves none ends the loop without that launch.
    f = wp.int32(wp.tid())
    i0, i1, i2 = corner_triple(faces, f)
    a = labels[i0]
    b = labels[i1]
    c = labels[i2]
    write_corner_triple(out_faces, f, a, b, c)
    v0 = vertices[a]
    v1 = vertices[b]
    v2 = vertices[c]
    keep = triangle_nondegenerate(v0, v1, v2)
    mark_face_fate(out_faces, f, keep, out_keep, out_flags)
    if keep and triangle_small(v0, v1, v2, min_dbl_area):
        wp.atomic_add(out_small, 0, 1)


@wp.kernel
def reverse_face_winding(faces: wp.array[wp.int32], out_faces: wp.array[wp.int32]) -> None:
    # np.fliplr on an (n, 3) face block. All three indices are read before any is written, so
    # this is safe to run in place (out_faces is faces).
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    write_corner_triple(out_faces, f, c, b, a)


@wp.func
def write_face_winding(
    faces: wp.array[wp.int32], f: wp.int32, reversed_winding: wp.bool, out_faces: wp.array[wp.int32]
) -> None:
    """Copy face ``f``'s corners, reversed (``np.fliplr``) when ``reversed_winding``."""
    # The reversal trimesh (``fix_winding``, ``fix_normals``) and igl (``bfs_orient``) write, so a
    # repaired face table equals theirs row for row rather than up to a rotation of each row.
    i0, i1, i2 = corner_triple(faces, f)
    write_corner_triple_reversible(out_faces, f, i0, i1, i2, reversed_winding)


@wp.kernel
def flip_faces_by_parity(
    faces: wp.array[wp.int32], words: wp.array[wp.int32], out_faces: wp.array[wp.int32]
) -> None:
    """Copy ``faces`` to ``out_faces``, reversing winding (swap corners 1,2) where a face flips."""
    # ``validation.face_flip_mask``'s flatten and a masked flip in one pass: each face's flip is
    # read off the parity words where it is applied, so no mask is stored between two launches.
    f = wp.int32(wp.tid())
    write_face_winding(faces, f, face_parity_flip(words, f), out_faces)


@wp.func
def flipped_halfedge(h: wp.int32, flipped: wp.bool) -> wp.int32:
    # Where halfedge ``h`` lands when ``write_face_winding`` reverses its face: ``(a, b, c)``
    # becomes ``(c, b, a)``, so the halfedges ``a -> b``, ``b -> c``, ``c -> a`` become ``b -> a``,
    # ``c -> b``, ``a -> c`` at local slots 1, 0, 2: slots 0 and 1 swap and slot 2 stays.
    if not flipped:
        return h
    base = (h // 3) * 3
    k = h - base
    return base + wp.where(k == 2, 2, 1 - k)


@wp.kernel
def flip_faces_and_mates_by_parity(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    words: wp.array[wp.int32],
    out_faces: wp.array[wp.int32],
    out_mates: wp.array[wp.int32],
) -> None:
    # ``flip_faces_by_parity``, also carrying ``faces``' halfedge mates over to the flipped faces,
    # so a consumer of the wound mesh pairs no halfedges again.
    f = wp.int32(wp.tid())
    flip = face_parity_flip(words, f)
    write_face_winding(faces, f, flip, out_faces)
    for k in range(3):
        h = 3 * f + k
        mate = mates[h]
        # The face whose flip moves mate code ``mate``: the mate's own, or a ``-2 - lowest`` code's
        # lowest halfedge's. Face 0 for a boundary ``-1``, which no flip moves, so that face's flip
        # is read unguarded and ignored below.
        mate_flip = face_parity_flip(
            words, wp.where(mate == -1, wp.int32(0), mate_halfedge(mate) // 3)
        )
        # The mate code once ``write_face_winding`` has reversed that face when ``mate_flip``. A
        # flip moves halfedges within their own face (``flipped_halfedge``) and pairs the same
        # undirected edges, so a mate is the old one moved with its face. A ``-2 - lowest`` code
        # moves its halfedge too, which then still names a halfedge of the edge but no longer
        # always its lowest; a ``-1`` stays.
        moved = mate
        if mate >= 0:
            moved = flipped_halfedge(mate, mate_flip)
        elif mate <= -2:
            moved = -2 - flipped_halfedge(-2 - mate, mate_flip)
        out_mates[flipped_halfedge(h, flip)] = moved


# The per-face measure a component sums (``face_group_measure``): ``remove_small_components``'
# area, ``make_volume(multibody=True)``'s signed volume.
GROUP_MEASURE_AREA = wp.int32(0)
GROUP_MEASURE_VOLUME = wp.int32(1)


@wp.func
def face_group_measure(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], f: wp.int32, measure: wp.int32
) -> wp.float32:
    # Face ``f``'s share of its component's sum, computed where it is summed rather than written to
    # a per-face buffer for a scatter to read back. ``GROUP_MEASURE_AREA`` is ``triangle_quality``'s
    # area, the value ``triangles.face_quality(metric="area")`` stores; ``GROUP_MEASURE_VOLUME`` the
    # signed tetrahedron volume from the origin, ``triangles.face_signed_volumes``'.
    if measure == GROUP_MEASURE_AREA:
        v0, v1, v2 = face_vertices(vertices, faces, f)
        return triangle_quality(v0, v1, v2, QUALITY_AREA)
    return face_signed_volume(vertices, faces, f, wp.vec3())


@wp.kernel
def scatter_face_measure_by_group(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    groups: wp.array[wp.int32],
    measure: wp.int32,
    sums: GroupSumPass,
    out_group_measure: wp.array[wp.float32],
) -> None:
    # Each face's measure (``face_group_measure``) into its group's sum (``scatter.scatter_add``):
    # one ``float32`` atomic in arrival order with ``ordito.config``'s deterministic setting off,
    # pooled across the lanes sharing a component (``ARRIVAL_POOL_PEERS``: dragon 0.87x the
    # uniform test, elsewhere at par), or a pass of the exact group sum with it on, recomputing
    # the measure bit for bit each pass.
    # Declined: each label's sum in four copies, a warp adding into one (``reduce.copy_slot``),
    # against a few large components' contention on scrambled faces; the copies' zeroing and
    # reads cost more than they saved (whole calls 1.01-1.15x off, 1.16-1.41x on; 0.86-0.98x off
    # scrambled; 64 components of 1.3 M faces).
    f = wp.int32(wp.tid())
    value = face_group_measure(vertices, faces, f, measure)
    scatter_add(out_group_measure, sums, groups[f], value, ARRIVAL_POOL_PEERS)


# ``remove_small_components``' four criteria, as the selector ``component_kept`` branches on.
COMPONENT_MIN_FACES = wp.int32(0)
COMPONENT_MIN_AREA = wp.int32(1)
COMPONENT_MIN_DIAMETER = wp.int32(2)
COMPONENT_LARGEST = wp.int32(3)


@wp.func
def component_kept(
    criterion: wp.int32,
    group: wp.int32,
    counts: wp.array[wp.int32],
    statistic: wp.array[wp.float32],
    statistic_sums: GroupSumPass,
    corners: wp.array[wp.float32],
    best: wp.array[wp.int64],
    min_count: wp.int32,
    min_value: wp.float32,
) -> wp.bool:
    # Whether ``group`` survives ``remove_small_components``' criterion, read from the one per-group
    # table that criterion accumulated (the others are never read, so the wrapper passes ``None``;
    # the branch is warp-uniform). Every bound is inclusive.
    #
    # - ``COMPONENT_MIN_FACES``: the group's member count (``scatter.count_occurrences``).
    # - ``COMPONENT_MIN_AREA``: its summed area (``scatter_face_measure_by_group``), read through
    #   ``reduce.read_group_sum`` from ``statistic`` and ``statistic_sums`` with no finish launch.
    # - ``COMPONENT_MIN_DIAMETER``: its bounding-box diagonal, decoded from the packed box
    #   ``scatter.scatter_group_bounds`` accumulated, so no per-group diagonal table is written.
    # - ``COMPONENT_LARGEST``: the group ``reduce_largest_group`` chose. Recomputing the key and
    #   testing it against the reduced maximum keeps this readback-free: the winning group index is
    #   never brought to the host, and the ``-1`` seed keeps nothing when there are no groups.
    if criterion == COMPONENT_MIN_FACES:
        return counts[group] >= min_count
    if criterion == COMPONENT_MIN_AREA:
        return read_group_sum(statistic, statistic_sums, group) >= min_value
    if criterion == COMPONENT_MIN_DIAMETER:
        return packed_box_diagonal(corners, group) >= min_value
    return pack_ranked_key(counts[group], group) == best[0]


@wp.kernel
def mark_kept_components(
    faces: wp.array[wp.int32],
    groups: wp.array[wp.int32],
    criterion: wp.int32,
    counts: wp.array[wp.int32],
    statistic: wp.array[wp.float32],
    statistic_sums: GroupSumPass,
    corners: wp.array[wp.float32],
    best: wp.array[wp.int64],
    min_count: wp.int32,
    min_value: wp.float32,
    out_keep: wp.array[wp.bool],
    out_flags: wp.array[wp.int32],
) -> None:
    # The keep decision and the submesh extraction's marking pass in one launch: each face reads its
    # group's fate (``component_kept``) and, when kept, flags itself and its vertices in the zeroed
    # ``(n_faces + n_vertices,)`` rank buffer exactly as
    # ``selection.mark_submesh_faces_and_vertices`` does from a mask. ``out_keep`` is that mask,
    # which the compaction still reads.
    f = wp.int32(wp.tid())
    keep = component_kept(
        criterion, groups[f], counts, statistic, statistic_sums, corners, best, min_count, min_value
    )
    mark_face_fate(faces, f, keep, out_keep, out_flags)


@wp.kernel
def flip_faces_by_component_sign(
    faces: wp.array[wp.int32],
    labels: wp.array[wp.int32],
    component_sum: wp.array[wp.float32],
    component_sums: GroupSumPass,
    out_faces: wp.array[wp.int32],
) -> None:
    # A face is reversed when its component's sum is negative. ``make_volume(multibody=True)``
    # sums the signed volume, so an inward-wound component flips; ``triangulate_point_cloud``
    # sums the normal at the component's farthest corner along its direction from the box centre.
    #
    # The component's sum is read through this face's own label rather than gathered into a
    # per-face buffer first: the Python-scope form was an ``indexedarray`` view, a ``wp.map`` to
    # materialise a face-sized flag array, and then this pass to consume it -- two launches and a
    # buffer for a value one indirection away. Measured 1.15x on ``make_volume(multibody=True)``.
    # The sum is read through ``reduce.read_group_sum`` likewise, so the exact group sum needs no
    # finish launch.
    f = wp.int32(wp.tid())
    write_face_winding(
        faces,
        f,
        read_group_sum(component_sum, component_sums, labels[f]) < wp.float32(0.0),
        out_faces,
    )


@wp.kernel
def scatter_split_corners(
    faces: wp.array[wp.int32],
    vertices: wp.array[wp.vec3],
    roots: wp.array[wp.int32],
    root_ranks: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    out_new_faces: wp.array[wp.int32],
    out_source: wp.array[wp.int32],
    out_new_vertices: wp.array[wp.vec3],
    out_twins: wp.array[wp.int32],
) -> None:
    # Number each corner's component and, from its root corner alone, write the component's source
    # vertex and position. ``seams.scatter_corner_values`` is the same ranking for a value the
    # corners share, with no source map and no root test.
    #
    # A non-empty ``out_twins`` (``None`` at launch otherwise; it may be ``mates`` itself, each
    # thread reading and writing only entry ``h``) also gets each halfedge's twin, ``-1`` where it
    # has none: a mate table of the split faces whose pairs connect exactly the faces the split
    # faces' own ``halfedge.halfedge_mates`` pairs connect. A twin pair joins its corners at both
    # ends, so it still pairs after the split, and any other two halfedges sharing both copies
    # share a copy only through a chain of twin-joined corners, whose faces the twins connect
    # already. A face-component labelling over it is the split faces' own, without pairing them.
    h = wp.int32(wp.tid())
    root, rank = write_corner_component_rank(roots, root_ranks, h, out_new_faces)
    if root == h:
        v = faces[h]
        out_source[rank] = v
        out_new_vertices[rank] = vertices[v]
    if out_twins.shape[0] > 0:
        twin, _defect = mate_twin_defect(faces, mates[h], h)
        out_twins[h] = twin


@wp.func
def is_interior_degree3(ring_start: wp.int32, ring_end: wp.int32, on_boundary: wp.bool) -> wp.bool:
    # An interior vertex with exactly three incident faces, read off a one-ring CSR. Its ring size
    # *is* the face count, so a boundary vertex with three faces has four neighbours and is excluded
    # by the flag rather than by the count. ``interior_degree3_rim`` is the same test from the three
    # faces alone.
    return not on_boundary and ring_end - ring_start == 3


@wp.func
def is_interior_degree3_in_region(
    ring_start: wp.int32, ring_end: wp.int32, on_boundary: wp.bool, in_region: wp.bool
) -> wp.bool:
    # ``is_interior_degree3`` restricted to a caller's vertex region, so the restriction rides the
    # same map rather than a second pass over the mask.
    return in_region and is_interior_degree3(ring_start, ring_end, on_boundary)


@wp.func
def wins_degree3_conflict(
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    candidate: wp.array[wp.bool],
    v: wp.int32,
) -> wp.bool:
    # Two adjacent candidates share faces, so only one of them can be removed in a pass. The lowest
    # index wins, which makes the choice deterministic and independent of launch order -- the same
    # rule the Delaunay flip pass uses to resolve competing edges.
    #
    # The ring form of the rule ``emit_degree3_replacement`` decides from its three-face tables,
    # for ``flatten_degree3_vertices``, whose ``rings=`` argument hands it a one-ring CSR. The two
    # are one rule over two representations of the same fan: a candidate's neighbours are its ring
    # destinations here and its rim there, the same three vertices.
    if not candidate[v]:
        return False
    for slot in range(ring_offsets[v], ring_offsets[v + 1]):
        neighbour = halfedge_destination(faces, ring_halfedges[slot])
        if candidate[neighbour] and neighbour < v:
            return False
    return True


@wp.func
def record_degree3_halfedge(
    faces: wp.array[wp.int32],
    h: wp.int32,
    counts: wp.array[wp.int32],
    link_sums: wp.array[wp.int32],
    fans: wp.array2d[wp.int32],
) -> wp.int32:
    # One halfedge's share of ``remove_degree3_vertices``' per-vertex tables, in place of a whole
    # one-ring CSR: its origin's corner count (its face count), the origin's first three outgoing
    # halfedges in arrival order, and a telescoping sum over its link.
    #
    # The link sum adds ``x - y`` for the edge ``x -> y`` opposite each outgoing halfedge. Around an
    # interior vertex those edges form a closed cycle, so every link vertex is added once and
    # subtracted once and the sum is exactly zero; around a boundary fan they form one chain from
    # ``x_first`` to ``y_last``, two distinct vertices, so it is not -- modulo 2^32 too, because the
    # telescoped value lies strictly inside ``(-2^31, 2^31)``. Zero is therefore a sound "may be
    # interior" flag, which is all ``emit_degree3_replacement``'s next-pass signal needs from it.
    #
    # The table's row is arrival-ordered, so only its *contents* are meaningful;
    # ``interior_degree3_rim`` canonicalizes it.
    v = faces[h]
    x = halfedge_destination(faces, h)
    y = halfedge_destination(faces, halfedge_next(h))
    slot = wp.atomic_add(counts, v, 1)
    if slot < 3:
        fans[v, slot] = h
    wp.atomic_add(link_sums, v, x - y)
    # The arrival slot: ``0`` for exactly one halfedge of every referenced vertex.
    return slot


@wp.kernel
def degree3_fan_tables_input(
    faces: wp.array[wp.int32],
    mates: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_link_sums: wp.array[wp.int32],
    out_fans: wp.array2d[wp.int32],
    out_faces: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
    out_defects: wp.array[wp.int32],
) -> None:
    # Pass 0 of ``remove_degree3_vertices``, over the input's halfedges: the fan tables, plus the
    # three things only the first pass does. It copies the input into the front of the pass loop's
    # fixed-capacity face buffer (``out_faces``) and sets its kept flags, one store per face from
    # its first halfedge, in place of a copy and a fill; and it counts its halfedge's twin defect
    # from the input's halfedge mates into ``out_defects`` -- the input validation, riding on
    # this launch and on the pass's one readback -- with, in its third slot, the input's referenced
    # vertex count: each removal unreferences exactly its centre, so the output's vertex count is
    # this less the removals and the final compaction needs no readback. ``degree3_fan_tables`` is
    # every later pass.
    h = wp.int32(wp.tid())
    _twin, defect = mate_twin_defect(faces, mates[h], h)
    if defect != HALFEDGE_DEFECT_NONE:
        wp.atomic_add(out_defects, defect, 1)
    out_faces[h] = faces[h]
    if h % 3 == 0:
        out_kept[h // 3] = 1
    if record_degree3_halfedge(faces, h, out_counts, out_link_sums, out_fans) == 0:
        wp.atomic_add(out_defects, 2, 1)


@wp.kernel
def degree3_fan_tables(
    faces: wp.array[wp.int32],
    kept: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_link_sums: wp.array[wp.int32],
    out_fans: wp.array2d[wp.int32],
) -> None:
    # Every pass of ``remove_degree3_vertices`` after the first, over the fixed-capacity face
    # buffer's used rows: the fan tables of the faces still kept. A replaced fan's faces stay in the
    # buffer with their flag cleared and the replacements are appended after the last used row, so
    # no pass compacts; a cleared row exits here.
    #
    # Its fixed buffer makes every pass recordable, and recording passes 1 onward under
    # ``_common.record_device_loop`` (``array.loop_advance`` closing each round, so no per-pass
    # read) was built and declined: interleaved against the host loop of one small read per pass,
    # it was 0.86x at ``dragon`` (two passes) and 0.87-0.96x at ``happy_buddha`` (three). The
    # recording costs more than the reads it removes at one or two replayed passes, and no
    # benchmark mesh takes more.
    h = wp.int32(wp.tid())
    if kept[h // 3] == 0:
        return
    record_degree3_halfedge(faces, h, out_counts, out_link_sums, out_fans)


@wp.func
def interior_degree3_rim(
    faces: wp.array[wp.int32], counts: wp.array[wp.int32], fans: wp.array2d[wp.int32], v: wp.int32
) -> wp.vec3i:
    # The replacement triangle of ``v`` when it is an interior vertex with exactly three faces, and
    # ``(-1, -1, -1)`` otherwise. Everything is local to the three faces: an interior degree-3
    # vertex's three opposite edges form one directed 3-cycle ``a -> b -> c -> a``, and that cycle
    # in order *is* the triangle over its rim, wound the way the fan was. A boundary fan's opposite
    # edges form an open chain and fail the test, so no boundary flag is needed.
    #
    # The cycle starts at the lowest-indexed of the three halfedges, which is where
    # ``vertex_one_rings`` starts an interior ring -- so ``(a, b, c)`` is the ring's destinations
    # in ring order, and the replacement is the one the ring walk wrote.
    none = wp.vec3i(-1, -1, -1)
    if counts[v] != 3:
        return none
    h0 = wp.min(wp.min(fans[v, 0], fans[v, 1]), fans[v, 2])
    a = halfedge_destination(faces, h0)
    b = halfedge_destination(faces, halfedge_next(h0))
    c = wp.int32(-1)
    for k in range(3):
        h = fans[v, k]
        if halfedge_destination(faces, h) == b:
            c = halfedge_destination(faces, halfedge_next(h))
    if a == v or b == v or c == v or c == a or c == b or a == b:
        return none
    # Each of the three cycle edges must be matched by exactly one halfedge's opposite edge.
    matched = wp.int32(0)
    for k in range(3):
        h = fans[v, k]
        x = halfedge_destination(faces, h)
        y = halfedge_destination(faces, halfedge_next(h))
        if x == a and y == b:
            matched |= 1
        elif x == b and y == c:
            matched |= 2
        elif x == c and y == a:
            matched |= 4
    if matched != 7:
        return none
    return wp.vec3i(a, b, c)


@wp.func
def selected_degree3_rim(
    faces: wp.array[wp.int32], counts: wp.array[wp.int32], fans: wp.array2d[wp.int32], v: wp.int32
) -> wp.vec3i:
    # ``interior_degree3_rim`` of a vertex this pass removes, ``(-1, -1, -1)`` for any other. Two
    # adjacent candidates share faces, so only one of them can be removed in a pass: the lowest
    # index wins, which makes the choice deterministic and independent of launch order -- the same
    # rule the Delaunay flip pass uses to resolve competing edges. Nothing here needs another
    # thread's *selection*, only its candidacy, which is recomputed from the read-only tables.
    rim = interior_degree3_rim(faces, counts, fans, v)
    if rim[0] < 0:
        return rim
    for k in range(3):
        neighbour = rim[k]
        if neighbour < v and interior_degree3_rim(faces, counts, fans, neighbour)[0] >= 0:
            return wp.vec3i(-1, -1, -1)
    return rim


@wp.func
def replace_degree3_fan(
    fans: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    link_sums: wp.array[wp.int32],
    n_input_faces: wp.int32,
    v: wp.int32,
    rim: wp.vec3i,
    slot: wp.int32,
    slot_sources: wp.array[wp.int32],
    lost: wp.array[wp.int32],
    kept: wp.array[wp.int32],
    new_faces: wp.array2d[wp.int32],
    next_candidates: wp.array[wp.int32],
) -> None:
    # Replace ``v``'s fan by the triangle over its rim, in appended row ``slot``: what the two emit
    # kernels share. ``emit_degree3_replacement`` says what each table holds.
    kept[n_input_faces + slot] = 1
    # ``slot_sources`` (empty unless a provenance is asked for) names each row's input face: the
    # replacement takes its fan's lowest-halfedge face's, which no other fan of this pass touches.
    if slot_sources.shape[0] > 0:
        h0 = wp.min(wp.min(fans[v, 0], fans[v, 1]), fans[v, 2])
        slot_sources[n_input_faces + slot] = slot_sources[h0 // 3]
    for k in range(3):
        r = rim[k]
        kept[fans[v, k] // 3] = 0
        new_faces[slot, k] = r
        before = wp.atomic_add(lost, r, 1)
        if link_sums[r] == 0 and counts[r] - before == 4:
            wp.atomic_add(next_candidates, 0, 1)


@wp.kernel
def emit_degree3_replacement(
    faces: wp.array[wp.int32],
    fans: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    link_sums: wp.array[wp.int32],
    n_input_faces: wp.int32,
    cursor: wp.array[wp.int32],
    slot_sources: wp.array[wp.int32],
    out_lost: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
    out_new_faces: wp.array2d[wp.int32],
    out_next_candidates: wp.array[wp.int32],
) -> None:
    # Selection (``selected_degree3_rim``) and replacement in one pass, with no selection mask
    # written or read back.
    #
    # ``cursor`` is the count of replacements appended by every pass so far, so it hands out each
    # replacement's row in ``out_new_faces`` -- the face buffer past the input's ``n_input_faces``
    # rows, which ``faces`` also views -- and read at the end is the number of vertices removed.
    # Rows are appended pass after pass, so the kept rows in buffer order are the order a
    # compaction after every pass would have produced. Within a pass they are in arrival order, and
    # that order reaches further than itself: a later fan starts at its lowest halfedge, which
    # settles its replacement's first corner and source face. ``emit_ranked_degree3_replacement``
    # is the deterministic setting's.
    #
    # Each fan face's kept flag is cleared here and each replacement's set, so ``out_kept`` is the
    # kept-face flag the caller scans in place into its ranks once the loop ends.
    #
    # ``out_next_candidates`` counts the rim vertices this pass may turn into candidates. Each
    # selected fan takes two of a rim vertex's faces and gives back one, so a rim vertex's count
    # falls by one per selected fan; a candidate needs it to land on exactly 3 with a closed link.
    # ``out_lost`` tallies the decrements, and the decrement that lands on 3 counts it -- a later
    # one taking it lower is not seen, so the signal is conservative (at worst one extra detection
    # pass that finds nothing) but never misses a candidate. Only zero versus non-zero is read, and
    # non-zero implies this pass selected something, which is why it alone continues the loop.
    v = wp.int32(wp.tid())
    rim = selected_degree3_rim(faces, counts, fans, v)
    if rim[0] < 0:
        return
    slot = wp.atomic_add(cursor, 0, 1)
    replace_degree3_fan(
        fans,
        counts,
        link_sums,
        n_input_faces,
        v,
        rim,
        slot,
        slot_sources,
        out_lost,
        out_kept,
        out_new_faces,
        out_next_candidates,
    )


@wp.kernel
def flag_selected_degree3(
    faces: wp.array[wp.int32],
    fans: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # One for each vertex this pass removes, zero for the rest: scanned in place, the rank
    # ``emit_ranked_degree3_replacement`` takes its row from.
    v = wp.int32(wp.tid())
    out_flags[v] = wp.where(selected_degree3_rim(faces, counts, fans, v)[0] >= 0, 1, 0)


@wp.kernel
def emit_ranked_degree3_replacement(
    ranks: wp.array[wp.int32],
    first_row: wp.int32,
    faces: wp.array[wp.int32],
    fans: wp.array2d[wp.int32],
    counts: wp.array[wp.int32],
    link_sums: wp.array[wp.int32],
    n_input_faces: wp.int32,
    cursor: wp.array[wp.int32],
    slot_sources: wp.array[wp.int32],
    out_lost: wp.array[wp.int32],
    out_kept: wp.array[wp.int32],
    out_new_faces: wp.array2d[wp.int32],
    out_next_candidates: wp.array[wp.int32],
) -> None:
    # ``emit_degree3_replacement`` with the rows in the order of the removed vertices, from the
    # inclusive scan ``ranks`` of ``flag_selected_degree3``, after the ``first_row`` rows of the
    # passes before. ``cursor`` is still the count, which the caller reads.
    v = wp.int32(wp.tid())
    rank, selected = scanned_count(ranks, v)
    if selected == 0:
        return
    wp.atomic_add(cursor, 0, 1)
    replace_degree3_fan(
        fans,
        counts,
        link_sums,
        n_input_faces,
        v,
        interior_degree3_rim(faces, counts, fans, v),
        first_row + rank,
        slot_sources,
        out_lost,
        out_kept,
        out_new_faces,
        out_next_candidates,
    )


@wp.kernel
def mark_kept_face_vertices(
    faces: wp.array[wp.int32], kept: wp.array[wp.int32], out_flags: wp.array[wp.int32]
) -> None:
    # ``mark_referenced`` over the kept faces of ``remove_degree3_vertices``' face buffer only.
    h = wp.int32(wp.tid())
    if kept[h // 3] != 0:
        out_flags[faces[h]] = 1


@wp.func
def kept_row(kept_inclusive: wp.array[wp.int32], t: wp.int32) -> wp.int32:
    # The output row of ``remove_degree3_vertices``' face slot ``t``, ``-1`` when it was dropped.
    row, kept = scanned_count(kept_inclusive, t)
    if kept != 0:
        return row
    return -1


@wp.func
def referenced_row(
    referenced_inclusive: wp.array[wp.int32], n_kept: wp.int32, t: wp.int32
) -> wp.int32:
    # The output index of vertex ``t``, ``-1`` when no kept face names it. The first referenced
    # entry's predecessor in the one scan is the last kept flag's, whose value is the kept total.
    start = n_kept
    if t > 0:
        start = referenced_inclusive[t - 1]
    if referenced_inclusive[t] != start:
        return start - n_kept
    return -1


@wp.kernel
def compact_kept_faces_and_vertices(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    kept_inclusive: wp.array[wp.int32],
    referenced_inclusive: wp.array[wp.int32],
    n_kept: wp.int32,
    out_vertices: wp.array[wp.vec3],
    out_faces: wp.array[wp.int32],
) -> None:
    # ``remove_degree3_vertices``' output in one pass: the kept faces in buffer order with their
    # corners renumbered, and the referenced positions compacted -- a face compaction followed by
    # ``remove_unreferenced_vertices``' mark, scan and ``compact_referenced`` would be two passes
    # and a second face buffer. ``kept_inclusive`` and ``referenced_inclusive`` are two views of
    # *one* in-place scan over the kept flags followed by the referenced flags, so the referenced
    # ranks carry the ``n_kept`` total in front of them. Launched over ``max(n_vertices, n_used)``
    # for the ``n_used`` face rows ever written.
    t = wp.int32(wp.tid())
    if t < kept_inclusive.shape[0]:
        row = kept_row(kept_inclusive, t)
        if row >= 0:
            for k in range(3):
                out_faces[3 * row + k] = referenced_inclusive[faces[3 * t + k]] - n_kept - 1
    if t < vertices.shape[0]:
        index = referenced_row(referenced_inclusive, n_kept, t)
        if index >= 0:
            out_vertices[index] = vertices[t]


@wp.kernel
def degree3_provenance_maps(
    n_vertices: wp.int32,
    slot_sources: wp.array[wp.int32],
    kept_inclusive: wp.array[wp.int32],
    referenced_inclusive: wp.array[wp.int32],
    n_kept: wp.int32,
    out_vertex_index: wp.array[wp.int32],
    out_face_index: wp.array[wp.int32],
) -> None:
    # ``remove_degree3_vertices``' provenance, over the rows ``compact_kept_faces_and_vertices``
    # writes: each output face's input face, each output vertex's input vertex.
    t = wp.int32(wp.tid())
    if t < kept_inclusive.shape[0]:
        row = kept_row(kept_inclusive, t)
        if row >= 0:
            out_face_index[row] = slot_sources[t]
    if t < n_vertices:
        index = referenced_row(referenced_inclusive, n_kept, t)
        if index >= 0:
            out_vertex_index[index] = t


@wp.func
def rim_notch_closable(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    h: wp.int32,
    outgoing: wp.int32,
    min_normal_dot: wp.float32,
    max_aspect_ratio: wp.float32,
) -> wp.bool:
    # A notch that can be closed by one triangle, indexed by the boundary halfedge *entering* it.
    # That halfedge runs ``previous -> v`` and its successor runs ``v -> following``, with the
    # surface on their left, so a face attached outside the rim must carry the halfedges
    # ``v -> previous`` and ``following -> v`` -- which is the triangle ``(following, v,
    # previous)``, and that winding is what makes the result consistently oriented rather than
    # merely watertight.
    #
    # Two gates, both from the caller: the new triangle's normal must agree with the two rim faces
    # it will border -- which are the two halfedges' own faces, so no lookup can pair it with the
    # wrong one -- and its aspect ratio must be finite enough to be worth adding.
    if outgoing < 0:
        return False
    previous = faces[h]
    v = halfedge_destination(faces, h)
    following = halfedge_destination(faces, outgoing)
    if previous == following:
        return False  # a two-edge rim loop spans no notch
    normal = triangle_normal(vertices[following], vertices[v], vertices[previous])
    if wp.length(normal) == 0.0:
        return False
    # The two rim faces' normals are formed here, from the only faces read, rather than taken from
    # a per-face normal buffer filled for the whole mesh.
    entering_normal, _ = face_normals_and_area(vertices, faces, h // 3)
    if wp.dot(normal, entering_normal) < min_normal_dot:
        return False
    outgoing_normal, _ = face_normals_and_area(vertices, faces, outgoing // 3)
    if wp.dot(normal, outgoing_normal) < min_normal_dot:
        return False
    ratio = triangle_aspect_ratio(vertices[following], vertices[v], vertices[previous])
    return not (ratio > max_aspect_ratio)


@wp.kernel
def collect_rim_links_and_candidates(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    min_normal_dot: wp.float32,
    max_aspect_ratio: wp.float32,
    out_rim_next: wp.array[wp.int32],
    out_rim_prev: wp.array[wp.int32],
    out_candidate: wp.array[wp.bool],
) -> None:
    # The rim as a linked list over *halfedges*, from those that have no twin.
    #
    # Keyed by halfedge rather than by vertex deliberately. Edge-manifoldness -- the caller's only
    # validation -- does not make the rim a set of simple loops through the vertices: at a bowtie
    # vertex two rim loops pass through one point, so a per-vertex ``next`` / ``prev`` / ``face``
    # triple has two writers and no answer, and the three slots could be won by different halfedges
    # so that the fold-over normal gate tested a face not bordering the candidate triangle at all
    # (measured: the two devices disagreed on one five-vertex bowtie). Per halfedge each slot has
    # exactly one writer, both rim loops keep their own links, and the bordering faces are read off
    # the halfedges themselves rather than from a third table.
    #
    # The notch test (``rim_notch_closable``) rides in this same pass. It reads ``rim_next`` only
    # at its own halfedge, which this thread has just computed and still holds in ``following`` --
    # so run apart it cost a launch and a full round trip of the link table through global memory to
    # recover a successor that never had to leave a register. ``out_rim_prev`` is still scattered
    # for the emit pass that follows, which genuinely does need every link written.
    #
    # Output byte-identical, and the wall clock is **flat** within run-to-run noise: a pass is a
    # halfedge-twin build plus a handful of launches around one readback, so the host was already
    # waiting on the device. What this buys is a launch and a round trip of the link table, not a
    # measurable speed-up -- worth having, not worth quoting.
    #
    # Every halfedge writes its candidate flag, so ``out_candidate`` arrives unfilled.
    h = wp.int32(wp.tid())
    if twins[h] >= 0:
        out_candidate[h] = False
        return
    following = next_boundary_halfedge(faces, twins, h)
    out_rim_next[h] = following
    if following >= 0:
        out_rim_prev[following] = h
    out_candidate[h] = rim_notch_closable(
        vertices, faces, h, following, min_normal_dot, max_aspect_ratio
    )


@wp.func
def closes_notch(
    rim_next: wp.array[wp.int32],
    rim_prev: wp.array[wp.int32],
    candidate: wp.array[wp.bool],
    h: wp.int32,
) -> wp.bool:
    # Whether this pass closes the notch ``h`` enters: only where neither rim neighbour with a lower
    # index also qualifies -- two adjacent notches share a rim edge, so filling both in one pass
    # would attach two faces to it. Lowest halfedge index wins, which makes the choice
    # deterministic.
    #
    # ``rim_next[h]`` is read unguarded because ``candidate[h]`` is set only where it is a real
    # halfedge; ``rim_prev[h]`` is guarded because a fan that failed to close leaves it unwritten.
    if not candidate[h]:
        return False
    outgoing = rim_next[h]
    incoming = rim_prev[h]
    if candidate[outgoing] and outgoing < h:
        return False
    return not (incoming >= 0 and candidate[incoming] and incoming < h)


@wp.func
def write_notch_face(
    faces: wp.array[wp.int32],
    rim_next: wp.array[wp.int32],
    h: wp.int32,
    slot: wp.int32,
    new_faces: wp.array2d[wp.int32],
) -> None:
    # The triangle closing the notch ``h`` enters, wound as ``rim_notch_closable`` says.
    new_faces[slot, 0] = halfedge_destination(faces, rim_next[h])
    new_faces[slot, 1] = halfedge_destination(faces, h)
    new_faces[slot, 2] = faces[h]


@wp.kernel
def emit_straighten_faces(
    faces: wp.array[wp.int32],
    rim_next: wp.array[wp.int32],
    rim_prev: wp.array[wp.int32],
    candidate: wp.array[wp.bool],
    cursor: wp.array[wp.int32],
    out_new_faces: wp.array2d[wp.int32],
) -> None:
    # One new face per notch this pass closes, in arrival order. A later pass decides between two
    # notches by index, so that order can change which ones it closes too;
    # ``emit_ranked_straighten_faces`` is the deterministic setting's.
    h = wp.int32(wp.tid())
    if closes_notch(rim_next, rim_prev, candidate, h):
        write_notch_face(faces, rim_next, h, wp.atomic_add(cursor, 0, 1), out_new_faces)


@wp.kernel
def flag_closed_notches(
    rim_next: wp.array[wp.int32],
    rim_prev: wp.array[wp.int32],
    candidate: wp.array[wp.bool],
    cursor: wp.array[wp.int32],
    out_flags: wp.array[wp.int32],
) -> None:
    # One for each notch this pass closes, zero for the rest, and their count in ``cursor``: scanned
    # in place, the row ``emit_ranked_straighten_faces`` writes.
    h = wp.int32(wp.tid())
    closes = wp.where(closes_notch(rim_next, rim_prev, candidate, h), 1, 0)
    out_flags[h] = closes
    if closes != 0:
        wp.atomic_add(cursor, 0, 1)


@wp.kernel
def emit_ranked_straighten_faces(
    faces: wp.array[wp.int32],
    rim_next: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_new_faces: wp.array2d[wp.int32],
) -> None:
    # ``emit_straighten_faces`` in halfedge order, from the inclusive scan ``ranks`` of
    # ``flag_closed_notches``.
    h = wp.int32(wp.tid())
    slot, closes = scanned_count(ranks, h)
    if closes != 0:
        write_notch_face(faces, rim_next, h, slot, out_new_faces)


@wp.kernel
def select_and_flatten_degree3(
    positions: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    candidate: wp.array[wp.bool],
    out_candidate: wp.array[wp.bool],
    out_positions: wp.array[wp.vec3],
) -> None:
    # Move each selected vertex to the centroid of its three neighbours -- which lies in their
    # plane, so the little tetrahedral bump flattens into it.
    #
    # ``selected`` is an *independent* set of interior valence-3 vertices, and the independence is
    # what makes the centroid the answer rather than an approximation of it: two such vertices can
    # be neighbours (a tetrahedron is four of them, each adjacent to the other three), and moving
    # both at once puts neither in the other's *new* plane. Doing it anyway maps the regular
    # tetrahedron to a mirrored fraction of itself -- every normal flipped and the signed volume
    # negated -- which is why this selects an independent set first rather than moving every
    # candidate.
    #
    # The divisor is a literal 3 because ``selected`` implies interior valence 3; the ring walk is
    # over ``ring_offsets`` all the same, so a stale mask cannot make it read past the ring.
    # The selection, the move it implies and the next pass's candidates, in one pass. They are the
    # same thread's decision about the same vertex, so running them apart cost a launch and a full
    # round trip of a selection mask through global memory to tell the next kernel what this one
    # had just decided. The remaining candidates go to a second buffer (``out_candidate``, the
    # caller ping-pongs the two) because ``wins_degree3_conflict`` reads ``candidate`` at the
    # neighbours. No selection count here: this caller's loop reads the remaining candidates
    # instead, and the positions are written for *every* vertex because the caller ping-pongs two
    # buffers and an unwritten slot would hold an iteration-old value.
    #
    # Measured 1.12x on ``flatten_degree3_vertices`` at 3 413 flattened vertices, byte-identical.
    # The ring walk is done twice in the taken branch -- once to decide, once to average -- and
    # that is still cheaper than writing the mask out and reading it back.
    vertex = wp.int32(wp.tid())
    if not wins_degree3_conflict(faces, ring_offsets, ring_halfedges, candidate, vertex):
        out_candidate[vertex] = candidate[vertex]
        out_positions[vertex] = positions[vertex]
        return
    out_candidate[vertex] = False
    total = wp.vec3()
    for slot in range(ring_offsets[vertex], ring_offsets[vertex + 1]):
        total += positions[halfedge_destination(faces, ring_halfedges[slot])]
    out_positions[vertex] = total / wp.float32(3.0)


@wp.kernel
def sever_barrier_twins(
    faces: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    barrier_keys: wp.array[wp.uint64],
    out_mates: wp.array[wp.int32],
    out_barrier: wp.array[wp.bool],
) -> None:
    # The halfedge twins with every pair across a barrier edge severed, as mate codes a face
    # labelling (``adjacency.face_connected_component_labels``) reads: a pair is hooked by its
    # lower halfedge, and by the upper one only when the lower names it back, so the lower one
    # writing ``-1`` cuts the pair, and every other halfedge keeps its twin. No pair table is
    # written and nothing is compacted. A pair is across a barrier when its edge's
    # ``array.pack_edge_key`` at ``INDEX_RADIX_PAIR`` is in the sorted ``barrier_keys`` -- a few
    # hundred loop edges, searched here rather than hashed and matched in a pass of their own. The
    # mask beside the mates lets the caller find the faces across each barrier edge (halfedge ``h``
    # and its twin).
    h = wp.int32(wp.tid())
    t = twins[h]
    cut = False
    if t > h:
        key = pack_edge_key(faces[h], faces[halfedge_next(h)], wp.uint64(INDEX_RADIX_PAIR))
        cut = binary_search_sorted_contains(barrier_keys, key)
    out_mates[h] = wp.where(cut, wp.int32(-1), t)
    out_barrier[h] = cut


# ``remove_tunnels``' complete search: the shortest non-separating loop through each root.
#
# A loop is non-separating exactly when its mod-2 homology class is non-zero, and that class is
# read off a **cocycle**: an integer per edge whose sum around every face is even, so it sums to
# the same parity around any two homologous loops. For a simple loop ``b`` of a consistently wound
# surface, marking every edge that leaves ``b`` to its left (an edge whose both ends leave ``b`` to
# the left counted twice) is one: a face meets ``b``'s left side in two such edges or none. Its sum
# around a loop ``g`` is the parity of ``g`` crossing ``b``, and the crossing parities with a basis
# of loops determine ``g``'s class, since the intersection form of a closed orientable surface is
# non-degenerate. So every basis loop ``i`` adds its own 64-bit word (``splitmix64`` of ``i + 1``)
# to the edges it marks, xor being addition mod 2, and a loop's class is non-zero exactly when the
# xor of its edges' words is (but for a 2**-64 chance per class that a non-empty set of words xors
# to zero, which can only hide a loop, never present a separating one as non-separating).

# ``splitmix64``'s increment: distinct well-mixed words for consecutive loop indices.
_LOOP_WORD_INCREMENT = wp.uint64(0x9E3779B97F4A7C15)


@wp.func
def ring_slot_toward(
    faces: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    start: wp.int32,
    end: wp.int32,
    target: wp.int32,
) -> wp.int32:
    """Ring slot in ``[start, end)`` of the halfedge ending at ``target``, or ``-1``."""
    for slot in range(start, end):
        if halfedge_destination(faces, ring_halfedges[slot]) == target:
            return slot
    return wp.int32(-1)


@wp.kernel
def tunnel_loop_cocycle(
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    twins: wp.array[wp.int32],
    loops: wp.array[wp.int32],
    loop_offsets: wp.array[wp.int32],
    out_cocycle: wp.array[wp.uint64],
) -> None:
    # One thread per loop position ``u``, with loop neighbours ``p`` before and ``n`` after: the
    # halfedges counter-clockwise strictly between ``u -> n`` and ``u -> p`` leave the loop to its
    # left, and each takes the loop's word on both of its halfedges, so a traversal reads the
    # edge's whole class from whichever end it starts. ``out_cocycle`` is zeroed by the caller;
    # loops are simple and at least three long, as the homology generators are.
    j = wp.int32(wp.tid())
    i = offset_owner(loop_offsets, j)
    start = loop_offsets[i]
    size = loop_offsets[i + 1] - start
    position = j - start
    u = loops[j]
    after = loops[start + (position + 1) % size]
    before = loops[start + (position + size - 1) % size]
    ring_start = ring_offsets[u]
    degree = ring_offsets[u + 1] - ring_start
    toward_after = ring_slot_toward(faces, ring_halfedges, ring_start, ring_start + degree, after)
    toward_before = ring_slot_toward(faces, ring_halfedges, ring_start, ring_start + degree, before)
    if toward_after < 0 or toward_before < 0:
        return
    # Basis loop ``i``'s cocycle word: ``splitmix64`` of ``i + 1``.
    word = splitmix64_finalize(wp.uint64(i + 1) * _LOOP_WORD_INCREMENT)
    slot = ring_start + (toward_after - ring_start + 1) % degree
    while slot != toward_before:
        h = ring_halfedges[slot]
        wp.atomic_xor(out_cocycle, h, word)
        wp.atomic_xor(out_cocycle, twins[h], word)
        slot = ring_start + (slot - ring_start + 1) % degree


@wp.func
def tunnel_slot_find(
    table: wp.array[wp.int32], slot_vertex: wp.array[wp.int32], vertex: wp.int32
) -> wp.int32:
    """Return the root's slot holding ``vertex``, or ``-1``; the table maps vertices to slots."""
    mask = table.shape[0] - 1
    h = hash_slot(vertex, mask)
    stored = table[h]
    while stored >= 0:
        if slot_vertex[stored] == vertex:
            return stored
        h = next_slot(h, mask)
        stored = table[h]
    return wp.int32(-1)


@wp.func
def tunnel_slot_insert(table: wp.array[wp.int32], vertex: wp.int32, slot: wp.int32) -> None:
    """Record ``vertex -> slot``; the vertex must be absent and the table less than full."""
    mask = table.shape[0] - 1
    h = hash_slot(vertex, mask)
    while table[h] >= 0:
        h = next_slot(h, mask)
    table[h] = slot


@wp.func
def tunnel_tree_depth(parent: wp.array[wp.int32], slot: wp.int32) -> wp.int32:
    """Hops from ``slot`` up to the root of its search tree."""
    depth = wp.int32(0)
    while parent[slot] >= 0:
        slot = parent[slot]
        depth += 1
    return depth


@wp.func
def tunnel_write_loop(
    parent: wp.array[wp.int32],
    slot_vertex: wp.array[wp.int32],
    s: wp.int32,
    t: wp.int32,
    out_loop: wp.array[wp.int32],
) -> wp.int32:
    """
    Write the simple cycle that edge ``(s, t)`` closes in the search tree; return its length.

    The loop through the root is the two tree paths and the edge; the stretch both paths share
    from the root to their lowest common ancestor is walked twice and cancels mod 2, so the cycle
    written is the rest -- the ancestor, down to ``s``, across to ``t`` and back up -- in the same
    class and no longer.
    """
    depth_s = tunnel_tree_depth(parent, s)
    depth_t = tunnel_tree_depth(parent, t)
    a = s
    b = t
    for _ in range(depth_t, depth_s):
        a = parent[a]
    for _ in range(depth_s, depth_t):
        b = parent[b]
    while a != b:
        a = parent[a]
        b = parent[b]
    ancestor_depth = tunnel_tree_depth(parent, a)
    side_s = depth_s - ancestor_depth
    side_t = depth_t - ancestor_depth
    out_loop[0] = slot_vertex[a]
    walk = s
    for k in range(side_s, 0, -1):
        out_loop[k] = slot_vertex[walk]
        walk = parent[walk]
    walk = t
    for k in range(side_s + 1, side_s + side_t + 1):
        out_loop[k] = slot_vertex[walk]
        walk = parent[walk]
    return side_s + side_t + 1


@wp.kernel
def shortest_nontrivial_loop_per_root(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    ring_offsets: wp.array[wp.int32],
    ring_halfedges: wp.array[wp.int32],
    cocycle: wp.array[wp.uint64],
    roots: wp.array[wp.int32],
    radius: wp.float32,
    bound: wp.float32,
    table: wp.array2d[wp.int32],
    slot_vertex: wp.array2d[wp.int32],
    slot_dist: wp.array2d[wp.float32],
    slot_parent: wp.array2d[wp.int32],
    slot_class: wp.array2d[wp.uint64],
    heap: wp.array2d[wp.int32],
    heap_position: wp.array2d[wp.int32],
    lanes: wp.int32,
    out_count: wp.array[wp.int32],
) -> None:
    # One thread per root, over its own scratch rows (``table`` pre-filled with ``-1``): Dijkstra
    # over edge lengths, truncated at ``radius``, looking for the shortest loop "tree path, edge,
    # tree path" whose class is non-zero (``tunnel_loop_cocycle``; a tree edge closes nothing and
    # reads zero by construction). Erickson and Whittlesey's argument, which needs no unique
    # shortest paths: walking a shortest non-separating closed walk through the root, the first
    # prefix whose closure by a tree path is non-separating ends on an edge whose tree loop is
    # non-separating and exactly as long. So the minimum over roots on a loop is that loop's
    # length, and a loop of length at most ``bound`` stays within ``bound / 2`` of its root, which
    # is ``radius``.
    #
    # An edge is tested when the later of its two ends settles, both distances then being final.
    # A loop through an end at distance ``d`` is at least ``2 d`` long, so once a loop of length
    # ``best`` is found nothing farther than ``best / 2`` is inserted, and the search stops when
    # the settled distance reaches it: a root near a short loop explores only that far.
    #
    # ``out_count`` is the written cycle's vertex count, ``0`` when no loop is non-separating within
    # ``bound``, and ``-1`` when the ball outgrew the rows, which the caller re-runs wider. The
    # cycle is written over the root's ``heap`` row, which the search no longer reads. ``lanes``
    # threads a root, the first searching (``_launch.walk_lanes``): the searches differ in length,
    # and a warp's roots would wait on the longest.
    r = walk_item(wp.int32(wp.tid()), lanes)
    if r < 0:
        return
    row_table = table[r]
    row_vertex = slot_vertex[r]
    row_dist = slot_dist[r]
    row_parent = slot_parent[r]
    row_class = slot_class[r]
    row_heap = heap[r]
    row_position = heap_position[r]
    capacity = row_vertex.shape[0]

    root = roots[r]
    row_vertex[0] = root
    row_dist[0] = wp.float32(0.0)
    row_parent[0] = wp.int32(-1)
    row_class[0] = wp.uint64(0)
    tunnel_slot_insert(row_table, root, wp.int32(0))
    row_heap[0] = wp.int32(0)
    row_position[0] = wp.int32(0)
    heap_size = wp.int32(1)
    count = wp.int32(1)
    overflow = wp.bool(False)
    best = wp.float32(wp.inf)
    best_s = wp.int32(-1)
    best_t = wp.int32(-1)
    reach_limit = radius
    while heap_size > 0 and not overflow:
        s = indexed_heap_pop(row_heap, row_position, row_dist, heap_size)
        heap_size -= 1
        settled = row_dist[s]
        if wp.float32(2.0) * settled >= best:
            break
        u = row_vertex[s]
        position_u = vertices[u]
        for k in range(ring_offsets[u], ring_offsets[u + 1]):
            h = ring_halfedges[k]
            w = halfedge_destination(faces, h)
            edge = wp.length(vertices[w] - position_u)
            t = tunnel_slot_find(row_table, row_vertex, w)
            if t >= 0 and row_position[t] < 0:
                if (row_class[s] ^ row_class[t] ^ cocycle[h]) != wp.uint64(0):
                    length = settled + edge + row_dist[t]
                    if length <= bound and length < best:
                        best = length
                        best_s = s
                        best_t = t
                        reach_limit = wp.min(radius, wp.float32(0.5) * best)
                continue
            reach = settled + edge
            if reach > reach_limit:
                continue
            if t < 0:
                if count == capacity:
                    overflow = wp.bool(True)
                    break
                t = count
                count += 1
                row_vertex[t] = w
                tunnel_slot_insert(row_table, w, t)
                row_dist[t] = reach
                row_parent[t] = s
                row_class[t] = row_class[s] ^ cocycle[h]
                row_heap[heap_size] = t
                indexed_heap_sift_up(row_heap, row_position, row_dist, heap_size)
                heap_size += 1
            elif reach < row_dist[t]:
                row_dist[t] = reach
                row_parent[t] = s
                row_class[t] = row_class[s] ^ cocycle[h]
                indexed_heap_sift_up(row_heap, row_position, row_dist, row_position[t])
    if overflow:
        out_count[r] = wp.int32(-1)
        return
    if best_s < 0:
        out_count[r] = wp.int32(0)
        return
    out_count[r] = tunnel_write_loop(row_parent, row_vertex, best_s, best_t, row_heap)


@wp.kernel
def pack_root_loops(
    rows: wp.array2d[wp.int32], offsets: wp.array[wp.int32], out_loops: wp.array[wp.int32]
) -> None:
    # Root ``r``'s cycle, the head of its row, into its slice of the packed buffer.
    r = wp.int32(wp.tid())
    start = offsets[r]
    for k in range(offsets[r + 1] - start):
        out_loops[start + k] = rows[r, k]


@wp.kernel
def face_mask_from_vertex_front_flag_unselected(
    faces: wp.array[wp.int32],
    front: wp.array[wp.uint8],
    stamp: wp.int32,
    out_face_mask: wp.array[wp.bool],
    out_state: wp.array[wp.int32],
) -> None:
    # The dilation's closing any-corner lookup: a face is in the grown selection when a corner was
    # reached (``selection.face_touches_front`` against no code). Slot 1 is raised to ``stamp``
    # wherever a face stays unselected, so "the region swallowed the mesh" is that word not
    # reading the pass's stamp (the convention of the detector's word,
    # ``kernels/intersection.mark_overflow_crossings_flag_any``). A flag raised by the faces outside
    # the region rather than a count of the faces inside it: a count would put one atomic per
    # selected face on one address.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    selected = face_touches_front(front, a, b, c, wp.uint8(0))
    out_face_mask[f] = selected
    if not selected:
        out_state[1] = stamp


def _declare_map_kernels() -> None:
    """
    Pre-declare this module's forking ``wp.map`` signatures so each builds one module, not two.

    See ``kernels/array.py::declare_map_signatures`` for why this exists, how the table was derived
    and what forks a ``wp.map`` module; only this module's *own* forking ops belong here (the shared
    builtins are declared there).

    Three ops: ``region_weight``, mapped over ``fix_degeneracies``' grown vertex mask, and
    ``is_interior_degree3``, mapped over ``(ring_offsets[:-1], ring_offsets[1:],
    is_boundary)`` by ``repair.flatten_degree3_vertices``, and ``is_interior_degree3_in_region``,
    the same with the caller's ``region`` mask. The length-1 rows are not speculative -- a ring CSR
    over a one-vertex mesh makes both offset slices length 1, and the broadcast mask is part of the
    cache key, so that call would fork the module on first use.
    """
    dense, single = map_probe, map_probe_single
    declare_map_signatures(
        [
            (region_weight, (dense(wp.bool),), wp.float32),
            (region_weight, (single(wp.bool),), wp.float32),
            (is_interior_degree3, (dense(wp.int32), dense(wp.int32), dense(wp.bool)), wp.bool),
            (is_interior_degree3, (single(wp.int32), single(wp.int32), single(wp.bool)), wp.bool),
            (
                is_interior_degree3_in_region,
                (dense(wp.int32), dense(wp.int32), dense(wp.bool), dense(wp.bool)),
                wp.bool,
            ),
            (
                is_interior_degree3_in_region,
                (single(wp.int32), single(wp.int32), single(wp.bool), single(wp.bool)),
                wp.bool,
            ),
        ]
    )


_declare_map_kernels()
