from typing import Any

import warp as wp

from ordito.kernels import array as kernel_array
from ordito.kernels.array import (
    OverloadTable,
    claim_row_slot,
    declare_lazy_kernels,
    declare_map_signatures,
    device_is_cpu,
    map_probe,
    pack_edge_key,
    pack_triangle_key,
    popcount32,
    sorted_run_end_galloping,
    sorted_run_start,
    tally_csr_entry,
)
from ordito.kernels.reduce import peer_counted_add
from ordito.kernels.triangles import corner_triple

wp.set_module_options({"enable_backward": False})


@wp.kernel
def scatter_first_occurrence(inverse: wp.array[wp.int32], out_first: wp.array[wp.int32]) -> None:
    # Smallest index mapping to each class. ``out_first`` must be pre-filled with a sentinel at
    # least ``inverse.shape[0]``, so a class with no member keeps it.
    i = wp.int32(wp.tid())
    wp.atomic_min(out_first, inverse[i], i)


@wp.func
def sorted_run_of_length(
    sorted_values: wp.array[wp.Int], n: wp.int32, i: wp.int32, length: wp.int32
) -> wp.bool:
    # Does position ``i`` begin a run of *exactly* ``length`` equal values among the first ``n``?
    # ``mark_group_starts`` materializes it as flags; ``remesh.mark_edge_pair_starts`` asks it at
    # ``length == 2``; ``boundary``'s halfedge masks and ``selection``'s region seam read the
    # verdict at a sorted position directly. Each ``and`` short-circuits in kernel scope, so the
    # last test reads ``i + length`` only when it is inside the data.
    if i + length > n:
        return False  # run would extend past the data
    if not sorted_run_start(sorted_values, i):
        return False  # not the start of a run
    if sorted_values[i] != sorted_values[i + length - 1]:
        return False  # run shorter than ``length``
    if i + length < n and sorted_values[i] == sorted_values[i + length]:
        return False  # run longer than ``length``
    return True


@wp.kernel
def mark_group_starts(
    sorted_values: wp.array[wp.Int], n: wp.int32, length: wp.int32, out_flags: wp.array[wp.int32]
) -> None:
    # Flag (``1``) positions that start a run of exactly ``length`` equal values in the sorted
    # buffer (which may be over-allocated radix-sort scratch; only the first ``n`` entries are
    # data). ``int32`` rather than ``wp.bool`` because the flags go straight into
    # ``wp.utils.array_scan``, which has no bool overload -- the same reason
    # ``remesh.mark_edge_pair_starts``, this rule specialised to ``length == 2``, emits ``int32``.
    tid = wp.int32(wp.tid())
    is_start = sorted_run_of_length(sorted_values, n, tid, length)
    out_flags[tid] = wp.where(is_start, wp.int32(1), wp.int32(0))


@wp.kernel
def emit_groups(
    inclusive: wp.array[wp.int32], indices: wp.array[wp.int32], out_groups: wp.array2d[wp.int32]
) -> None:
    # Launched over the ``n`` sorted positions with ``inclusive`` the in-place inclusive scan of
    # ``mark_group_starts``' flags: a position starts a group exactly where the scan steps, and the
    # exclusive offset is the group's row. Reading the flag back off the scan is what lets one
    # launch do the compaction and the emit together, instead of a ``flatnonzero`` of the starts
    # followed by a launch over them.
    i = wp.int32(wp.tid())
    g, count = kernel_array.scanned_count(inclusive, i)
    if count == 0:
        return
    for j in range(out_groups.shape[1]):
        out_groups[g, j] = indices[i + j]


# Integers that fill their range, labels and indices, are grouped with no sort: a count for every
# value of the range, a bit for each value kept and its rank among them (``rank_kept_values``), and
# each item finds its group there. A value's slot is ``value - lowest``, in ``[0, 2**31)``.
VALUES_PER_WORD = 32


@wp.func
def value_slot(value: wp.Int, lowest: wp.int32) -> wp.int32:
    return wp.int32(value) - lowest


@wp.func
def kept_rank(words: wp.array[wp.uint32], counted: wp.array[wp.int32], slot: wp.int32) -> wp.int32:
    # The rank of a kept slot among them, ``counted`` holding how many there are to each word's end.
    w = slot // VALUES_PER_WORD
    return counted[w] - popcount32(words[w] >> wp.uint32(slot % VALUES_PER_WORD))


@wp.kernel
def count_values(
    values: wp.array[wp.Int], lowest: wp.int32, out_counts: wp.array[wp.int32]
) -> None:
    peer_counted_add(out_counts, value_slot(values[wp.int32(wp.tid())], lowest))


@wp.kernel
def rank_kept_values(
    counts: wp.array[wp.int32],
    length: wp.int32,
    out_words: wp.array[wp.uint32],
    out_counted: wp.array[wp.int32],
) -> None:
    # dim == words: the slots counted ``length`` times, or at all for ``0``, a bit each, and how
    # many a word holds, for the caller to scan inclusively.
    w = wp.int32(wp.tid())
    word = wp.uint32(0)
    for bit in range(VALUES_PER_WORD):
        slot = w * VALUES_PER_WORD + bit
        if slot < counts.shape[0]:
            count = counts[slot]
            if count > 0 and (length == 0 or count == length):
                word = word | (wp.uint32(1) << wp.uint32(bit))
    out_words[w] = word
    out_counted[w] = popcount32(word)


@wp.kernel
def emit_kept_values(
    words: wp.array[wp.uint32],
    counted: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    lowest: wp.int32,
    out_values: wp.array[wp.Int],
    out_counts: wp.array[wp.int32],
) -> None:
    # dim == words: the kept values, ascending, and their counts where asked for.
    w = wp.int32(wp.tid())
    word = words[w]
    row = counted[w] - popcount32(word)
    for bit in range(VALUES_PER_WORD):
        if (word >> wp.uint32(bit)) & wp.uint32(1) != wp.uint32(0):
            slot = w * VALUES_PER_WORD + bit
            out_values[row] = out_values.dtype(slot + lowest)
            if out_counts:
                out_counts[row] = counts[slot]
            row += 1


@wp.kernel
def kept_value_ranks(
    values: wp.array[wp.Int],
    lowest: wp.int32,
    words: wp.array[wp.uint32],
    counted: wp.array[wp.int32],
    out_inverse: wp.array[wp.int32],
) -> None:
    i = wp.int32(wp.tid())
    out_inverse[i] = kept_rank(words, counted, value_slot(values[i], lowest))


@wp.kernel
def scatter_group_members(
    values: wp.array[wp.Int],
    lowest: wp.int32,
    words: wp.array[wp.uint32],
    counted: wp.array[wp.int32],
    counts: wp.array[wp.int32],
    out_groups: wp.array2d[wp.int32],
) -> None:
    # Every item of a kept value into its group's row, in arrival order, ``counts`` counting down.
    i = wp.int32(wp.tid())
    slot = value_slot(values[i], lowest)
    w = slot // VALUES_PER_WORD
    if (words[w] >> wp.uint32(slot % VALUES_PER_WORD)) & wp.uint32(1) != wp.uint32(0):
        left = wp.atomic_sub(counts, slot, 1)
        out_groups[kept_rank(words, counted, slot), out_groups.shape[1] - left] = i


@wp.kernel
def order_group_members(groups: wp.array2d[wp.int32]) -> None:
    # Each row ascending, an insertion in place: rows of a few.
    g = wp.int32(wp.tid())
    for k in range(1, groups.shape[1]):
        member = groups[g, k]
        j = k - 1
        while j >= 0 and groups[g, j] > member:
            groups[g, j + 1] = groups[g, j]
            j -= 1
        groups[g, j + 1] = member


# Pairs of integers are grouped by rows the same way (``_common.csr_by_rows``): each an entry of
# the row its second names (the major one of the packed key), its first the column and its own index
# the value, so that an ordered row holds the pairs equal to one another side by side, ascending.


@wp.kernel
def count_pairs_by_row(
    pairs: wp.array2d[wp.int32],
    n_rows: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_findings: wp.array[wp.int32],
) -> None:
    # A pair whose second is out of range, which the caller vouched there is none of, is dropped.
    i = wp.int32(wp.tid())
    row = pairs[i, 1]
    if row >= 0 and row < n_rows:
        next_row = pairs[wp.min(i + 1, pairs.shape[0] - 1), 1]
        tally_csr_entry(row, next_row, i, n_rows, out_offsets, out_findings)


@wp.kernel
def scatter_pairs_by_row(
    pairs: wp.array2d[wp.int32],
    n_rows: wp.int32,
    out_offsets: wp.array[wp.int32],
    out_firsts: wp.array[wp.int32],
    out_members: wp.array[wp.int32],
) -> None:
    i = wp.int32(wp.tid())
    row = pairs[i, 1]
    if row >= 0 and row < n_rows:
        slot = claim_row_slot(out_offsets, row)
        out_firsts[slot] = pairs[i, 0]
        out_members[slot] = i


@wp.kernel
def count_row_groups(
    offsets: wp.array[wp.int32],
    firsts: wp.array[wp.int32],
    length: wp.int32,
    out_counts: wp.array[wp.int32],
) -> None:
    # dim == rows: the runs of exactly ``length`` equal firsts in each ordered row.
    r = wp.int32(wp.tid())
    run = wp.int32(0)
    groups = wp.int32(0)
    end = offsets[r + 1]
    for e in range(offsets[r], end):
        run += 1
        if e + 1 == end or firsts[wp.min(e + 1, end - 1)] != firsts[e]:
            if run == length:
                groups += 1
            run = 0
    out_counts[r] = groups


@wp.kernel
def emit_row_groups(
    offsets: wp.array[wp.int32],
    firsts: wp.array[wp.int32],
    members: wp.array[wp.int32],
    inclusive: wp.array[wp.int32],
    out_groups: wp.array2d[wp.int32],
) -> None:
    # dim == rows: the same runs, each into its row of the output.
    r = wp.int32(wp.tid())
    g = wp.int32(0)
    if r > 0:
        g = inclusive[r - 1]
    if g == inclusive[r]:
        return
    length = out_groups.shape[1]
    run = wp.int32(0)
    end = offsets[r + 1]
    for e in range(offsets[r], end):
        run += 1
        if e + 1 == end or firsts[wp.min(e + 1, end - 1)] != firsts[e]:
            if run == length:
                for j in range(length):
                    out_groups[g, j] = members[e - length + 1 + j]
                g += 1
            run = 0


HASH_MULT_U64 = wp.uint64(11400714819323198485)  # 0x9e3779b97f4a7c15

# Folds the multiplicative hash's high half onto its low half; see ``hash_slot``.
HASH_FOLD_SHIFT = wp.uint64(32)

VEC3_PACK_PRECISION = wp.uint64(64 // 3)
VEC3_PACK_SHIFT = wp.uint32(11)


# ---------------------------------------------------------------------------
# Shared hash helpers
# All hash kernels receive `mask: wp.int32` = capacity - 1 rather than capacity
# itself.  For capacity <= 2^31, mask = capacity - 1 <= INT32_MAX, which is always
# a valid non-negative int32.  Slot indices h = hash(...) & mask satisfy
# h <= mask <= INT32_MAX, so h is also safely non-negative as int32.
# ---------------------------------------------------------------------------


def hash_table_mask(n: int) -> int:
    """
    Return the slot mask of an open-addressing table for ``n`` keys, at least 8 slots.

    At least twice ``n`` slots, a power of two, so a table of distinct keys is at most half full.
    Host-side sizing shared by every table the hash functions below address.
    """
    return (1 << max(3, (n - 1).bit_length() + 1)) - 1


@wp.func
def hash_slot(key: wp.Int, mask: wp.int32) -> wp.int32:
    """Fibonacci hash; mask = capacity-1, capacity must be power-of-2."""
    # wp.cast is same-size only; use constructors for cross-size conversion.
    h = wp.uint64(wp.int64(key)) * HASH_MULT_U64
    # Fold the product's high half down before masking, or this is not the Fibonacci hash named
    # above. ``mask`` keeps the *low* bits, and the low bits of a multiplicative hash depend on
    # nothing but the key's low bits -- the multiplier is odd, so ``key * M mod 2^p`` is a
    # bijection of ``key mod 2^p`` and every higher bit of the key is discarded. Any key family
    # holding its entropy above bit ``p`` then collapses onto a handful of probe chains: on an
    # axis-aligned grid, whose ``pack_vec3`` keys carry the x bucket in the low bits and y/z above
    # them, that is thousands of probes per insert against the fold's ~1.5, and an order of
    # magnitude end to end on ``unique_rows``. A *random* cloud is flat either way, which is the
    # point: the fold costs nothing and only the structured key families were paying.
    #
    # Probe count only -- no caller depends on the mapping: ``hashed_occurrence_counts`` leaves its
    # slots' order unspecified, ``bfs_visited_insert`` uses the table as a set, and ``remesh``'s
    # claim locks re-read the slot they wrote. A hash that mixes the high bits cannot also be a
    # bijection on the low ones, so this gives up the old form's accidental collision-free behaviour
    # on *dense consecutive* keys to stop degrading on every other family -- and that advantage was
    # already gone once the ids were merely strided.
    h = h ^ (h >> HASH_FOLD_SHIFT)
    return wp.int32(h & wp.uint64(mask))


@wp.func
def hash_slot_words3(high: wp.int32, low: wp.int32, spread: wp.int32, mask: wp.int32) -> wp.int32:
    """Home slot of a three-word key: ``high`` and ``low`` side by side, xor ``spread`` spread."""
    # The mixing every open-addressing table of *indices* keyed on three 32-bit words shares
    # (``points.position_hash_slot`` over a position's bits, ``voxels.cell_hash_slot`` over a
    # cell, ``remesh.cluster_mark_faces`` over a sorted cluster triple): two words side by side in
    # one 64-bit word, xor'ed with the third spread by the Fibonacci multiplier, then
    # ``hash_slot``'s fold. Any mixing works -- every caller resolves a collision by comparing the
    # stored entry's key, never trusting the slot -- so this only has to spread the probes,
    # including over an axis-aligned lattice.
    x = wp.uint64(wp.uint32(high))
    y = wp.uint64(wp.uint32(low))
    z = wp.uint64(wp.uint32(spread))
    return hash_slot(wp.int64(((x << wp.uint64(32)) | y) ^ (z * HASH_MULT_U64)), mask)


@wp.func
def next_slot(h: wp.int32, mask: wp.int32) -> wp.int32:
    """Linear-probe to the next slot, wrapping with the power-of-2 mask."""
    return wp.cast((wp.cast(h, wp.uint32) + wp.uint32(1)) & wp.cast(mask, wp.uint32), wp.int32)


@wp.func
def empty_key(key: wp.Int) -> wp.Int:
    """Typed zero matching ``key`` (for empty-slot sentinel and comparisons)."""
    return key - key


@wp.func
def encode_key(key: wp.Int) -> wp.Int:
    """Map keys to table slots; 0 is reserved as the empty sentinel."""
    return -~key


@wp.func
def decode_key(stored: wp.Int) -> wp.Int:
    zero = stored - stored
    return stored + (~zero)


# Probes an edge key takes among its lower vertex's slots before ``edge_key_slot`` sends it to its
# higher vertex's, and then to a hashed home: enough for a vertex's edges on a manifold (about
# three an end), and a hub's other edges leave its neighbourhood rather than queue behind one
# another.
EDGE_KEY_LOCAL_PROBES = 8
# Slots a vertex owns at most in an edge-key table.
EDGE_KEY_SLOTS_PER_VERTEX = 8
# Radix an edge-key table packs against when the caller knows no vertex count: every ``int32``
# index fits, and the stored key stays below ``2**62``, leaving ``EDGE_KEY_ARRIVAL``'s two bits.
EDGE_KEY_RADIX_UNBOUNDED = 1 << 31
# One arrival in the two top bits of a stored edge key (``edge_arrival``).
EDGE_KEY_ARRIVAL = wp.uint64(1 << 62)
EDGE_KEY_BITS = wp.uint64((1 << 62) - 1)
# The grouped form of the set (``grouped_edge_arrival``), told by this in place of the slots a
# vertex: a vertex owns one 16-byte group of four 32-bit slots, an edge's being its higher end plus
# one under two bits of arrivals, and an edge its lower end's group has no room for goes to a
# hashed run of 64-bit keys after them, over at most so many probes.
EDGE_KEY_GROUPED = -1
EDGE_KEY_GROUP_ARRIVAL = wp.uint32(1 << 30)
EDGE_KEY_GROUP_BITS = wp.uint32((1 << 30) - 1)
EDGE_KEY_SPILL_PROBES = 64


def edge_key_table_shape(n_faces: int, n_vertices: int | None) -> tuple[int, int, int]:
    """
    ``(slots a vertex, capacity, global mask)`` of an ``edge_key_slot`` table.

    The fewest powers of two of slots a vertex, up to ``EDGE_KEY_SLOTS_PER_VERTEX``, that cover
    ``4 * n_faces``, and at least that many slots in all, so the ``3 * n_faces`` keys a face buffer
    can hold fill at most three quarters of the table and every probe ends. With no vertex count
    no vertex owns slots (``0``) and every key starts at its hashed home. The global mask is the
    largest power of two less one below the capacity, for the hashed homes. A host helper beside
    its kernel helpers because every table this way is sized by it.
    """
    if n_vertices is None:
        capacity = 4 * n_faces
        return 0, capacity, (1 << (capacity.bit_length() - 1)) - 1
    per = 1
    while per < EDGE_KEY_SLOTS_PER_VERTEX and per * n_vertices < 4 * n_faces:
        per *= 2
    capacity = max(per * n_vertices, 4 * n_faces)
    return per, capacity, (1 << (capacity.bit_length() - 1)) - 1


def edge_key_group_shape(n_faces: int, n_vertices: int) -> tuple[int, int, int]:
    """
    ``edge_key_table_shape`` of the grouped form: ``n_vertices`` groups, the spill and a flag slot.

    The global mask is the spill's: a power of two of slots, at least a face in two, which a
    manifold mesh's spilled edges fill to a third even with its vertices in no order.
    """
    spill = 1 << max(n_faces // 2 - 1, 1).bit_length()
    return EDGE_KEY_GROUPED, 2 * n_vertices + spill + 1, spill - 1


@wp.func
def edge_key_home(
    owner: wp.int32,
    other: wp.int32,
    per: wp.int32,
    capacity: wp.int32,
    stored: wp.uint64,
    global_mask: wp.int32,
) -> wp.int32:
    # An edge key's home among ``owner``'s ``per`` slots, offset by a hash of the ``other`` end;
    # the hashed home when the table has no slots a vertex or ``owner`` lies outside them.
    h = owner * per + hash_slot(wp.int64(other), wp.max(per - 1, 0))
    if per == 0 or h < 0 or h >= capacity:
        h = hash_slot(wp.int64(stored), global_mask)
    return h


@wp.func
def edge_key_slot(
    table: wp.array[wp.uint64],
    i: wp.int32,
    j: wp.int32,
    base: wp.uint64,
    per: wp.int32,
    global_mask: wp.int32,
    claim: wp.uint64,
) -> tuple[wp.int32, wp.int32]:
    # ``(slot, claimed)`` of the undirected edge ``(i, j)`` in a zeroed open-addressing set: its
    # key (``pack_edge_key``, stored plus one so 0 is the empty slot, ``claim`` or'ed into the top
    # bits by the call that claims the slot) and 1 for that call, else 0. Homed among the ``per``
    # slots of its lower vertex (``edge_key_table_shape``), so faces in index order touch
    # neighbouring slots and the table stays in cache where a hashed home made every insert a
    # random DRAM atomic (lucy: 5.5 ms against the radix sort's 12.1, where a Fibonacci home tied
    # it); after ``EDGE_KEY_LOCAL_PROBES`` taken slots the probe moves to the higher vertex's
    # slots, so a hub's spokes sit beside their rim vertices, and after as many again to a
    # Fibonacci home (``hash_slot``). Linear probes, wrapping at the end of the table; a
    # duplicate always walks the same sequence, so it finds the stored key before any empty slot,
    # and the last run, from the hashed home, may take ``capacity`` probes: it visits every slot.
    # An index the table was not sized for (below zero or past the vertex count), or a table with
    # no slots a vertex, takes the hashed home at once, so no probe leaves the table.
    stored = pack_edge_key(i, j, base) + wp.uint64(1)
    capacity = table.shape[0]
    lo = wp.min(i, j)
    hi = wp.max(i, j)
    h = edge_key_home(lo, hi, per, capacity, stored, global_mask)
    for probe in range(capacity + 2 * EDGE_KEY_LOCAL_PROBES):
        current = table[h]
        if current & EDGE_KEY_BITS == stored:
            return h, 0
        if current == wp.uint64(0):
            previous = wp.atomic_cas(table, h, wp.uint64(0), stored | claim)
            if previous == wp.uint64(0):
                return h, 1
            if previous & EDGE_KEY_BITS == stored:
                return h, 0
        if probe + 1 == EDGE_KEY_LOCAL_PROBES:
            h = edge_key_home(hi, lo, per, capacity, stored, global_mask)
        elif probe + 1 == 2 * EDGE_KEY_LOCAL_PROBES:
            h = hash_slot(wp.int64(stored), global_mask)
        else:
            h = wp.where(h + 1 == capacity, 0, h + 1)
    return h, 0


@wp.func
def grouped_edge_arrival(
    table: wp.array[wp.uint64],
    i: wp.int32,
    j: wp.int32,
    n_vertices: wp.uint64,
    spill_mask: wp.int32,
    counted: wp.bool,
) -> wp.int32:
    # ``edge_arrival`` in the grouped form (``edge_key_group_shape``), for ``n_vertices`` below
    # ``2**30``. A group is read in one load and only ever fills, so an edge that found it full goes
    # to the spill at every arrival, and a slot read empty too early is settled by its claim. An
    # edge with no room in the spill either raises the table's last slot: the pass is void. On
    # ``lucy`` a third of the 64-bit form's time, whose slots are 900 MB there against 360; within
    # the cache the two are at par.
    lo = wp.min(i, j)
    hi = wp.max(i, j)
    n = wp.int32(n_vertices)
    if lo >= 0 and hi < n:
        slots = wp.array(ptr=table.ptr, shape=(4 * n,), dtype=wp.uint32)
        groups = wp.array(ptr=table.ptr, shape=(n,), dtype=wp.vec4ui)
        word = wp.uint32(hi + 1)
        group = groups[lo]
        for c in range(4):
            current = group[c]
            if current == wp.uint32(0):
                claim = wp.where(counted, word | EDGE_KEY_GROUP_ARRIVAL, word)
                current = wp.atomic_cas(slots, 4 * lo + c, wp.uint32(0), claim)
                if current == wp.uint32(0):
                    return 0
            if current & EDGE_KEY_GROUP_BITS == word:
                if not counted:
                    return 1
                before = wp.atomic_add(slots, 4 * lo + c, EDGE_KEY_GROUP_ARRIVAL)
                return wp.int32(before >> wp.uint32(30))
    stored = pack_edge_key(i, j, n_vertices) + wp.uint64(1)
    h = hash_slot(wp.int64(stored), spill_mask)
    for _ in range(EDGE_KEY_SPILL_PROBES):
        slot = 2 * n + h
        key = table[slot]
        if key == wp.uint64(0):
            key_claim = wp.where(counted, stored | EDGE_KEY_ARRIVAL, stored)
            key = wp.atomic_cas(table, slot, wp.uint64(0), key_claim)
            if key == wp.uint64(0):
                return 0
        if key & EDGE_KEY_BITS == stored:
            if not counted:
                return 1
            arrivals = wp.atomic_add(table, slot, EDGE_KEY_ARRIVAL)
            return wp.int32(arrivals >> wp.uint64(62))
        h = (h + 1) & spill_mask
    table[table.shape[0] - 1] = wp.uint64(1)
    return 1


@wp.func
def edge_arrival(
    table: wp.array[wp.uint64],
    i: wp.int32,
    j: wp.int32,
    base: wp.uint64,
    per: wp.int32,
    global_mask: wp.int32,
    counted: wp.bool,
) -> wp.int32:
    # 0 for the call that puts the undirected edge ``(i, j)`` into the zeroed set of either form
    # (``_common.edge_set_pass``) and more for the later ones: 1 and, ``counted``, the arrivals
    # before this one in two bits (1, 2, 3 and then 0 again, the bits wrapping), so that a third
    # arrival -- a third face on the edge -- reads 2 whatever follows it. No count table beside the
    # keys and no pass over the slots. Only a CUDA device's sets are grouped.
    if device_is_cpu() == 0 and per == EDGE_KEY_GROUPED:
        return grouped_edge_arrival(table, i, j, base, global_mask, counted)
    claim = wp.where(counted, EDGE_KEY_ARRIVAL, wp.uint64(0))
    slot, claimed = edge_key_slot(table, i, j, base, per, global_mask, claim)
    if claimed != 0:
        return 0
    if not counted:
        return 1
    return wp.int32(wp.atomic_add(table, slot, EDGE_KEY_ARRIVAL) >> wp.uint64(62))


@wp.func
def face_edge_arrivals(
    table: wp.array[wp.uint64],
    i0: wp.int32,
    i1: wp.int32,
    i2: wp.int32,
    base: wp.uint64,
    per: wp.int32,
    global_mask: wp.int32,
    counted: wp.bool,
) -> wp.vec3i:
    # ``edge_arrival`` of a face's three edges, each from one corner to the next. The zeros summed
    # over every face are the unique edge count, with no table to compact.
    first = edge_arrival(table, i0, i1, base, per, global_mask, counted)
    second = edge_arrival(table, i1, i2, base, per, global_mask, counted)
    third = edge_arrival(table, i2, i0, base, per, global_mask, counted)
    return wp.vec3i(first, second, third)


@wp.func
def count_equal(values: wp.vec3i, value: wp.int32) -> wp.int32:
    # How many of the three components equal ``value``.
    equal = wp.where(values[0] == value, 1, 0) + wp.where(values[1] == value, 1, 0)
    return equal + wp.where(values[2] == value, 1, 0)


# ---------------------------------------------------------------------------
# Generic hash table kernels
# Slot layout: slot_key (Int, 0 = empty) + slot_counts (int32).
# Insertion uses atomic_cas on slot_key so publication is a single atomic
# operation — no separate lock/ready state and no cross-thread visibility races.
# ---------------------------------------------------------------------------


@wp.func
def hash_find_or_insert(key: wp.Int, slot_key: wp.array[wp.Int], mask: wp.int32) -> wp.int32:
    """
    Slot holding ``key``, inserting it first if it is not there yet.

    Publication is the single ``atomic_cas`` that claims an empty slot, so there is no separate
    lock or ready state and no cross-thread visibility race. The probe cannot terminate on a
    **full** table, so callers must size the table above the number of distinct keys.
    """
    empty = empty_key(key)
    encoded = encode_key(key)
    h = hash_slot(key, mask)
    while True:
        prev = wp.atomic_cas(slot_key, h, empty, encoded)
        if prev == empty or prev == encoded:
            break
        h = next_slot(h, mask)
    return h


@wp.func
def key_set_insert(key: wp.Int, slot_key: wp.array[wp.Int], mask: wp.int32) -> wp.int32:
    """
    ``1`` when this call put ``key`` into a ``hash_find_or_insert`` set, ``0`` when it was there.

    The slot is read before it is claimed: a held slot never changes again, so a non-empty read is
    final and the atomic is paid only on an apparently empty slot, which matters where most
    inserts repeat a key another thread already holds. The same sizing rule as
    ``hash_find_or_insert``: the table must have room for every distinct key.
    """
    empty = empty_key(key)
    encoded = encode_key(key)
    h = hash_slot(key, mask)
    inserted = wp.int32(0)
    while True:
        held = slot_key[h]
        if held == empty:
            held = wp.atomic_cas(slot_key, h, empty, encoded)
            if held == empty:
                inserted = wp.int32(1)
                break
        if held == encoded:
            break
        h = next_slot(h, mask)
    return inserted


@wp.func
def hash_find(key: wp.Int, slot_key: wp.array[wp.Int], mask: wp.int32) -> wp.int32:
    """
    Slot holding ``key``, or ``-1`` when it is absent.

    Read-only, so it terminates at the first empty slot in the probe chain even on a full table.
    """
    empty = empty_key(key)
    encoded = encode_key(key)
    h = hash_slot(key, mask)
    # No boolean accumulator: a bare ``True`` / ``False`` is a *constant* in kernel scope and Warp
    # refuses to let a dynamic loop mutate one. The probe state itself carries the answer.
    stored = slot_key[h]
    while stored != empty and stored != encoded:
        h = next_slot(h, mask)
        stored = slot_key[h]
    if stored != encoded:
        h = wp.int32(-1)
    return h


# The top bit of a slot of an ``edge_state`` table: the edge is *absent* from the set the table
# amends. Keys stay below ``2**62`` (two ``int32`` indices).
EDGE_STATE_ABSENT = wp.uint64(1 << 63)


@wp.func
def edge_state_probe(
    slot: wp.int32, probe: wp.int32, stored: wp.uint64, mask: wp.int32
) -> wp.int32:
    # The slot after ``slot`` on an edge's walk of an ``edge_state`` table: the next one, except
    # that the walk leaves its lower vertex's neighbourhood for a hashed home once, so a hub's edges
    # do not queue behind one another.
    if probe + 1 == EDGE_KEY_LOCAL_PROBES:
        return hash_slot(stored, mask)
    return next_slot(slot, mask)


@wp.func
def edge_state_home(lo: wp.int32, stored: wp.uint64, base: wp.uint64, mask: wp.int32) -> wp.int32:
    # Where that walk starts: at the slots of the edge's lower vertex, so edges near one another in
    # the mesh share cache lines.
    per = wp.int32((wp.uint32(mask) + wp.uint32(1)) // wp.uint32(base))
    if per == 0:
        return hash_slot(stored, mask)
    return lo * per


@wp.func
def set_edge_state(
    i: wp.int32,
    j: wp.int32,
    base: wp.uint64,
    present: wp.bool,
    table: wp.array[wp.uint64],
    mask: wp.int32,
) -> None:
    """
    Record in a zeroed table that edge ``(i, j)`` is now in a set, or no longer in it.

    The table amends a set held elsewhere (a sorted key buffer): it need only have room for the
    edges that changed, each of which keeps one slot however often its state does. No two threads
    of a launch may set one edge.
    """
    stored = pack_edge_key(i, j, base) + wp.uint64(1)
    value = wp.where(present, stored, stored | EDGE_STATE_ABSENT)
    h = edge_state_home(wp.min(i, j), stored, base, mask)
    probe = wp.int32(0)
    while True:
        held = table[h]
        if held == wp.uint64(0):
            held = wp.atomic_cas(table, h, wp.uint64(0), value)
            if held == wp.uint64(0):
                return
        if (held & ~EDGE_STATE_ABSENT) == stored:
            table[h] = value
            return
        h = edge_state_probe(h, probe, stored, mask)
        probe += 1


@wp.func
def edge_state(
    i: wp.int32, j: wp.int32, base: wp.uint64, table: wp.array[wp.uint64], mask: wp.int32
) -> wp.int32:
    """``1`` / ``0`` where ``set_edge_state`` last put the edge in or out, ``-1`` if never."""
    stored = pack_edge_key(i, j, base) + wp.uint64(1)
    h = edge_state_home(wp.min(i, j), stored, base, mask)
    probe = wp.int32(0)
    held = table[h]
    while held != wp.uint64(0) and (held & ~EDGE_STATE_ABSENT) != stored:
        h = edge_state_probe(h, probe, stored, mask)
        probe += 1
        held = table[h]
    state = wp.int32(-1)
    if held == stored:
        state = wp.int32(1)
    elif held != wp.uint64(0):
        state = wp.int32(0)
    return state


@wp.kernel
def hash_insert(
    data: wp.array[wp.Int],
    slot_key: wp.array[wp.Int],
    slot_counts: wp.array[wp.int32],
    mask: wp.int32,
) -> None:
    # `encode_key` reserves 0 as the empty-slot sentinel, so exactly one key -- the one that encodes
    # to 0, i.e. -1 -- can never be published in the table: its CAS would look like an untouched
    # slot. Since no bijection on the full integer range can avoid mapping *something* onto the
    # sentinel, that key gets a dedicated slot one past the end of the table instead, so the table
    # holds `mask + 2` slots.
    i = wp.int32(wp.tid())
    key = data[i]
    slot = mask + 1
    if encode_key(key) != empty_key(key):
        slot = hash_find_or_insert(key, slot_key, mask)
    wp.atomic_add(slot_counts, slot, wp.int32(1))


@wp.kernel
def hash_insert_repeats(
    data: wp.array[wp.Int],
    slot_key: wp.array[wp.Int],
    slot_counts: wp.array[wp.int32],
    mask: wp.int32,
) -> None:
    # ``hash_insert`` for a table past the cache, where each atomic is a memory access of its own
    # and most keys of an edge list come once or twice: the thread that stores a key leaves its
    # count alone, since the key in the slot says it came, and ``count_first_arrivals`` adds it. A
    # held slot never changes again, so the claim is tried on an empty one only.
    i = wp.int32(wp.tid())
    encoded = encode_key(data[i])
    empty = empty_key(encoded)
    slot = mask + 1
    if encoded != empty:
        slot = hash_slot(data[i], mask)
        while True:
            held = slot_key[slot]
            if held == empty:
                held = wp.atomic_cas(slot_key, slot, empty, encoded)
                if held == empty:
                    return
            if held == encoded:
                break
            slot = next_slot(slot, mask)
    wp.atomic_add(slot_counts, slot, wp.int32(1))


@wp.kernel
def count_first_arrivals(slot_key: wp.array[wp.Int], out_counts: wp.array[wp.int32]) -> None:
    # The arrivals ``hash_insert_repeats`` left to the keys themselves: one a held slot.
    slot = wp.int32(wp.tid())
    if slot_key[slot] != empty_key(slot_key[slot]):
        out_counts[slot] += 1


@wp.kernel
def float_keys_and_identity(
    data: wp.array[wp.Float], out_keys: wp.array[wp.Float], out_order: wp.array[wp.int32]
) -> None:
    # ``array.keys_and_identity`` for floating-point values, with one bit pattern for each value
    # ``numpy.unique`` tells apart: a negative zero is written as zero and every NaN as one NaN, so
    # equal keys are equal bits and the runs of the sorted keys can be read as integers. The sort
    # puts that NaN last.
    i = wp.int32(wp.tid())
    value = data[i]
    if value == type(value)(0.0):
        value = type(value)(0.0)
    if wp.isnan(value):
        value = wp.abs(type(value)(wp.nan))  # the literal's sign bit differs between the devices
    out_keys[i] = value
    out_order[i] = i


@wp.kernel
def mark_sorted_run_starts(sorted_keys: wp.array[wp.Int], out_starts: wp.array[wp.int32]) -> None:
    # ``1`` at the first sorted position of every run of equal keys, ``0`` elsewhere: the input of
    # the inclusive scan ``emit_sorted_unique`` and ``edges.emit_sorted_unique_edges`` read.
    # ``int32`` for the scan.
    i = wp.int32(wp.tid())
    out_starts[i] = wp.where(sorted_run_start(sorted_keys, i), wp.int32(1), wp.int32(0))


@wp.func
def emit_sorted_inverse(
    i: wp.int32,
    r: wp.int32,
    sorted_keys: wp.array[wp.Int],
    order: wp.array[wp.int32],
    out_inverse: wp.array[wp.int32],
) -> wp.bool:
    # Sorted position ``i`` of unique index ``r``: its inverse slot, when ``out_inverse`` is not a
    # null descriptor. Returns whether ``i`` starts its run -- where every emit over the sorted runs
    # (``emit_sorted_unique``, ``emit_sorted_unique_rows``) writes its per-class outputs.
    if out_inverse.shape[0] > 0:
        out_inverse[order[i]] = r
    return sorted_run_start(sorted_keys, i)


@wp.func
def store_sorted_run_length(
    i: wp.int32,
    r: wp.int32,
    start: wp.bool,
    ranks: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
) -> None:
    # Run ``r``'s length, stored by its first sorted position ``i`` (``start``), which gallops to
    # the run's end through ``ranks`` (constant along a run): one plain store a run, so
    # ``out_counts`` needs no zero fill and takes no atomics.
    if start:
        out_counts[r] = sorted_run_end_galloping(ranks, i, ranks.shape[0]) - i


@wp.kernel
def emit_sorted_unique(
    sorted_keys: wp.array[wp.Int],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    out_unique: wp.array[wp.Int],
    out_inverse: wp.array[wp.int32],
    out_starts: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_first: wp.array[wp.int32],
) -> None:
    # ``unique_1d``'s returns from one sort of every value: ``ranks`` is the inclusive scan of
    # ``mark_sorted_run_starts``, so ``ranks[i] - 1`` is the ascending unique index of sorted
    # position ``i``. A run's first position writes the value, where the run starts and the input
    # index sorted there -- the class's *first* occurrence, because the sort is stable, which is
    # what ``first_occurrence_indices`` computes. ``out_starts`` is the ``n_unique + 1``
    # total-terminated offsets of the runs (the last position writes the terminator), so run ``r``
    # is ``out_starts[r] : out_starts[r + 1]`` of the sorted buffer: ``sample``'s blue-noise cell
    # bounds. ``out_counts`` takes each run's length instead (``store_sorted_run_length``,
    # ``unique_1d``'s ``return_counts``). Launched over the ``ranks.shape[0]`` sorted positions.
    # The start is re-derived from the keys, so the marks may be scanned in place. Every output
    # may be a null descriptor (``None`` at the launch).
    i = wp.int32(wp.tid())
    r = ranks[i] - 1
    start = emit_sorted_inverse(i, r, sorted_keys, order, out_inverse)
    if start:
        if out_unique.shape[0] > 0:
            out_unique[r] = sorted_keys[i]
        if out_first.shape[0] > 0:
            out_first[r] = order[i]
        if out_starts.shape[0] > 0:
            out_starts[r] = i
    if i == ranks.shape[0] - 1 and out_starts.shape[0] > 0:
        out_starts[r + 1] = i + 1
    if out_counts.shape[0] > 0:
        store_sorted_run_length(i, r, start, ranks, out_counts)


@wp.kernel
def emit_sorted_unique_rows(
    sorted_keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    ranks: wp.array[wp.int32],
    rows: wp.array[Any],
    out_inverse: wp.array[wp.int32],
    out_counts: wp.array[wp.int32],
    out_rows: wp.array[Any],
) -> None:
    # ``grouping.unique_rows`` / ``unique_faces``' emit over the sorted row keys: what
    # ``emit_sorted_unique`` writes for the inverse and the counts,
    # and at a run's first position the row of the input index sorted there -- the class's first
    # occurrence, as the stable sort leaves it -- so no ``first_occurrence_indices`` table is
    # written only for a gather to read. ``rows`` and ``out_rows`` are integer-vector views of any
    # four-byte row table (``ROW_VECTOR_DTYPES``), so a row is one load and one store and the copy
    # is bit-exact for every dtype; the inverse and the counts may be null descriptors.
    i = wp.int32(wp.tid())
    r = ranks[i] - 1
    start = emit_sorted_inverse(i, r, sorted_keys, order, out_inverse)
    if start:
        out_rows[r] = rows[order[i]]
    if out_counts.shape[0] > 0:
        store_sorted_run_length(i, r, start, ranks, out_counts)


@wp.func
def bucket_float32(value: wp.float32) -> wp.uint32:
    # Bit-cast float32 to uint32 and drop the low 11 mantissa bits, so each key names a bucket
    # roughly 2^-12 wide *relative* to the value's magnitude.
    #
    # The sign bit is the most significant bit and survives the shift, so opposite signs never
    # share a bucket. That is what you want everywhere except at zero, where IEEE-754 has two
    # representations that compare equal: -0.0 has to fold onto +0.0 or a point sitting exactly on
    # an axis will not match itself. A revolved sphere's pole is the standard way to hit this,
    # since ``cos(theta) * 0.0`` is -0.0 for half the slices.
    if value == 0.0:
        return wp.uint32(0)
    return wp.cast(value, wp.uint32) >> VEC3_PACK_SHIFT


@wp.func
def pack_vec3(vector: wp.vec3) -> wp.uint64:
    ix = bucket_float32(vector[0])
    iy = bucket_float32(vector[1])
    iz = bucket_float32(vector[2])

    # Promote each component to uint64 before shifting, to avoid 32-bit overflow in the large
    # left-shifts (<< 21 and << 42).
    return wp.uint64(ix) | (
        (wp.uint64(iy) << VEC3_PACK_PRECISION)
        | (wp.uint64(iz) << (VEC3_PACK_PRECISION + VEC3_PACK_PRECISION))
    )


@wp.kernel
def pack_directed_index_keys(
    indices: wp.array2d[wp.int32], base: wp.uint64, out_keys: wp.array[wp.uint64]
) -> None:
    # ``pack_indices`` for exactly two columns, taking the radix directly instead of inferring it.
    # Row order is preserved, so ``(a, b)`` and ``(b, a)`` get different keys -- which is the point
    # wherever a directed edge has to be told from its twin.
    i = wp.int32(wp.tid())
    out_keys[i] = kernel_array.pack_directed_key(indices[i, 0], indices[i, 1], base)


@wp.kernel
def pack_undirected_edge_keys(
    edges: wp.array2d[wp.int32], base: wp.uint64, out_keys: wp.array[wp.uint64]
) -> None:
    # Deliberately not ``pack_indices``: that packs a row in the order it is given, and these keys
    # are compared against ``array.pack_edge_key``, which sorts. A caller's reversed row would
    # hash to something no halfedge can produce, so the edge would be silently missed.
    i = wp.int32(wp.tid())
    out_keys[i] = kernel_array.pack_edge_key(edges[i, 0], edges[i, 1], base)


@wp.func
def pack_index_digit(
    packed: wp.uint64, power: wp.uint64, value: wp.int32, max_index: wp.uint64
) -> tuple[wp.uint64, wp.uint64]:
    # One digit of the mixed-radix row key: ``value`` (reinterpreted as ``uint32``) times the
    # running ``power`` of the radix, and the power for the next digit. Every row packing in this
    # module accumulates through it, so the keys agree bit for bit whatever the caller's layout.
    return packed + wp.uint64(wp.uint32(value)) * power, power * max_index


@wp.func
def pack_index_row(indices: wp.array2d[wp.int32], row: wp.int32, max_index: wp.uint64) -> wp.uint64:
    # Row ``row``'s mixed-radix key, column 0 the least significant digit: what ``pack_indices``
    # writes and ``pack_indices_and_order`` writes into a sort buffer.
    indices_row = indices[row]
    packed_value = wp.uint64(0)
    power = wp.uint64(1)
    for i in range(indices_row.shape[0]):
        packed_value, power = pack_index_digit(packed_value, power, indices_row[i], max_index)
    return packed_value


@wp.kernel
def pack_indices(
    indices: wp.array2d[wp.int32], max_index: wp.uint64, out_packed: wp.array[wp.uint64]
) -> None:
    tid = wp.int32(wp.tid())
    out_packed[tid] = pack_index_row(indices, tid, max_index)


@wp.kernel
def pack_indices_and_order(
    indices: wp.array2d[wp.int32],
    max_index: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # ``pack_indices`` plus ``array.keys_and_identity`` in one launch: each row's key and the
    # identity payload into the leading halves of a radix sort's double-width buffers.
    tid = wp.int32(wp.tid())
    out_keys[tid] = pack_index_row(indices, tid, max_index)
    out_order[tid] = tid


@wp.kernel
def pack_sorted_face_keys_and_order(
    faces: wp.array[wp.int32],
    max_index: wp.uint64,
    out_keys: wp.array[wp.uint64],
    out_order: wp.array[wp.int32],
) -> None:
    # A face's orientation-free key, ``array.pack_triangle_key``: its three corners in ascending
    # order, packed as ``pack_indices`` packs a three-column row. Sorting in registers and packing
    # in the same thread drops the ``(n, 3)`` table of sorted rows a separate sort launch would
    # write for this one to read. Written with the identity payload straight into the leading
    # halves of the radix sort's double-width buffers, ``array.keys_and_identity``'s layout, so the
    # keys are never copied into the sort's buffer.
    f = wp.int32(wp.tid())
    a, b, c = corner_triple(faces, f)
    out_keys[f] = pack_triangle_key(a, b, c, max_index)
    out_order[f] = f


@wp.kernel
def vec3_cell_radix(
    corners: wp.array[wp.float32],
    epsilon: wp.float64,
    slack: wp.float64,
    out_radix: wp.array[wp.uint64],
) -> None:
    # ``round_pack_vec3``'s radix, launched on one thread from the packed box
    # ``kernels/reduce.minmax_vec3_chunked`` left on the device (``[lower, -upper]``), so no
    # readback sits between the box and the pack. The widest extent in cells, widened by the
    # relative ``slack`` plus three cells: the device rounds a ``float32`` product where this
    # divides in ``float64``, and an over-wide radix is harmless. Every step is a correctly rounded
    # ``float64`` operation in the order the host formula had, with nothing to contract, so the
    # radix equals what ``int(max(upper - lower) / epsilon * slack) + 3`` gave on the host. Once,
    # not in every thread of the pack: ``float64`` runs at 1/64 rate here.
    extent = wp.float64(0.0)
    for c in range(3):
        extent = wp.max(extent, wp.float64(-corners[3 + c]) - wp.float64(corners[c]))
    out_radix[0] = wp.uint64(wp.int64(extent / epsilon * slack)) + wp.uint64(3)


@wp.kernel
def round_pack_vec3(
    vertices: wp.array[wp.vec3],
    corners: wp.array[wp.float32],
    inv_epsilon: wp.float32,
    radix: wp.array[wp.uint64],
    out_packed: wp.array[wp.uint64],
) -> None:
    # Snapping relative to the data's own minimum corner (``corners``' lower half, the packed box
    # ``vec3_cell_radix`` read) rather than to the coordinate origin does two things. The cell
    # indices come out non-negative, which the row packing needs since it treats a row as digits in
    # a positive radix. And the product stays the size of the data's *extent* instead of its
    # distance from zero: float32 carries about 7 digits, so scaling a coordinate near 100 by 1e6
    # has already quantised away the low bits. The cell row is packed where it is rounded, through
    # the same `pack_index_digit` `pack_indices` folds, so the key equals packing a stored `(n, 3)`
    # cell table and no table is written.
    tid = wp.int32(wp.tid())
    origin = wp.vec3(corners[0], corners[1], corners[2])
    max_index = radix[0]
    v = (vertices[tid] - origin) * inv_epsilon
    packed = wp.uint64(0)
    power = wp.uint64(1)
    for c in range(3):
        packed, power = pack_index_digit(packed, power, wp.int32(wp.round(v[c])), max_index)
    out_packed[tid] = packed


# Concrete overloads, registered at import -- rationale in ``ordito/kernels/reduce.py``.
#
# These take the caller's *key* dtype, and the two sets differ because the two call paths do.
# ``mark_group_starts`` is reached from ``grouping.group``, which widens through
# ``odt.sortable_dtype`` and is handed ``wp.uint64`` row hashes by ``hash_indices_rows`` -- so it
# needs the full unsigned surface ``ordito.array``'s search kernels see. The open-addressing
# insert does not: its only caller, ``grouping.hashed_occurrence_counts``, reads its keys as
# ``int64``.
_KEY_DTYPES = (wp.int32, wp.int64, wp.uint32, wp.uint64)
_TABLE_DTYPES = (wp.int64,)


# The dtypes whose values are counted (``grouping._count_values``).
COUNTED_DTYPES = (wp.int32, wp.uint32)
# The concrete handles keyed by the caller's key dtype -- see
# [`OverloadTable`][ordito.kernels.array.OverloadTable]. Worth a few percent to fifteen percent on
# this module's own consumers, since each of them issues two or three generic launches.
COUNT_VALUES: OverloadTable
EMIT_KEPT_VALUES: OverloadTable
KEPT_VALUE_RANKS: OverloadTable
SCATTER_GROUP_MEMBERS: OverloadTable
MARK_GROUP_STARTS: OverloadTable
HASH_INSERT: OverloadTable
HASH_INSERT_REPEATS: OverloadTable
COUNT_FIRST_ARRIVALS: OverloadTable
KEYS_AND_IDENTITY: OverloadTable
FLOAT_KEYS_AND_IDENTITY: OverloadTable
MARK_SORTED_RUN_STARTS: OverloadTable
EMIT_SORTED_UNIQUE: OverloadTable
EMIT_SORTED_UNIQUE_ROWS: OverloadTable

# The row widths ``emit_sorted_unique_rows`` copies, as the integer vector one row of a four-byte
# table reads as: edge rows, triangle rows and ``wp.vec3`` points, and a quad.
ROW_VECTOR_DTYPES = {2: wp.vec2i, 3: wp.vec3i, 4: wp.vec4i}


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global MARK_GROUP_STARTS, HASH_INSERT, HASH_INSERT_REPEATS, COUNT_FIRST_ARRIVALS
    global KEYS_AND_IDENTITY, FLOAT_KEYS_AND_IDENTITY
    global MARK_SORTED_RUN_STARTS, EMIT_SORTED_UNIQUE, EMIT_SORTED_UNIQUE_ROWS
    global COUNT_VALUES, EMIT_KEPT_VALUES, KEPT_VALUE_RANKS, SCATTER_GROUP_MEMBERS
    values_and_words = {
        d: [wp.array[d], wp.int32, wp.array[wp.uint32], wp.array[wp.int32]] for d in COUNTED_DTYPES
    }
    COUNT_VALUES = OverloadTable(
        count_values, {d: [wp.array[d], wp.int32, wp.array[wp.int32]] for d in COUNTED_DTYPES}
    )
    KEPT_VALUE_RANKS = OverloadTable(
        kept_value_ranks, {d: [*a, wp.array[wp.int32]] for d, a in values_and_words.items()}
    )
    SCATTER_GROUP_MEMBERS = OverloadTable(
        scatter_group_members,
        {d: [*a, wp.array[wp.int32], wp.array2d[wp.int32]] for d, a in values_and_words.items()},
    )
    EMIT_KEPT_VALUES = OverloadTable(
        emit_kept_values,
        {
            d: [
                wp.array[wp.uint32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.int32,
                wp.array[d],
                wp.array[wp.int32],
            ]
            for d in COUNTED_DTYPES
        },
    )
    MARK_GROUP_STARTS = OverloadTable(
        mark_group_starts,
        {d: [wp.array[d], wp.int32, wp.int32, wp.array[wp.int32]] for d in _KEY_DTYPES},
    )
    table_arguments = {
        d: [wp.array[d], wp.array[d], wp.array[wp.int32], wp.int32] for d in _TABLE_DTYPES
    }
    HASH_INSERT = OverloadTable(hash_insert, table_arguments)
    HASH_INSERT_REPEATS = OverloadTable(hash_insert_repeats, table_arguments)
    COUNT_FIRST_ARRIVALS = OverloadTable(
        count_first_arrivals, {d: [wp.array[d], wp.array[wp.int32]] for d in _TABLE_DTYPES}
    )
    # The sorted ``unique_1d``'s keys and identity: the shared library's table, which covers every
    # dtype Warp's radix sort orders directly.
    KEYS_AND_IDENTITY = kernel_array.KEYS_AND_IDENTITY
    FLOAT_KEYS_AND_IDENTITY = OverloadTable(
        float_keys_and_identity,
        {d: [wp.array[d], wp.array[d], wp.array[wp.int32]] for d in (wp.float32, wp.float64)},
    )
    MARK_SORTED_RUN_STARTS = OverloadTable(
        mark_sorted_run_starts, {d: [wp.array[d], wp.array[wp.int32]] for d in _KEY_DTYPES}
    )
    EMIT_SORTED_UNIQUE = OverloadTable(
        emit_sorted_unique,
        {
            d: [
                wp.array[d],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[wp.int32],
            ]
            for d in _KEY_DTYPES
        },
    )
    EMIT_SORTED_UNIQUE_ROWS = OverloadTable(
        emit_sorted_unique_rows,
        {
            d: [
                wp.array[wp.uint64],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
                wp.array[wp.int32],
                wp.array[wp.int32],
                wp.array[d],
            ]
            for d in ROW_VECTOR_DTYPES.values()
        },
    )


_register_overloads()


@declare_lazy_kernels
def _declare_lazy_map_kernels() -> None:
    """Declare the ``wp.map`` signatures this module's ops are reached at, each its own module."""
    dense = map_probe
    declare_map_signatures([(pack_vec3, (dense(wp.vec3),), wp.uint64)])
