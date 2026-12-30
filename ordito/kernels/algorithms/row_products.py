"""
Sparse products whose every row a thread sums on its own, with no contribution stored.

A sorted-key assembly (``array.csr_from_coo_keys``) writes every ``A_ij B_jk`` as a key, a payload
and a value, sorts them all and sums the runs. The rows of a multigrid setup's products hold 6 to 35
distinct columns, so a thread can sum a whole row where it stands: it walks the row's contributions
in the order the keyed assembly numbers them, finds each one's column among the columns met so far
and adds it there. It then stores the entries kept, each at its rank (the count of smaller columns
kept), in a run of a shared pool; one scan places the rows and ``gather_rows`` copies them. The
entries are the keyed assembly's bit for bit: its stable sort sums a run in the same order, and both
skip a contribution that is exactly zero and drop an entry whose sum cancels to zero.

A row of more distinct columns than its kernel holds (``ROW_SLOTS``) goes on a list, which a warp a
row takes, holding up to ``WIDE_ROW_SLOTS`` of them (one thread a row on the CPU device). A row
wider still, or a list whose walks would last longer than a sort, sends the product back to the keys
(``_common.summed_rows``, which asks ``*_ROW_TERMS`` first).
"""

from typing import Any, NamedTuple

import warp as wp

from ordito.constants import INT32_MAX_CONSTANT
from ordito.kernels.algorithms.multigrid import smoothed_contribution
from ordito.kernels.array import CSR_LONG_ROW_ENTRIES, OverloadTable, append_slot_if
from ordito.kernels.reduce import (
    warp_active_lanes,
    warp_ballot,
    warp_broadcast,
    warp_inclusive_sum,
    warp_lane_rank,
    warp_lanes_sum,
)

# Distinct columns a thread's row holds, by kernel: an operator's prolongator and the product with
# it stay under the first (0.0002 of the rows past it on ``lucy``'s second level), a coarse operator
# under the second.
ROW_SLOTS = (16, 32, 64)

# Every search of a row's columns is unrolled, so the columns stay in registers.
wp.set_module_options({"enable_backward": False, "max_unroll": max(ROW_SLOTS) + 1})

# Distinct columns a listed row holds over its warp, and the warp's lanes.
WIDE_ROW_SLOTS = 512
WIDE_LANES = 32
_WHOLE_WARP = wp.int32(-1)

# A product's contributions (``*_ROW_TERMS``): all, the listed rows', the longest listed row's.
TERMS_TOTAL = wp.int32(0)
TERMS_LISTED = wp.int32(1)
TERMS_LONGEST = wp.int32(2)
TERMS_SIZE = 3

# A product's three counters: the rows listed, the pool's slots taken, and whether a row is left to
# the keys.
TALLY_LISTED = wp.int32(0)
TALLY_POOLED = wp.int32(1)
TALLY_TOO_WIDE = wp.int32(2)
TALLY_SIZE = 3


@wp.struct
class ProductTerms:
    """The contributions of ``A B``: ``A_ij B_jk``, by row ``i``'s entries, then ``B``'s row's."""

    a_offsets: wp.array[wp.int32]
    a_columns: wp.array[wp.int32]
    a_values: wp.array[wp.float64]
    b_offsets: wp.array[wp.int32]
    b_columns: wp.array[wp.int32]
    b_values: wp.array[wp.float64]


@wp.struct
class ProlongatorTerms:
    """The smoothed prolongator's contributions (``multigrid.smoothed_prolongator_keys``)."""

    offsets: wp.array[wp.int32]
    columns: wp.array[wp.int32]
    values: wp.array[wp.float64]
    label: wp.array[wp.int32]
    sizes: wp.array[wp.int32]
    weights: wp.array[wp.int32]
    damped_inverse_diagonal: wp.array[wp.float64]


@wp.func
def product_row(terms: ProductTerms, i: wp.int32) -> tuple[wp.int32, wp.int32]:
    return terms.a_offsets[i], terms.a_offsets[i + 1]


@wp.func
def product_run(
    terms: ProductTerms, i: wp.int32, e: wp.int32
) -> tuple[wp.int32, wp.int32, wp.float64]:
    # Entry ``e``'s run of contributions, and the factor they share.
    j = terms.a_columns[e]
    return terms.b_offsets[j], terms.b_offsets[j + 1], terms.a_values[e]


@wp.func
def product_term(
    terms: ProductTerms, q: wp.int32, factor: wp.float64
) -> tuple[wp.int32, wp.float64]:
    return terms.b_columns[q], factor * terms.b_values[q]


@wp.func
def prolongator_row(terms: ProlongatorTerms, i: wp.int32) -> tuple[wp.int32, wp.int32]:
    # The row's stored entries, then the identity's.
    return terms.offsets[i], terms.offsets[i + 1] + 1


@wp.func
def prolongator_run(
    terms: ProlongatorTerms, i: wp.int32, e: wp.int32
) -> tuple[wp.int32, wp.int32, wp.float64]:
    # One contribution, ``q`` its aggregate: entry ``e``'s, or past the row's last the identity's.
    j = wp.int32(i)
    factor = wp.float64(1.0)
    if e < terms.offsets[i + 1]:
        j = terms.columns[e]
        factor = -terms.damped_inverse_diagonal[i] * terms.values[e]
    aggregate, value = smoothed_contribution(
        i, j, factor, terms.offsets, terms.label, terms.sizes, terms.weights
    )
    return aggregate, aggregate + 1, value


@wp.func
def prolongator_term(
    terms: ProlongatorTerms, q: wp.int32, factor: wp.float64
) -> tuple[wp.int32, wp.float64]:
    return q, factor


@wp.func
def reserve_pool_run(tally: wp.array[wp.int32], thread: wp.int32, count: wp.int32) -> wp.int32:
    # The start of a run of ``count`` slots of the pool ``tally[TALLY_POOLED]`` counts, by one
    # atomic a warp. Every lane of the warp must call it; ``count`` may be zero.
    lanes = warp_active_lanes()
    through = warp_inclusive_sum(count)
    base = wp.int32(0)
    if lanes == 0 or thread % 32 == 31:
        base = wp.atomic_add(tally, TALLY_POOLED, through)
    return warp_broadcast(lanes, base, 31) + through - count


class RowProductKernels(NamedTuple):
    """A product's kernels, and the scalar type of its entries (``_common.summed_rows``)."""

    rows: dict[int, wp.Kernel]
    """Every row's, by the columns a thread holds."""
    row_terms: wp.Kernel
    """The count of the contributions."""
    wide_rows: dict[int, wp.Kernel]
    """The listed rows', by the threads a row takes: a warp on CUDA, one on the CPU device."""
    dtype: Any


def _product_kernels(
    source: tuple[str, Any, wp.Function, wp.Function, wp.Function],
    slots: tuple[int, ...],
    dtype: Any = wp.float64,
    prune: bool = True,
) -> RowProductKernels:
    """Return the kernels of ``source``; ``prune`` drops exactly zero contributions and sums."""
    return RowProductKernels(
        {held: _row_kernel(*source, held, dtype, prune) for held in slots},
        _terms_kernel(*source[:4]),
        {
            lanes: _wide_kernel(*source, lanes, WIDE_ROW_SLOTS // lanes, dtype, prune)
            for lanes in (WIDE_LANES, 1)
        },
        dtype,
    )


def _row_kernel(
    name: str,
    terms_type: Any,
    row: wp.Function,
    run: wp.Function,
    term: wp.Function,
    slots: int,
    dtype: Any = wp.float64,
    prune: bool = True,
) -> wp.Kernel:
    """Return the kernel summing a product's rows, ``slots`` columns a thread."""
    columns_type = wp.types.vector(length=slots, dtype=wp.int32)
    values_type = wp.types.vector(length=slots, dtype=dtype)

    def _rows(
        terms: terms_type,
        n_rows: wp.int32,
        tally: wp.array[wp.int32],
        out_counts: wp.array[wp.int32],
        out_starts: wp.array[wp.int32],
        out_listed: wp.array[wp.int32],
        out_pool_columns: wp.array[wp.int32],
        out_pool_values: wp.array[dtype],
    ) -> None:
        # Row ``i``'s sums by column, in the order the columns are met; then those kept, in the
        # columns' order, to a run of the pool. The columns are searched whole in registers and the
        # values indexed at run time, from the thread's own memory: an addition behind a test a slot
        # issues every one of them, at ``float64``'s rate. The search stays in the kernel: a vector
        # read through a ``wp.ref`` is copied whole at every read. Launched over whole warps.
        i = wp.int32(wp.tid())
        columns = columns_type(-1)
        values = values_type()
        n = wp.int32(0)
        first = wp.int32(0)
        last = wp.int32(0)
        if i < n_rows:
            first, last = row(terms, i)
        if last - first >= CSR_LONG_ROW_ENTRIES:
            n = slots + 1
            last = first
        for e in range(first, last):
            begin, end, factor = run(terms, i, e)
            for q in range(begin, end):
                column, value = term(terms, q, factor)
                if not prune or value != dtype(0.0):
                    slot = wp.int32(n)
                    for s in range(slots):
                        slot = wp.where(columns[s] == column, s, slot)
                    if slot < n:
                        values[slot] = values[slot] + value
                    else:
                        if n < slots:
                            values[n] = value
                            for s in range(slots):
                                columns[s] = wp.where(s == n, column, columns[s])
                        n += 1
            if n > slots:
                break
        slot = append_slot_if(tally, TALLY_LISTED, wp.where(n > slots, 1, 0))
        if slot >= 0:
            out_listed[slot] = i
            out_starts[i] = -1
            n = 0
        # A dropped entry's column, and an empty slot's, is past every other.
        kept = wp.int32(0)
        for s in range(slots):
            if s < n and (not prune or values[s] != dtype(0.0)):
                kept += 1
            else:
                columns[s] = INT32_MAX_CONSTANT
        start = reserve_pool_run(tally, i, kept)
        if i >= n_rows:
            return
        out_counts[i] = kept
        if slot >= 0:
            return
        out_starts[i] = start
        if start + kept > out_pool_columns.shape[0]:
            return
        for s in range(slots):
            if columns[s] != INT32_MAX_CONSTANT:
                at = wp.int32(start)
                for t in range(slots):
                    at += wp.where(columns[t] < columns[s], 1, 0)
                out_pool_columns[at] = columns[s]
                out_pool_values[at] = values[s]

    return wp.kernel(_rows, name=f"{name}_rows{slots}")


def _wide_kernel(
    name: str,
    terms_type: Any,
    row: wp.Function,
    run: wp.Function,
    term: wp.Function,
    lanes: int,
    slots: int,
    dtype: Any = wp.float64,
    prune: bool = True,
) -> wp.Kernel:
    """Return the listed rows' kernel, ``lanes`` threads of ``slots`` columns a row."""
    columns_type = wp.types.vector(length=slots, dtype=wp.int32)
    values_type = wp.types.vector(length=slots, dtype=dtype)
    capacity = lanes * slots

    def _wide_rows(
        terms: terms_type,
        listed: wp.array[wp.int32],
        tally: wp.array[wp.int32],
        out_counts: wp.array[wp.int32],
        out_starts: wp.array[wp.int32],
        out_pool_columns: wp.array[wp.int32],
        out_pool_values: wp.array[dtype],
    ) -> None:
        # The rows' kernel with row ``i``'s ``m``-th column met held by lane ``m % lanes``: every
        # lane walks every contribution and searches its own columns, and one ballot says whether
        # any holds it. A row past ``capacity`` leaves the product to the keys.
        thread = wp.int32(wp.tid())
        lane = thread % lanes
        i = listed[thread // lanes]
        columns = columns_type(-1)
        values = values_type()
        n = wp.int32(0)
        first, last = row(terms, i)
        for e in range(first, last):
            if n > capacity:
                break
            begin, end, factor = run(terms, i, e)
            for q in range(begin, end):
                column, value = term(terms, q, factor)
                if prune and value == dtype(0.0):
                    continue
                slot = wp.int32(-1)
                for s in range(slots):
                    slot = wp.where(columns[s] == column, s, slot)
                if slot >= 0:
                    values[slot] = values[slot] + value
                held = wp.int32(slot >= 0)
                if lanes > 1:
                    held = warp_ballot(_WHOLE_WARP, held)
                if held != 0:
                    continue
                if n % lanes == lane and n < capacity:
                    slot = n // lanes
                    values[slot] = value
                    for s in range(slots):
                        columns[s] = wp.where(s == slot, column, columns[s])
                n += 1
        if n > capacity:
            tally[TALLY_TOO_WIDE] = 1
            return
        kept = wp.int32(0)
        for s in range(slots):
            if columns[s] >= 0 and (not prune or values[s] != dtype(0.0)):
                kept += 1
            else:
                columns[s] = INT32_MAX_CONSTANT
        if lanes > 1:
            kept = wp.int32(warp_lanes_sum(_WHOLE_WARP, wp.int64(kept)))
            kept = warp_broadcast(_WHOLE_WARP, kept, 0)
        start = wp.int32(0)
        if lane == 0:
            start = wp.atomic_add(tally, TALLY_POOLED, kept)
            out_counts[i] = kept
            out_starts[i] = start
        if lanes > 1:
            start = warp_broadcast(_WHOLE_WARP, start, 0)
        if start + kept > out_pool_columns.shape[0]:
            return
        ranks = columns_type(0)
        for t in range((n + lanes - 1) // lanes):
            for source in range(lanes):
                other = columns[t]
                if lanes > 1:
                    other = warp_broadcast(_WHOLE_WARP, other, source)
                for s in range(slots):
                    ranks[s] += wp.where(other < columns[s], 1, 0)
        for s in range(slots):
            if columns[s] != INT32_MAX_CONSTANT:
                out_pool_columns[start + ranks[s]] = columns[s]
                out_pool_values[start + ranks[s]] = values[s]

    return wp.kernel(_wide_rows, name=f"{name}_wide_rows{lanes}")


def _terms_kernel(name: str, terms_type: Any, row: wp.Function, run: wp.Function) -> wp.Kernel:
    """Return the kernel counting a product's contributions, once ``_row_kernel``'s has run."""

    def _row_terms(
        terms: terms_type, starts: wp.array[wp.int32], out_terms: wp.array[wp.int64]
    ) -> None:
        # A listed row's start is ``-1``. One atomic a warp for each sum.
        i = wp.int32(wp.tid())
        count = wp.int64(0)
        first, last = row(terms, i)
        for e in range(first, last):
            begin, end, _factor = run(terms, i, e)
            count += wp.int64(end - begin)
        listed = wp.where(starts[i] < 0, count, wp.int64(0))
        lanes = warp_active_lanes()
        total = warp_lanes_sum(lanes, count)
        total_listed = warp_lanes_sum(lanes, listed)
        if warp_lane_rank(lanes) == 0:
            wp.atomic_add(out_terms, TERMS_TOTAL, total)
            if total_listed > wp.int64(0):
                wp.atomic_add(out_terms, TERMS_LISTED, total_listed)
        if listed > out_terms[TERMS_LONGEST]:
            wp.atomic_max(out_terms, TERMS_LONGEST, listed)

    return wp.kernel(_row_terms, name=f"{name}_row_terms")


@wp.kernel
def gather_rows(
    offsets: wp.array[wp.int32],
    starts: wp.array[wp.int32],
    pool_columns: wp.array[wp.int32],
    pool_values: wp.array[wp.Float],
    out_columns: wp.array[wp.int32],
    out_values: wp.array[wp.Float],
) -> None:
    # Each row's run of the pool, to its place among the rows.
    i = wp.int32(wp.tid())
    at = offsets[i]
    for k in range(offsets[i + 1] - at):
        out_columns[at + k] = pool_columns[starts[i] + k]
        out_values[at + k] = pool_values[starts[i] + k]


_PRODUCT = ("product", ProductTerms, product_row, product_run, product_term)
_PROLONGATOR = ("prolongator", ProlongatorTerms, prolongator_row, prolongator_run, prolongator_term)

PRODUCT = _product_kernels(_PRODUCT, ROW_SLOTS[:2])
PROLONGATOR = _product_kernels(_PROLONGATOR, ROW_SLOTS[:1])


def _sandwich(dtype: Any) -> tuple[Any, RowProductKernels]:
    """Return the struct and the kernels of ``sign * A diag(d) B`` over ``dtype`` entries."""

    class SandwichTerms:
        a_offsets: wp.array[wp.int32]
        a_columns: wp.array[wp.int32]
        a_values: wp.array[dtype]
        weights: wp.array[dtype]
        b_offsets: wp.array[wp.int32]
        b_columns: wp.array[wp.int32]
        b_values: wp.array[dtype]
        sign: dtype

    suffix = "f32" if dtype == wp.float32 else "f64"
    SandwichTerms.__name__ = SandwichTerms.__qualname__ = f"SandwichTerms{suffix}"
    terms_type = wp.struct(SandwichTerms)

    def _row(terms: terms_type, i: wp.int32) -> tuple[wp.int32, wp.int32]:
        return terms.a_offsets[i], terms.a_offsets[i + 1]

    def _run(terms: terms_type, i: wp.int32, e: wp.int32) -> tuple[wp.int32, wp.int32, dtype]:
        # A killed row's weight is zero, and it emits nothing.
        t = terms.a_columns[e]
        weight = terms.weights[t]
        if not (weight > dtype(0.0)):
            return 0, 0, weight
        return terms.b_offsets[t], terms.b_offsets[t + 1], terms.a_values[e] * weight

    def _term(terms: terms_type, q: wp.int32, factor: dtype) -> tuple[wp.int32, dtype]:
        return terms.b_columns[q], factor * (terms.sign * terms.b_values[q])

    name = f"sandwich_{suffix}"
    source = (
        name,
        terms_type,
        wp.func(_row, name=f"{name}_row"),
        wp.func(_run, name=f"{name}_run"),
        wp.func(_term, name=f"{name}_term"),
    )
    return terms_type, _product_kernels(source, ROW_SLOTS[1:], dtype, prune=False)


# ``energies.k_harmonic``'s product by the operator's scalar type. Row ``i`` of ``A`` stands for its
# column ``i``: both operands are symmetric.
SANDWICH = {dtype: _sandwich(dtype) for dtype in (wp.float32, wp.float64)}

GATHER_ROWS: OverloadTable


def _register_overloads() -> None:
    """Instantiate every concrete overload of this module's generic kernels."""
    global GATHER_ROWS
    i32 = wp.array[wp.int32]
    GATHER_ROWS = OverloadTable(
        gather_rows,
        {
            dtype: [i32, i32, i32, wp.array[dtype], i32, wp.array[dtype]]
            for dtype in (wp.float32, wp.float64)
        },
    )


_register_overloads()
