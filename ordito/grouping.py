"""Index grouping by equal value/row, plus value and row deduplication for Warp arrays."""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple, TypeVar, cast, overload

import warp as wp

import ordito.typing as odt
from ordito import _launch
from ordito._common import checked_index_bound, csr_by_rows, index_extrema, read_scalar, scan_count
from ordito.array import astype, copyto, gather, sort_pair_indices
from ordito.constants import INDEX_RADIX_PAIR
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import reduce as kernel_reduce

# The element dtype of ``unique_1d``'s input, so the checker gives its unique values the same
# one: ``wp.array[wp.float32]`` in, ``wp.array[wp.float32]`` out. A static name only; which
# dtypes the call accepts at runtime is in its docstring.
DType = TypeVar("DType")

# The relative widening of ``hash_vector_rows``' radix: the device rounds a ``float32`` product
# where the radix divides in ``float64``, and the slack plus the three cells ``vec3_cell_radix``
# adds cover the difference.
_RADIX_SLACK = 1.0 + 1e-6


def group(values: wp.array[wp.Int], length: int) -> odt.Array2dInt32:
    """
    Return index groups of exactly ``length`` entries that share the same value.

    ``values`` are radix-sorted with their original indices; each output row lists
    ``length`` indices whose corresponding entries are equal and form a run of
    precisely that size (runs shorter or longer than ``length`` are omitted). This
    matches [`trimesh.grouping.group`][] with ``min_len == max_len == length`` and
    [`trimesh.grouping.group_rows`][] with ``require_count=length``.

    Parameters
    ----------
    values
        ``(n,)`` device array of integer keys (any ``wp.Int`` dtype).
    length
        Required run length; each returned group contains exactly this many indices.

    Returns
    -------
    odt.Array2dInt32
        ``(g, length)`` array on ``values.device`` where ``g`` is the number of
        groups found. Empty when no run has exactly ``length`` equal neighbors.

    See Also
    --------
    [`group_int_rows`][ordito.grouping.group_int_rows]

    Examples
    --------
    ``3`` occurs twice and ``5`` three times, so each length finds exactly one group:

    ```python
    import warp as wp

    import ordito as od

    values = wp.array([5, 3, 5, 7, 3, 5], dtype=wp.int32)
    print(od.grouping.group(values, 2).numpy().tolist())  # [[1, 4]]
    print(od.grouping.group(values, 3).numpy().tolist())  # [[0, 2, 5]]
    ```
    """
    n = values.size
    device = values.device
    if n < length or length <= 0:
        return odt.as_array2d(odt.empty_2d((0, max(length, 0)), wp.int32, device=device), wp.int32)

    counted, end_bit = None, None
    if length <= _COUNTED_GROUP_LENGTH:
        counted, end_bit = _count_values(values)
    if counted is not None:
        return _group_counted(values, counted, length)
    sort_dtype = odt.sortable_dtype(values.dtype)
    if sort_dtype == values.dtype:
        # The keys and the identity payload into the sort's leading halves in one launch; the upper
        # halves are sort scratch and then the run flags, so nothing pads them.
        values_buffer, indices_buffer = _launch.sort_buffers(n, sort_dtype, device)
        _launch.launch(
            kernel_grouping.KEYS_AND_IDENTITY[sort_dtype],
            dim=n,
            inputs=[values, values_buffer, indices_buffer],
            device=device,
        )
    else:
        values_buffer = _launch.empty(2 * n, dtype=sort_dtype, device=device)
        copyto(odt.as_dense(values_buffer[:n]), values)
        indices_buffer = sort_pair_indices(n, -1, device)
    _launch.radix_sort_pairs(values_buffer, indices_buffer, count=n, end_bit=end_bit)
    return _group_sorted(values_buffer, indices_buffer, n, length)


# Integers that fill their range are grouped by counting, not by a sort: of a range of at most this
# many slots to an item, and, on a CUDA device, from this many items and up to this many slots, the
# ones its L2 cache holds. New/old there: 0.77 on 15 k face corners, 0.40 on 2.6 M, 0.11-0.21 on
# 84 M; below the first gate 1.25, where the sort is one pass, and past the second 1.2-3.7 for
# values in no order. A range measured and refused costs 20 us, 1.2x of a short sort. On the CPU
# 0.5 on 10 items, 0.1-0.6 on a million. Groups longer than the last are left to the sort, since
# each one's members are put in order by insertion.
_COUNTED_SLOTS_PER_ITEM = 2
_COUNTED_FROM_ITEMS_CUDA = 5_000
_COUNTED_MAX_SLOTS_CUDA = 1 << 24
_COUNTED_GROUP_LENGTH = 32


class _CountedValues(NamedTuple):
    """Integers counted over their range (``_count_values``)."""

    lowest: wp.int32
    """The value of the first slot."""
    counts: wp.array[wp.int32]
    """Occurrences of every value of the range."""
    words: wp.array[wp.uint32]
    """A bit for each value of the range that is kept (``_rank_kept``)."""
    counted: wp.array[wp.int32]
    """Kept values up to the end of each word."""


def _count_values(
    values: wp.array[Any], max_value: int | None = None
) -> tuple[_CountedValues | None, int | None]:
    """
    Count ``values`` over their range, where that beats sorting them.

    Returns ``(table, end_bit)``. The table is ``None`` for a dtype that is not counted, for few
    values, and for a range with too many slots; ``end_bit`` is then the sort's, from
    ``max_value`` or the range measured, or ``None`` where neither bounds it.
    """
    n = values.size
    device = values.device
    on_cuda = wp.get_device(device).is_cuda
    limit = _COUNTED_SLOTS_PER_ITEM * n
    if on_cuda:
        limit = min(limit, _COUNTED_MAX_SLOTS_CUDA)
    end_bit = None if max_value is None else max(1, int(max_value).bit_length())
    if (
        values.dtype not in kernel_grouping.COUNTED_DTYPES
        or (on_cuda and n < _COUNTED_FROM_ITEMS_CUDA)
        or (max_value is not None and max_value >= limit)
    ):
        return None, end_bit
    # Readback: the range sizes the table, and decides whether there is to be one.
    low, high = index_extrema(values)
    slots = high - low + 1
    if slots > limit:
        return None, end_bit if low < 0 or end_bit is not None else max(1, high.bit_length())
    counts = _launch.zeros(slots, dtype=wp.int32, device=device)
    lowest = wp.int32(low)
    _launch.launch(
        kernel_grouping.COUNT_VALUES[values.dtype],
        dim=n,
        inputs=[values, lowest],
        outputs=[counts],
        device=device,
    )
    n_words = -(-slots // kernel_grouping.VALUES_PER_WORD)
    words = _launch.empty(n_words, dtype=wp.uint32, device=device)
    counted = _launch.empty(n_words, dtype=wp.int32, device=device)
    return _CountedValues(lowest, counts, words, counted), None


def _group_counted(values: wp.array[Any], table: _CountedValues, length: int) -> odt.Array2dInt32:
    """[`group`][ordito.grouping.group] of values that were counted."""
    device = values.device
    n_groups = _rank_kept(table, length)
    groups = odt.empty_2d((n_groups, length), wp.int32, device=device)
    if n_groups > 0:
        _launch.launch(
            kernel_grouping.SCATTER_GROUP_MEMBERS[values.dtype],
            dim=values.size,
            inputs=[values, table.lowest, table.words, table.counted, table.counts],
            outputs=[groups],
            device=device,
        )
        if length > 1:
            _launch.launch(
                kernel_grouping.order_group_members, dim=n_groups, inputs=[groups], device=device
            )
    return odt.as_array2d(groups, wp.int32)


def group_int_rows(
    data: odt.Array2dInt, length: int, max_value: int | None = None, *, validate: bool = True
) -> odt.Array2dInt32:
    """
    Return index groups of exactly ``length`` rows that are identical.

    Each row is hashed with [`hash_indices_rows`][ordito.grouping.hash_indices_rows], then
    [`group`][ordito.grouping.group] finds runs of ``length`` equal keys in sorted order. For
    example, ``[[1, 2], [3, 4], [1, 2]]`` with ``length=2`` yields one group ``[[0, 2]]`` (same as
    [`trimesh.grouping.group_rows`][] with ``require_count=2``).

    Parameters
    ----------
    data
        ``(n, w)`` device array of non-negative ``int32`` row values.
    length
        Required number of duplicate rows per group.
    max_value
        Optional exclusive upper bound on entries and radix for row hashing; passed
        through to [`hash_indices_rows`][ordito.grouping.hash_indices_rows] as ``max_index``. If
        ``None``, inferred from ``max(data) + 1`` -- or, with ``validate=False`` on a row of at most
        two columns, taken as
        [`constants.INDEX_RADIX_PAIR`][ordito.constants.INDEX_RADIX_PAIR] with no reduction.
    validate
        Forwarded to [`hash_indices_rows`][ordito.grouping.hash_indices_rows]. ``False`` skips the
        range-check reduction (and its host readback); it requires ``max_value`` for a row of more
        than two columns. See the warning there before using it.

    Returns
    -------
    odt.Array2dInt32
        ``(g, length)`` array on ``data.device`` with original row indices per group.

    See Also
    --------
    [`group`][ordito.grouping.group]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([[1, 2], [3, 4], [1, 2]], dtype=wp.int32)
    print(od.grouping.group_int_rows(rows, 2).numpy().tolist())  # [[0, 2]]
    ```
    """
    odt.ensure_ndim(data, 2, dtype=wp.int32)
    rows = data
    radix = _row_radix(rows, max_value, validate)
    n = int(rows.shape[0])
    device = rows.device
    if n < length or length <= 0:
        return odt.as_array2d(odt.empty_2d((0, max(length, 0)), wp.int32, device=device), wp.int32)
    assert radix is not None  # resolved whenever ``n > 0``
    width = int(rows.shape[1])
    if width == 2:
        by_rows = _group_pairs_by_row(rows, radix, length)
        if by_rows is not None:
            return by_rows
    # The keys go straight into the sort's double-width buffers -- no key array to copy in -- and
    # the sort runs over only the bits ``radix ** width`` needs rather than all 64.
    keys, order = _launch.sort_buffers(n, wp.uint64, device)
    _launch.launch(
        kernel_grouping.pack_indices_and_order,
        dim=n,
        inputs=[rows, wp.uint64(radix), keys, order],
        device=device,
    )
    _launch.radix_sort_pairs(keys, order, count=n, end_bit=_launch.key_bits(radix**width))
    return _group_sorted(keys, order, n, length)


def _group_pairs_by_row(
    pairs: odt.Array2dInt32, n_rows: int, length: int
) -> odt.Array2dInt32 | None:
    """
    [`group_int_rows`][ordito.grouping.group_int_rows] of pairs below ``n_rows``, with no keys.

    ``None`` where ``_common.csr_by_rows`` leaves them to the sort.
    """
    n = int(pairs.shape[0])
    device = pairs.device
    if n_rows > n:
        return None

    def count(offsets: wp.array[wp.int32], findings: wp.array[wp.int32]) -> None:
        _launch.launch(
            kernel_grouping.count_pairs_by_row,
            dim=n,
            inputs=[pairs, wp.int32(n_rows)],
            outputs=[offsets, findings],
            device=device,
        )

    def scatter(
        offsets: wp.array[wp.int32], firsts: wp.array[wp.int32], members: wp.array[Any]
    ) -> None:
        _launch.launch(
            kernel_grouping.scatter_pairs_by_row,
            dim=n,
            inputs=[pairs, wp.int32(n_rows)],
            outputs=[offsets, firsts, members],
            device=device,
        )

    ordered = csr_by_rows(n_rows, n, wp.int32, device, count, scatter, sum_repeats=False)
    if ordered is None:
        return None
    offsets, firsts, members = ordered
    inclusive = _launch.empty(n_rows, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_grouping.count_row_groups,
        dim=n_rows,
        inputs=[offsets, firsts, wp.int32(length)],
        outputs=[inclusive],
        device=device,
    )
    # The group count sizes the output, so it has to come back to the host.
    n_groups = scan_count(inclusive)
    groups = odt.empty_2d((n_groups, length), wp.int32, device=device)
    if n_groups > 0:
        _launch.launch(
            kernel_grouping.emit_row_groups,
            dim=n_rows,
            inputs=[offsets, firsts, members, inclusive],
            outputs=[groups],
            device=device,
        )
    return odt.as_array2d(groups, wp.int32)


def _group_sorted(
    values_buffer: wp.array[Any], indices_buffer: wp.array[wp.int32], n: int, length: int
) -> odt.Array2dInt32:
    """
    Return the groups of ``length`` equal keys in radix-sorted double-width sort buffers.

    The part of [`group`][ordito.grouping.group] after the sort, shared with
    [`group_int_rows`][ordito.grouping.group_int_rows], which packs its rows straight into the
    sort buffers instead of through a key array.
    """
    device = values_buffer.device

    # Scan compaction: flag run starts, scan the flags, then emit one right-sized row per group
    # (deterministic ascending-value order, no atomic counter and no (n, length) over-allocation).
    # The emit reads each flag back as a step in the scan, so it compacts and writes in one launch.
    # The flags live in the sort payload's upper half, which is free scratch once the sort has run
    # (``adjacency``'s pair grouping does the same), and are scanned there in place.
    inclusive = _launch.view(indices_buffer, n, 2 * n)
    _launch.launch(
        kernel_grouping.MARK_GROUP_STARTS[values_buffer.dtype],
        dim=n,
        inputs=[values_buffer, wp.int32(n), wp.int32(length), inclusive],
        device=device,
    )
    # The group count sizes the output, so it has to come back to the host.
    n_groups = scan_count(inclusive)
    groups = odt.empty_2d((n_groups, length), wp.int32, device=device)
    if n_groups > 0:
        _launch.launch(
            kernel_grouping.emit_groups,
            dim=n,
            inputs=[inclusive, indices_buffer, groups],
            device=device,
        )
    return odt.as_array2d(groups, wp.int32)


@overload
def unique_1d(
    data: wp.array[DType],
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
    max_value: int | None = None,
) -> wp.array[DType]: ...
@overload
def unique_1d(
    data: wp.array[DType],
    *,
    return_inverse: Literal[True],
    return_counts: Literal[False] = False,
    max_value: int | None = None,
) -> tuple[wp.array[DType], wp.array[wp.int32]]: ...
@overload
def unique_1d(
    data: wp.array[DType],
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[True],
    max_value: int | None = None,
) -> tuple[wp.array[DType], wp.array[wp.int32]]: ...
@overload
def unique_1d(
    data: wp.array[DType],
    *,
    return_inverse: Literal[True],
    return_counts: Literal[True],
    max_value: int | None = None,
) -> tuple[wp.array[DType], wp.array[wp.int32], wp.array[wp.int32]]: ...
def unique_1d(
    data: wp.array[DType],
    *,
    return_inverse: bool = False,
    return_counts: bool = False,
    max_value: int | None = None,
) -> (
    wp.array[DType]
    | tuple[wp.array[DType], wp.array[wp.int32]]
    | tuple[wp.array[DType], wp.array[wp.int32], wp.array[wp.int32]]
):
    """
    Find sorted unique elements of a 1D Warp array (``numpy.unique`` subset).

    One radix sort of the values, whose runs of equal ones are the unique values, the inverse and
    the counts; 32-bit integers that fill most of their range, such as indices and labels, are
    counted over it instead.

    ``return_inverse`` maps each input position to the index of its value in the sorted unique
    output.
    ``return_index`` is not supported.

    Parameters
    ----------
    data
        ``(n,)`` array with any scalar ``dtype``.
    return_inverse
        If ``True``, include the inverse mapping in the return tuple.
    return_counts
        If ``True``, include per-unique occurrence counts in the return tuple.
    max_value
        Optional inclusive upper bound on the values of an integer ``data`` whose values are all
        non-negative -- a packed key's known range. The final sort then orders only the low bits
        that bound needs, which is cheaper and leaves the result unchanged. It is trusted, not
        checked: with a value above it, or a negative one, the result may be out of order.

    Returns
    -------
    unique : wp.array
        ``(n_unique,)`` sorted unique values (same ``dtype`` and ``device`` as ``data``).
    inverse : wp.array[wp.int32], optional
        ``(n,)``, present if ``return_inverse=True``. ``inverse[i]`` indexes ``unique`` such
        that conceptually ``unique[inverse[i]] == data[i]`` (as in NumPy, all ``NaN`` values
        share one slot, the last, and ``-0.0`` shares that of ``0.0``).
    counts : wp.array[wp.int32], optional
        ``(n_unique,)``, present if ``return_counts=True``. Number of occurrences per ``unique``
        row.

    Raises
    ------
    ValueError
        If ``data`` is not rank-1 or length is ``> 2**30``, or if ``max_value`` is negative or
        given for a floating-point ``data``.

    Examples
    --------
    Mirrors ``numpy.unique(data, return_inverse=True, return_counts=True)``:

    ```python
    import warp as wp

    import ordito as od

    data = wp.array([3, 1, 2, 3, 1], dtype=wp.int32)
    unique, inverse, counts = od.grouping.unique_1d(data, return_inverse=True, return_counts=True)
    print(unique.numpy().tolist())  # [1, 2, 3]
    print(inverse.numpy().tolist())  # [2, 0, 1, 2, 0]
    print(counts.numpy().tolist())  # [2, 1, 2]
    ```
    """
    if int(data.ndim) != 1:
        raise ValueError(f"unique_1d expects a rank-1 array, got ndim={data.ndim}")
    if max_value is not None:
        if max_value < 0:
            raise ValueError(f"max_value must be non-negative, got {max_value}")
        if data.dtype in (wp.float16, wp.float32, wp.float64):
            raise ValueError("max_value applies to integer data only")

    device = data.device
    n = data.size

    if n == 0:
        empty_unique = _launch.empty(0, dtype=data.dtype, device=device)
        empty_i32 = _launch.empty(0, dtype=wp.int32, device=device)
        return _pack_unique_result(
            empty_unique,
            inverse=empty_i32 if return_inverse else None,
            counts=empty_i32 if return_counts else None,
        )
    if n > (1 << 30):
        raise ValueError(f"unique_1d requires length <= 2**30, got length {n}")

    table, end_bit = _count_values(data, max_value)
    if table is not None:
        unique, inverse, counts = _unique_counted(data, table, return_inverse, return_counts)
        return _pack_unique_result(unique, inverse=inverse, counts=counts)
    dtype = data.dtype
    sort_dtype = cast("type[Any]", odt.sortable_dtype(dtype))
    keys = data if dtype == sort_dtype else astype(cast("wp.array[Any]", data), sort_dtype)
    unique, inverse, counts = _unique_sorted(keys, n, return_inverse, return_counts, end_bit)
    if dtype != sort_dtype:
        # A dtype narrower than 32 bits was widened to be sortable; narrow it back.
        unique = astype(unique, dtype)
    return _pack_unique_result(unique, inverse=inverse, counts=counts)


def _unique_counted(
    data: wp.array[Any], table: _CountedValues, return_inverse: bool, return_counts: bool
) -> tuple[wp.array[Any], wp.array[wp.int32] | None, wp.array[wp.int32] | None]:
    """[`unique_1d`][ordito.grouping.unique_1d] of values that were counted."""
    device = data.device
    n_unique = _rank_kept(table, 0)
    unique = _launch.empty(n_unique, dtype=data.dtype, device=device)
    counts = _launch.empty(n_unique, dtype=wp.int32, device=device) if return_counts else None
    _launch.launch(
        kernel_grouping.EMIT_KEPT_VALUES[data.dtype],
        dim=table.words.size,
        inputs=[table.words, table.counted, table.counts, table.lowest],
        outputs=[unique, counts],
        device=device,
    )
    inverse = None
    if return_inverse:
        inverse = _launch.empty(data.size, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_grouping.KEPT_VALUE_RANKS[data.dtype],
            dim=data.size,
            inputs=[data, table.lowest, table.words, table.counted],
            outputs=[inverse],
            device=device,
        )
    return unique, inverse, counts


def _rank_kept(table: _CountedValues, length: int) -> int:
    """Mark and rank the values counted ``length`` times, or at all for ``0``; return how many."""
    _launch.launch(
        kernel_grouping.rank_kept_values,
        dim=table.words.size,
        inputs=[table.counts, wp.int32(length)],
        outputs=[table.words, table.counted],
        device=table.counts.device,
    )
    # Their number sizes the output, so it has to come back to the host.
    return scan_count(table.counted)


# The integer whose equality is a canonical floating-point key's (``float_keys_and_identity``).
_FLOAT_KEY_BITS = {wp.float32: wp.int32, wp.float64: wp.int64}


def _unique_sorted(
    data: wp.array[Any], n: int, return_inverse: bool, return_counts: bool, end_bit: int | None
) -> tuple[wp.array[Any], wp.array[wp.int32] | None, wp.array[wp.int32] | None]:
    """
    [`unique_1d`][ordito.grouping.unique_1d] by one radix sort of ``data``.

    Returns ``(unique, inverse, counts)``, each optional one ``None`` unless asked for. The keys and
    the identity payload are written into the leading halves of the sort's double-width buffers,
    and ``_unique_sorted_runs`` does the rest. ``n > 0``.
    """
    device = data.device
    dtype = data.dtype
    keys, order = _launch.sort_buffers(n, dtype, device)
    copies = (
        kernel_grouping.FLOAT_KEYS_AND_IDENTITY
        if dtype in _FLOAT_KEY_BITS
        else kernel_grouping.KEYS_AND_IDENTITY
    )
    _launch.launch(copies[dtype], dim=n, inputs=[data, keys, order], device=device)
    unique, inverse, counts, _first = _unique_sorted_runs(
        keys, order, n, True, return_inverse, return_counts, False, end_bit
    )
    assert unique is not None
    return unique, inverse, counts


# Keys from which ``hashed_occurrence_counts`` leaves a key's first arrival to a pass over the
# table: there an atomic is a memory access of its own (0.26-0.7x on CUDA, 0.6-0.8x on the CPU),
# where on a table the cache holds the pass is a launch more (1.1-1.4x).
_COUNTS_FROM_KEYS_FROM = 1 << 20


def hashed_occurrence_counts(keys: wp.array[wp.uint64] | wp.array[wp.int64]) -> wp.array[wp.int32]:
    """
    Occurrence count of every distinct 64-bit key, in no particular order.

    The counts of an open-addressing hash table, handed back as the table itself: one slot per
    table entry, holding how many keys landed in it, and zero for an empty slot. That
    answers any question about the *multiset* of counts -- is every key present exactly twice --
    without the sort and the host read of the distinct count that listing them needs.

    Parameters
    ----------
    keys
        ``(n,)`` ``wp.uint64`` or ``wp.int64`` keys, ``n <= 2**30``.

    Returns
    -------
    wp.array[wp.int32]
        ``(m,)`` per-slot counts, ``m`` between ``n`` and about ``4 * n``, on ``keys.device``. Their
        nonzero entries are the counts of the distinct keys; which slot holds which key is
        unspecified.

    See Also
    --------
    [`unique_1d`][ordito.grouping.unique_1d]

    Examples
    --------
    Key ``7`` occurs three times and key ``9`` once; the slots are unordered, so sort them:

    ```python
    import warp as wp

    import ordito as od

    keys = wp.array([7, 7, 9, 7], dtype=wp.uint64)
    counts = od.grouping.hashed_occurrence_counts(keys)
    print(sorted(count for count in counts.numpy().tolist() if count))  # [1, 3]
    ```
    """
    n = keys.size
    large = n >= _COUNTS_FROM_KEYS_FROM
    # A large table is filled to three quarters at most in place of a half: its size is its cost.
    mask = kernel_grouping.hash_table_mask((2 * n + 2) // 3 if large else n)
    # One slot past the table is the one key's that collides with the empty-slot sentinel; see
    # ``hash_insert``. The counts are the caller's, so the keys' table is an allocation of its own.
    slot_key = _launch.zeros(mask + 2, dtype=wp.int64, device=keys.device)
    slot_counts = _launch.zeros(mask + 2, dtype=wp.int32, device=keys.device)
    _launch.launch(
        (kernel_grouping.HASH_INSERT_REPEATS if large else kernel_grouping.HASH_INSERT)[wp.int64],
        dim=n,
        inputs=[keys.view(wp.int64), slot_key, slot_counts, wp.int32(mask)],
        device=keys.device,
    )
    if large:
        _launch.launch(
            kernel_grouping.COUNT_FIRST_ARRIVALS[wp.int64],
            dim=mask + 1,
            inputs=[slot_key, slot_counts],
            device=keys.device,
        )
    return slot_counts


@overload
def unique_rows(
    data: wp.array[wp.vec3],
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
) -> wp.array[wp.vec3]: ...
@overload
def unique_rows(
    data: wp.array[wp.vec3], *, return_inverse: Literal[True], return_counts: Literal[False] = False
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: wp.array[wp.vec3], *, return_inverse: Literal[False] = False, return_counts: Literal[True]
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: wp.array[wp.vec3], *, return_inverse: Literal[True], return_counts: Literal[True]
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32], wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dInt32,
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
) -> odt.Array2dInt32: ...
@overload
def unique_rows(
    data: odt.Array2dInt32, *, return_inverse: Literal[True], return_counts: Literal[False] = False
) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dInt32, *, return_inverse: Literal[False] = False, return_counts: Literal[True]
) -> tuple[odt.Array2dInt32, wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dInt32, *, return_inverse: Literal[True], return_counts: Literal[True]
) -> tuple[odt.Array2dInt32, wp.array[wp.int32], wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dFloat32,
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[False] = False,
) -> odt.Array2dFloat32: ...
@overload
def unique_rows(
    data: odt.Array2dFloat32,
    *,
    return_inverse: Literal[True],
    return_counts: Literal[False] = False,
) -> tuple[odt.Array2dFloat32, wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dFloat32,
    *,
    return_inverse: Literal[False] = False,
    return_counts: Literal[True],
) -> tuple[odt.Array2dFloat32, wp.array[wp.int32]]: ...
@overload
def unique_rows(
    data: odt.Array2dFloat32, *, return_inverse: Literal[True], return_counts: Literal[True]
) -> tuple[odt.Array2dFloat32, wp.array[wp.int32], wp.array[wp.int32]]: ...
def unique_rows(
    data: odt.ArrayNd, *, return_inverse: bool = False, return_counts: bool = False
) -> (
    odt.ArrayNd
    | tuple[odt.ArrayNd, wp.array[wp.int32]]
    | tuple[odt.ArrayNd, wp.array[wp.int32], wp.array[wp.int32]]
):
    """
    Find unique rows of a 2D Warp array (``numpy.unique`` along axis 0).

    Each row is hashed with [`hash_rows`][ordito.grouping.hash_rows], then deduplicated by one
    radix sort as in [`unique_1d`][ordito.grouping.unique_1d]. Unique rows are returned in
    sorted hash-key order; the representative row for each key is the first input
    row in that equivalence class.

    ``return_inverse`` maps each input row index to its slot in the sorted unique
    output. ``return_index`` is not supported.

    Parameters
    ----------
    data
        ``(n, w)`` ``int32`` or ``float32`` array, or ``(n,)`` ``wp.vec3`` array.
    return_inverse
        If ``True``, include the inverse mapping in the return tuple.
    return_counts
        If ``True``, include per-unique occurrence counts in the return tuple.

    Returns
    -------
    unique
        ``(n_unique, w)`` or ``(n_unique,)`` ``wp.vec3`` array on ``data.device``.
    inverse : wp.array[wp.int32], optional
        ``(n,)``, present if ``return_inverse=True``. ``inverse[i]`` indexes ``unique``.
    counts : wp.array[wp.int32], optional
        ``(n_unique,)``, present if ``return_counts=True``. Occurrences per ``unique`` row.

    Raises
    ------
    ValueError
        If ``data`` is not rank-2 ``int32``/``float32`` or rank-1 ``wp.vec3``.

    Examples
    --------
    Like ``numpy.unique(data, axis=0)``, except for the order of the unique rows:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([[1, 2], [3, 4], [1, 2]], dtype=wp.int32)
    unique, inverse, counts = od.grouping.unique_rows(rows, return_inverse=True, return_counts=True)
    print(unique.numpy().tolist())  # [[1, 2], [3, 4]]
    print(inverse.numpy().tolist())  # [0, 1, 0]
    print(counts.numpy().tolist())  # [2, 1]
    ```
    """
    device = data.device
    n = int(data.shape[0])
    is_vec3 = data.dtype == wp.vec3

    if n == 0:
        if is_vec3:
            empty_unique = _launch.empty(0, dtype=wp.vec3, device=device)
        else:
            # Same dtype check ``hash_rows`` performs on the non-empty path below, so a caller who
            # only ever exercises this function on empty input still gets the documented raise
            # rather than a silently wrong output dtype.
            odt.ensure_ndim(data, 2)
            if data.dtype == wp.int32:
                empty_unique = odt.empty_2d((0, int(data.shape[1])), wp.int32, device=device)
            elif data.dtype == wp.float32:
                empty_unique = odt.empty_2d((0, int(data.shape[1])), wp.float32, device=device)
            else:
                raise ValueError(f"unique_rows unsupported dtype {data.dtype}")
        empty_i32 = _launch.empty(0, dtype=wp.int32, device=device)
        return _pack_unique_result(
            empty_unique,
            inverse=empty_i32 if return_inverse else None,
            counts=empty_i32 if return_counts else None,
        )

    # The row keys and the identity payload go into the leading halves of the sort's double-width
    # buffers.
    keys, order = _launch.sort_buffers(n, wp.uint64, device)
    if data.dtype == wp.int32:
        odt.ensure_ndim(data, 2)
        rows = cast("odt.Array2dInt32", data)
        radix = _row_radix(rows, None, True)
        assert radix is not None  # resolved whenever ``n > 0``
        # Packed straight into the sort's buffers -- no key array to copy in -- and sorted over only
        # the bits ``radix ** width`` needs rather than all 64.
        _launch.launch(
            kernel_grouping.pack_indices_and_order,
            dim=n,
            inputs=[rows, wp.uint64(radix), keys, order],
            device=device,
        )
        end_bit = _launch.key_bits(radix ** int(rows.shape[1]))
    else:
        row_keys = hash_rows(data)
        _launch.launch(
            kernel_grouping.KEYS_AND_IDENTITY[wp.uint64],
            dim=n,
            inputs=[row_keys, keys, order],
            device=device,
        )
        end_bit = None

    if not is_vec3:
        odt.ensure_ndim(data, 2)
    # Each class's first row is written into the result by the emit itself.
    emitted = _unique_sorted_rows(keys, order, data, end_bit, return_inverse, return_counts)
    if emitted is not None:
        return _pack_unique_result(emitted[0], inverse=emitted[1], counts=emitted[2])
    # A strided table, or a width with no vector view, is gathered as it is.
    inverse, first_idx, counts = _unique_keys_core(keys, order, end_bit, return_counts)
    unique_rows_out = gather(data, first_idx)
    return _pack_unique_result(
        unique_rows_out, inverse=inverse if return_inverse else None, counts=counts
    )


@overload
def unique_faces(
    faces: wp.array[wp.int32],
    *,
    return_inverse: Literal[False] = False,
    max_index: int | None = None,
) -> wp.array[wp.int32]: ...
@overload
def unique_faces(
    faces: wp.array[wp.int32], *, return_inverse: Literal[True], max_index: int | None = None
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]: ...
def unique_faces(
    faces: wp.array[wp.int32], *, return_inverse: bool = False, max_index: int | None = None
) -> wp.array[wp.int32] | tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Find unique triangular faces up to vertex permutation (orientation-agnostic).

    Two faces are equal when they share the same three vertices regardless of order. Each
    face's indices are sorted before deduplication; the representative returned for a class is
    the first occurring face, with its original vertex order preserved.

    Parameters
    ----------
    faces
        ``(3 * n_faces,)`` flat triangle index buffer (common 1D format).
    return_inverse
        If ``True``, also return the inverse mapping from each input face to its slot in the
        unique output.
    max_index
        Exclusive upper bound on every vertex index, typically the vertex count. When given it is
        trusted rather than checked, which skips the range-checking reduction over ``faces`` and
        its host readback -- only pass it where the bound holds by construction, since a bound
        below the true maximum makes distinct faces collide silently. When ``None`` (default) the
        indices are validated and the bound inferred from them.

    Returns
    -------
    unique_faces : wp.array[wp.int32]
        ``(3 * n_unique,)`` flat buffer of the ``n_unique`` unique faces.
    inverse : wp.array[wp.int32], optional
        ``(n_faces,)``, present if ``return_inverse=True``; ``inverse[i]`` is the unique
        slot of input face ``i``.

    Raises
    ------
    ValueError
        If ``max_index`` is not positive, or -- when it is ``None`` -- if ``faces`` holds a negative
        index.

    Examples
    --------
    The second face is the first with its corners rotated, and the first keeps its winding:

    ```python
    import warp as wp

    import ordito as od

    faces = wp.array([0, 1, 2, 2, 0, 1, 1, 2, 3], dtype=wp.int32)
    unique, inverse = od.grouping.unique_faces(faces, return_inverse=True)
    print(unique.numpy().tolist())  # [0, 1, 2, 1, 2, 3]
    print(inverse.numpy().tolist())  # [0, 0, 1]
    ```
    """
    if max_index is not None and max_index <= 0:
        raise ValueError(f"max_index must be positive, got {max_index}")
    device = faces.device
    n_faces = faces.size // 3
    if n_faces == 0:
        empty_faces = _launch.empty(0, dtype=wp.int32, device=device)
        if return_inverse:
            return empty_faces, _launch.empty(0, dtype=wp.int32, device=device)
        return empty_faces

    if max_index is None:
        # Sorting a face's corners does not change the buffer's extremes, so the range check and
        # the inferred radix read the input directly. The reduction ends in a host readback.
        max_index = checked_index_bound(*index_extrema(faces), "faces")
    # The orientation-free face keys and the identity payload, written straight into the leading
    # halves of the radix sort's double-width buffers.
    keys, order = _launch.sort_buffers(n_faces, wp.uint64, device)
    _launch.launch(
        kernel_grouping.pack_sorted_face_keys_and_order,
        dim=n_faces,
        inputs=[faces, wp.uint64(max_index), keys, order],
        device=device,
    )
    # Not ``unique_rows`` on the sorted rows: that would return the sorted rows, an answer this
    # function has no use for -- the emit copies each class's first *unsorted* face instead, to keep
    # the representative's original winding. Three sorted indices below ``max_index`` pack below
    # ``max_index ** 3``.
    end_bit = _launch.key_bits(max_index**3)
    emitted = _unique_sorted_rows(
        keys, order, faces.reshape((-1, 3)), end_bit, return_inverse, False
    )
    assert emitted is not None  # a contiguous ``(n_faces, 3)`` ``int32`` table has its view
    unique_faces_out = emitted[0].reshape((-1,))
    inverse = emitted[1]
    if return_inverse:
        assert inverse is not None
        return unique_faces_out, inverse
    return unique_faces_out


def _unique_keys_core(
    keys: wp.array[wp.uint64], order: wp.array[wp.int32], end_bit: int | None, return_counts: bool
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32] | None]:
    """
    Shared core of [`unique_rows`][ordito.grouping.unique_rows]: dedup row keys, find first index.

    ``keys`` / ``order`` are the sort's double-width buffers, their leading halves holding the row
    keys and the identity permutation. Returns ``(inverse, first_idx, counts)``: ``unique_1d``'s
    sorted path, which reads each class's first occurrence off its stable sort in the launch that
    writes the inverse -- no ``first_occurrence_indices`` scatter after it -- and writes no unique
    key buffer, since [`unique_rows`][ordito.grouping.unique_rows] gathers ``data`` itself by
    ``first_idx``. Requires at least one row.
    """
    n = keys.size // 2
    _unique, inverse, counts, first_idx = _unique_sorted_runs(
        keys, order, n, False, True, return_counts, True, end_bit
    )
    assert inverse is not None
    assert first_idx is not None
    return inverse, first_idx, counts


def _unique_sorted_runs(
    keys: wp.array[Any],
    order: wp.array[wp.int32],
    n: int,
    return_values: bool,
    return_inverse: bool,
    return_counts: bool,
    return_first: bool,
    end_bit: int | None,
) -> tuple[
    wp.array[Any] | None,
    wp.array[wp.int32] | None,
    wp.array[wp.int32] | None,
    wp.array[wp.int32] | None,
]:
    """
    Sort the double-width ``keys`` / ``order`` buffers and emit their runs of equal keys.

    The leading ``n`` entries of each hold the keys and the identity permutation. Returns
    ``(unique, inverse, counts, first)``, each ``None`` unless asked for; ``first`` is
    [`first_occurrence_indices`][ordito.grouping.first_occurrence_indices] of the inverse, read off
    the stable sort. The run marks and their scan live in the payload's upper half, which is free
    scratch once the sort has run. A producer that can write its keys straight into the sort's
    buffers (``unique_faces``) skips ``_unique_sorted``'s copy. ``n > 0``.
    """
    device = keys.device
    dtype = keys.dtype
    ranks, n_unique = _sorted_run_ranks(keys, order, n, end_bit)
    unique_values = _launch.empty(n_unique, dtype=dtype, device=device) if return_values else None
    unique_keys = unique_values
    if dtype in _FLOAT_KEY_BITS:
        dtype = _FLOAT_KEY_BITS[dtype]
        keys = keys.view(dtype)
        unique_keys = None if unique_values is None else unique_values.view(dtype)
    inverse = _launch.empty(n, dtype=wp.int32, device=device) if return_inverse else None
    first = _launch.empty(n_unique, dtype=wp.int32, device=device) if return_first else None
    # Each run's first position stores its length in the emit pass itself, so the counts take no
    # fill.
    counts = _launch.empty(n_unique, dtype=wp.int32, device=device) if return_counts else None
    _launch.launch(
        kernel_grouping.EMIT_SORTED_UNIQUE[dtype],
        dim=n,
        inputs=[keys, order, ranks, unique_keys, inverse, None, counts, first],
        device=device,
    )
    return unique_values, inverse, counts, first


def _sorted_run_ranks(
    keys: wp.array[Any], order: wp.array[wp.int32], n: int, end_bit: int | None
) -> tuple[wp.array[wp.int32], int]:
    """
    Sort the double-width ``keys`` / ``order`` buffers; return each sorted position's run rank.

    ``ranks[i] - 1`` is the unique index of sorted position ``i``: the inclusive scan of the run
    starts, marked into the payload's upper half (free scratch once the sort has run) and scanned
    there in place. The distinct count comes back with it, since it sizes every output. ``n > 0``.
    """
    _launch.radix_sort_pairs(keys, order, count=n, end_bit=end_bit)
    ranks = _launch.view(order, n, 2 * n)
    if keys.dtype in _FLOAT_KEY_BITS:
        keys = keys.view(_FLOAT_KEY_BITS[keys.dtype])
    _launch.launch(
        kernel_grouping.MARK_SORTED_RUN_STARTS[keys.dtype],
        dim=n,
        inputs=[keys, ranks],
        device=keys.device,
    )
    _launch.array_scan(ranks, ranks, inclusive=True)
    # The distinct count sizes the outputs.
    return ranks, int(read_scalar(order, 2 * n - 1))


def _unique_sorted_rows(
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    rows: wp.array[Any],
    end_bit: int | None,
    return_inverse: bool,
    return_counts: bool,
) -> tuple[wp.array[Any], wp.array[wp.int32] | None, wp.array[wp.int32] | None] | None:
    """
    ``(unique_rows, inverse, counts)`` of ``rows`` from their keys in the sort's buffers.

    ``keys`` / ``order`` are the double-width sort buffers, their leading halves holding one key
    per row of ``rows`` and the identity permutation. One emit writes the inverse, the counts and,
    at every run's first sorted position, that class's first row straight into the result, so no
    first-occurrence table is built for a gather to read. ``inverse`` / ``counts`` are ``None``
    unless asked for. ``None``, before anything is launched, when ``rows`` has no integer-vector
    view (``_row_vectors``). ``n > 0``.
    """
    row_vectors = _row_vectors(rows)
    if row_vectors is None:
        return None
    device = keys.device
    n = keys.size // 2
    ranks, n_unique = _sorted_run_ranks(keys, order, n, end_bit)
    unique = _launch.empty((n_unique, *rows.shape[1:]), dtype=rows.dtype, device=device)
    unique_vectors = _row_vectors(unique)
    assert unique_vectors is not None  # the same row type as ``rows``, freshly allocated
    inverse = _launch.empty(n, dtype=wp.int32, device=device) if return_inverse else None
    counts = _launch.empty(n_unique, dtype=wp.int32, device=device) if return_counts else None
    _launch.launch(
        kernel_grouping.EMIT_SORTED_UNIQUE_ROWS[row_vectors.dtype],
        dim=n,
        inputs=[keys, order, ranks, row_vectors, inverse, counts, unique_vectors],
        device=device,
    )
    return unique, inverse, counts


def _row_vectors(rows: wp.array[Any]) -> wp.array[Any] | None:
    """
    ``rows`` viewed as one integer vector per row, or ``None`` where no such view exists.

    A contiguous ``(n, w)`` table of a four-byte dtype, or an ``(n,)`` ``wp.vec3`` array, of a
    width ``kernels/grouping.ROW_VECTOR_DTYPES`` covers; a strided table or another width has none.
    """
    if rows.dtype == wp.vec3:
        rows = rows.view(wp.float32)
    if (
        not rows.is_contiguous
        or rows.ndim != 2
        or wp.types.type_size_in_bytes(rows.dtype) != 4
        or int(rows.shape[1]) not in kernel_grouping.ROW_VECTOR_DTYPES
    ):
        return None
    return rows.view(kernel_grouping.ROW_VECTOR_DTYPES[int(rows.shape[1])])


def first_occurrence_indices(
    inverse: wp.array[wp.int32], n_unique: int | None = None
) -> wp.array[wp.int32]:
    """
    Index of the first element of each equivalence class in an ``inverse`` map.

    The representative-picking half of every deduplication in this package: given the
    ``inverse`` that ``unique_1d`` / ``unique_rows`` return, produce for each class the smallest
    input index belonging to it. Gathering any per-element payload by the result yields one
    representative per class, taken from its **first** occurrence -- which is what makes
    ``unique_faces`` keep the original winding and ``edges_unique`` keep the first-seen edge.

    Parameters
    ----------
    inverse
        ``(n,)`` map from each element to its class slot, as returned by
        [`unique_1d`][ordito.grouping.unique_1d] or
        [`unique_rows`][ordito.grouping.unique_rows].
    n_unique
        Number of classes (the output length). Defaults to ``int(reduce.max(inverse)) + 1``,
        which costs a device reduction **and** a host synchronization; pass it whenever the
        caller already knows it. It is almost always a ``.shape[0]`` the caller is holding --
        the length of the unique array that came back beside ``inverse``.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_unique,)`` array whose entry ``c`` is ``min{i : inverse[i] == c}``. A class with
        no member (only reachable when ``n_unique`` is passed too large) holds the sentinel ``n``.

    See Also
    --------
    [`unique_rows`][ordito.grouping.unique_rows]
    [`unique_1d`][ordito.grouping.unique_1d]
    [`gather`][ordito.array.gather]
        The companion step: gather the payload by these indices to get the representatives.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    inverse = wp.array([2, 0, 1, 2, 0], dtype=wp.int32)
    first = od.grouping.first_occurrence_indices(inverse, n_unique=3)
    print(first.numpy().tolist())  # [1, 2, 0]
    ```
    """
    device = inverse.device
    n = inverse.size
    if n_unique is None:
        n_unique = index_extrema(inverse)[1] + 1 if n > 0 else 0
    first = _launch.full(n_unique, n, dtype=wp.int32, device=device)
    if n > 0 and n_unique > 0:
        _launch.launch(
            kernel_grouping.scatter_first_occurrence, dim=n, inputs=[inverse, first], device=device
        )
    return first


@overload
def hash_rows(data: wp.array[wp.vec3]) -> wp.array[wp.uint64]: ...
@overload
def hash_rows(data: odt.Array2dInt32) -> wp.array[wp.uint64]: ...
@overload
def hash_rows(data: odt.Array2dFloat32) -> wp.array[wp.uint64]: ...
def hash_rows(
    data: wp.array[wp.vec3] | odt.Array2dInt32 | odt.Array2dFloat32,
) -> wp.array[wp.uint64]:
    """
    Pack each row of a 2D or ``wp.vec3`` array into a single ``uint64`` key.

    Dispatches to [`hash_vector_rows`][ordito.grouping.hash_vector_rows] for ``wp.vec3``
    (including ``float32`` arrays with width 3) or
    [`hash_indices_rows`][ordito.grouping.hash_indices_rows] for ``int32`` rows.

    Parameters
    ----------
    data
        ``(n, w)`` ``int32`` or ``float32`` array, or ``(n,)`` ``wp.vec3`` array.

    Returns
    -------
    wp.array[wp.uint64]
        ``(n,)`` array on ``data.device`` with one packed key per row.

    Raises
    ------
    ValueError
        If ``data`` has an unsupported dtype or shape.

    Examples
    --------
    Equal rows pack to equal keys:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([[1, 2], [3, 4], [1, 2]], dtype=wp.int32)
    keys = od.grouping.hash_rows(rows).numpy().tolist()
    print(keys[0] == keys[2], keys[0] == keys[1])  # True False
    ```
    """
    if data.dtype == wp.vec3:
        return hash_vector_rows(cast("wp.array[wp.vec3]", data))
    odt.ensure_ndim(data, 2)
    if data.dtype == wp.int32:
        return hash_indices_rows(cast("odt.Array2dInt32", data))
    if data.dtype == wp.float32:
        if int(data.shape[1]) != 3:
            raise ValueError("float32 hash_rows currently requires width 3")
        # The ``(n, 3)`` rows *are* ``wp.vec3`` values in memory, so a zero-copy view reads them
        # as such; a strided table, which a view cannot retype, is made contiguous first.
        rows = data if data.is_contiguous else _launch.clone(data)
        return hash_vector_rows(rows.view(wp.vec3))
    raise ValueError(f"hash_rows unsupported dtype {data.dtype}")


def hash_vector_rows(data: wp.array[wp.vec3], epsilon: float = 0.0) -> wp.array[wp.uint64]:
    """
    Pack each ``wp.vec3`` row into a single ``uint64`` key.

    Two schemes, selected by ``epsilon``:

    - ``epsilon > 0.0`` — an **absolute** tolerance. Each coordinate is snapped to a multiple of
      ``epsilon`` measured from the data's own minimum corner, and the resulting integer row is
      packed via [`hash_indices_rows`][ordito.grouping.hash_indices_rows]. Equal keys mean the rows
      landed in the same grid cell. Snapping relative to the minimum corner rather than to the
      coordinate origin is what lets negative coordinates work at all, and it keeps the scaled
      values at the size of the data's extent, where ``float32`` still resolves ``epsilon``.
    - ``epsilon == 0.0`` — a **relative** bucket. Each coordinate's ``float32`` bits are
      right-shifted by 11, so a key names an interval roughly ``2 ** -12`` (about ``2.4e-4``) wide
      relative to the coordinate's own magnitude. This is *not* an equality test in either
      direction, and callers that need one should pass an explicit ``epsilon``: see Notes.

    Parameters
    ----------
    data
        ``(n,)`` device array of values.
    epsilon
        Uniqueness tolerance. ``0`` uses the relative bit-truncation bucket; positive values snap
        coordinates to ``round(v / epsilon)`` before packing.

    Returns
    -------
    wp.array[wp.uint64]
        ``(n,)`` array on ``data.device`` with one packed key per row.

    Raises
    ------
    ValueError
        If ``data`` is not a ``wp.array[wp.vec3]``.

    Notes
    -----
    Both schemes quantize, so both split a pair that straddles a cell boundary no matter how close
    the two values are. For ``epsilon > 0`` the packing is additionally injective only while
    ``radix ** 3`` fits a ``uint64``, where ``radix`` is the widest per-axis extent in cells; beyond
    that the row keys wrap and behave as a hash with a small collision probability rather than an
    exact cell identity. The relative scheme additionally:

    - **collides distinct coordinates** that share a bucket — ``1.0`` and ``1.000244`` produce the
      same key, so a mesh whose vertex spacing is below ``2.4e-4`` relative is merged too
      aggressively;
    - has *unbounded* resolution approaching zero, so ``+1e-6`` and ``-1e-6`` are thousands of
      buckets apart (correct — they are distinct points), but so are ``+1e-40`` and ``-1e-40``,
      which for most purposes are the same point. Only ``+0.0`` and ``-0.0`` are folded together,
      because IEEE-754 defines them as equal.

    Neither is a defect of the packing so much as the nature of a fixed-width key; pass an explicit
    ``epsilon`` when the tolerance has to be one you chose.

    See Also
    --------
    [`hash_indices_rows`][ordito.grouping.hash_indices_rows]
    [`hash_rows`][ordito.grouping.hash_rows]

    Examples
    --------
    With ``epsilon=0.01`` the first two points share a grid cell; without it they do not:

    ```python
    import warp as wp

    import ordito as od

    points = wp.array([[0.0, 0.0, 0.0], [0.001, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=wp.vec3)
    keys = od.grouping.hash_vector_rows(points, epsilon=0.01).numpy().tolist()
    print(keys[0] == keys[1], keys[1] == keys[2])  # True False
    keys = od.grouping.hash_vector_rows(points).numpy().tolist()
    print(keys[0] == keys[1])  # False
    ```
    """
    if data.dtype != wp.vec3:
        raise ValueError(f"data must be a wp.array[wp.vec3], got wp.array[{data.dtype}]")
    n = data.size
    if epsilon > 0.0:
        if n == 0:
            return _launch.empty(0, dtype=wp.uint64, device=data.device)
        # `hash_indices_rows` packs each row as digits in a positive radix, so negative cell indices
        # -- which every mesh spanning the origin produces -- cannot be packed. Snapping relative to
        # the data's own minimum corner makes them non-negative *by construction*: subtracting the
        # true minimum cannot give a negative result, so no validation pass or shift is needed. The
        # bounds also supply the radix, and doing it per component keeps that radix as small as the
        # widest single extent rather than the whole diagonal, which matters because the row packing
        # is only injective while ``radix ** 3`` fits a ``uint64``. The box and the radix stay on
        # the device, the radix in the two slots past the box's six, so nothing is read back.
        device = data.device
        corners = _launch.full(8, math.inf, dtype=wp.float32, device=device)
        radix = _launch.alias(corners, wp.uint64, 24, 1)
        _launch.launch(
            kernel_reduce.minmax_vec3_chunked,
            dim=kernel_reduce.chunks_1d(n),
            inputs=[data, corners],
            device=device,
        )
        _launch.launch(
            kernel_grouping.vec3_cell_radix,
            dim=1,
            inputs=[corners, wp.float64(epsilon), wp.float64(_RADIX_SLACK), radix],
            device=device,
        )
        # Each vertex is rounded and packed in one pass; no ``(n, 3)`` cell table is written.
        hashes = _launch.empty(n, dtype=wp.uint64, device=device)
        _launch.launch(
            kernel_grouping.round_pack_vec3,
            dim=n,
            inputs=[data, corners, wp.float32(1.0 / epsilon), radix, hashes],
            device=device,
        )
        return hashes
    hashes = _launch.empty(data.size, dtype=wp.uint64, device=data.device)
    _launch.map(kernel_grouping.pack_vec3, data, out=hashes)
    return hashes


def hash_indices_rows(
    data: odt.Array2dInt32, max_index: int | None = None, *, validate: bool = True
) -> wp.array[wp.uint64]:
    """
    Pack each row of non-negative ``int32`` values into a single ``uint64`` key.

    Each row is treated as digits in base ``max_index`` (or ``max(data)+1`` when
    ``max_index`` is omitted) and combined into one integer key per row. A global
    min/max over ``data`` (via ``ordito.reduce.minmax``) validates the range and
    supplies the radix when it is inferred.

    Parameters
    ----------
    data
        ``(n, w)`` device array; every entry must be non-negative. If
        ``max_index`` is given, every entry must satisfy ``entry < max_index``.
    max_index
        Optional exclusive upper bound on entries and radix for packing; must be
        positive when provided. If ``None``, set to ``max(data) + 1`` after validation -- or, when
        ``validate`` is ``False`` and ``data`` has at most two columns, to
        [`constants.INDEX_RADIX_PAIR`][ordito.constants.INDEX_RADIX_PAIR], which bounds every
        ``int32`` and so needs no reduction at all.
    validate
        When ``True`` (default), a ``ordito.reduce.minmax`` over ``data`` checks that entries are
        non-negative and below ``max_index``. That reduction ends in a host readback, which
        serialises the device pipeline — measurably so when this is called once per pass inside a
        remeshing loop. Pass ``False``, together with an explicit ``max_index``, to skip it when the
        bound is already guaranteed by construction (mesh edge rows are built from face indices, so
        they are non-negative and below the vertex count by definition).

        For a row of **two** columns ``max_index`` may then be left ``None`` as well, which packs
        against [`constants.INDEX_RADIX_PAIR`][ordito.constants.INDEX_RADIX_PAIR] and removes the
        bound-inferring reduction too -- the right spelling wherever the count exists only to be
        this radix. It is not available for a wider row, whose radix has to keep ``radix ** w``
        inside a ``uint64``.

        **A caller that derived its ``max_index`` from
        [`index_bound`][ordito.array.index_bound] has *not* thereby made this
        redundant.** ``index_bound`` is a ``max`` reduction; the validation is a ``minmax``, and
        it is the ``min`` half -- the negative-index guard -- that has no counterpart above it, so
        skipping it would turn a malformed face buffer from a raise into a silently wrong
        grouping. So ``edges.edges_unique`` validates by default, and the callers that pass
        ``False`` are the ones whose bound *and* non-negativity are structural.

    Returns
    -------
    wp.array[wp.uint64]
        ``(n,)`` array on ``data.device`` with one packed key per row.

    Raises
    ------
    ValueError
        If ``max_index`` is not positive, if ``validate=False`` is passed without a ``max_index``
        for a row of more than two columns, or -- when validating -- if ``data`` is negative or
        reaches ``max_index``.

    Warnings
    --------
    ``validate=False`` with a ``max_index`` smaller than the true maximum silently produces
    colliding keys, and therefore wrong groupings, rather than raising. Only use it where the bound
    is structurally guaranteed.

    The mixed-radix key is injective only while ``max_index ** w`` fits a ``uint64``; past that the
    positional sum wraps and equal keys no longer imply equal rows. Two 32-bit columns always fit,
    but three columns need ``max_index <= 2 ** (64 / 3)``, about ``2.6e6``. Beyond that the keys
    degrade from an exact row identity into a hash whose collision probability grows with the square
    of the row count -- around ``2e-5`` for 28M rows at a radix of ``1.4e7``. This is deliberately
    not validated: raising would reject meshes that group correctly in practice.

    See Also
    --------
    [`hash_vector_rows`][ordito.grouping.hash_vector_rows]
    [`hash_rows`][ordito.grouping.hash_rows]

    Examples
    --------
    Each row is the digits of its key in base ``max_index``, first column lowest
    (``1 + 2 * 3 == 7``), so a reversed row packs to a different key:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([[1, 2], [2, 1], [1, 2]], dtype=wp.int32)
    print(od.grouping.hash_indices_rows(rows, 3).numpy().tolist())  # [7, 5, 7]
    ```
    """
    odt.ensure_ndim(data, 2, dtype=wp.int32)
    n = int(data.shape[0])
    max_index = _row_radix(data, max_index, validate)
    hashes = _launch.empty(n, dtype=wp.uint64, device=data.device)
    if n > 0:
        assert max_index is not None  # set by the bound above whenever ``n > 0``
        _launch.launch(
            kernel_grouping.pack_indices,
            dim=n,
            inputs=[data, wp.uint64(max_index), hashes],
            device=data.device,
        )
    return hashes


def _row_radix(data: odt.Array2dInt32, max_index: int | None, validate: bool) -> int | None:
    """
    Return the radix [`hash_indices_rows`][ordito.grouping.hash_indices_rows] packs ``data`` by.

    Validates ``max_index`` and, with ``validate``, the data's range. ``None`` only for an empty
    ``data`` with no bound given.
    """
    n = int(data.shape[0])
    if max_index is not None and max_index <= 0:
        raise ValueError(f"max_index must be positive, got {max_index}")
    width = int(data.shape[1])
    if not validate:
        if max_index is None:
            if width > 2:
                raise ValueError(
                    "validate=False requires an explicit max_index (the radix to use) for a row "
                    f"wider than two columns, got width {width}."
                )
            # Two columns need no bound at all: every ``int32`` reinterpreted as ``uint32`` is
            # below ``INDEX_RADIX_PAIR``, so packing against it is injective without reducing the
            # data, and it orders rows exactly as a tighter radix would.
            max_index = INDEX_RADIX_PAIR
    elif n > 0:
        # The min/max is a device reduction with a host readback, so it serialises the pipeline.
        # It is unavoidable when the radix has to be inferred, and skippable via validate=False
        # when the caller already knows the bound. Skipped for an empty ``data`` -- there is
        # nothing to validate, and ``reduce.minmax`` itself raises on an empty array.
        max_index = checked_index_bound(*index_extrema(data), "data", max_index, "max_index")
    return max_index


def sorted_undirected_edge_keys(edges: odt.Array2dInt32, n_vertices: int) -> wp.array[wp.uint64]:
    """
    Sorted packed keys of an undirected edge set, for binary-search membership testing.

    Each row packs to the same key regardless of which endpoint comes first, so a halfedge's own
    ``(origin, destination)`` key -- built the same way from either order -- can be tested for
    membership against the result with a binary search, without caring which order a caller's row
    was given in.

    Parameters
    ----------
    edges
        ``(k, 2)`` vertex-index pairs, in either order per row.
    n_vertices
        Total vertex count, used as the packing radix.

    Returns
    -------
    wp.array[wp.uint64]
        ``(k,)`` sorted keys on ``edges.device``. Empty when ``edges`` is empty.

    Examples
    --------
    Each edge packs as ``min + max * n_vertices``, so ``[2, 0]`` and ``[0, 2]`` share a key:

    ```python
    import warp as wp

    import ordito as od

    edges = wp.array([[2, 0], [0, 1], [1, 2]], dtype=wp.int32)
    keys = od.grouping.sorted_undirected_edge_keys(edges, 3)
    reversed_keys = od.grouping.sorted_undirected_edge_keys(wp.array([[0, 2]], dtype=wp.int32), 3)
    print(keys.numpy().tolist())  # [3, 6, 7]
    print(reversed_keys.numpy().tolist())  # [6]
    ```
    """
    device = edges.device
    n_edges = int(edges.shape[0])
    if n_edges == 0:
        return _launch.empty(0, dtype=wp.uint64, device=device)
    # The keys are packed straight into the leading half of the radix sort's double-width buffer,
    # and the payload the sort insists on is left uninitialized: nothing reads the permutation, so
    # seeding it with an identity (``sort_and_argsort``) and staging the keys in a buffer of their
    # own would be an allocation, a fill and a copy for an answer that is thrown away. Not
    # ``_launch.sort_buffers``: one allocation for both would save one, but the returned key view
    # would then hold the payload alive with it, 1.5x the bytes the answer needs.
    keys = _launch.empty(2 * n_edges, dtype=wp.uint64, device=device)
    _launch.launch(
        kernel_grouping.pack_undirected_edge_keys,
        dim=n_edges,
        inputs=[edges, wp.uint64(n_vertices), keys],
        device=device,
    )
    # Every key is below ``n_vertices ** 2``, so the sort orders only that many low bits.
    _launch.radix_sort_pairs(
        keys,
        _launch.empty(2 * n_edges, dtype=wp.int32, device=device),
        count=n_edges,
        end_bit=_launch.key_bits(n_vertices * n_vertices),
    )
    return _launch.view(keys, 0, n_edges)


def _pack_unique_result(
    unique: odt.ArrayNd,
    *,
    inverse: wp.array[wp.int32] | None = None,
    counts: wp.array[wp.int32] | None = None,
) -> (
    odt.ArrayNd
    | tuple[odt.ArrayNd, wp.array[wp.int32]]
    | tuple[odt.ArrayNd, wp.array[wp.int32], wp.array[wp.int32]]
):
    """Assemble the ``(unique[, inverse][, counts])`` return tuple shared by the unique_* family."""
    if inverse is not None and counts is not None:
        return unique, inverse, counts
    if inverse is not None:
        return unique, inverse
    if counts is not None:
        return unique, counts
    return unique
