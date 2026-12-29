"""NumPy-style structural and elementwise ops on Warp arrays (ranges, gather, sort, masks)."""

from __future__ import annotations

import itertools
import math
import weakref
from collections.abc import Sequence
from typing import Any, TypeVar, cast

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito._common import (
    checked_index_bound,
    csr_by_rows,
    csr_table_by_rows,
    index_extrema,
    read_array,
    read_scalar,
    read_values,
    require_same_device,
    scan_count,
    sort_row_keys,
)
from ordito.constants import ALLCLOSE_ATOL, ALLCLOSE_RTOL, TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import scatter as kernel_scatter

DType = TypeVar("DType")
_ArrayT = TypeVar("_ArrayT", bound="odt.ArrayNd")
# The radix-sortable arrays. Bounded rather than constrained (``wp.Scalar``), so a caller holding a
# union of dtypes gets that union back.
_SortableArrayT = TypeVar("_SortableArrayT", bound="odt.ArrayNdScalar")


# Use a direct-index membership table when the value *span* (max - min + 1, over both inputs) is at
# most this multiple of |test_elements|.
_ISIN_MASK_SIZE_FACTOR = 8

# Row width up to which [`sort_rows`][ordito.array.sort_rows] uses a per-row insertion sort instead
# of a segmented radix sort. Comfortably above every in-library row width (edges 2, corners 3).
SORT_ROWS_INSERTION_MAX_COLS = 8


def arange(
    start: int, stop: int | None = None, step: int = 1, *, device: wp.DeviceLike
) -> wp.array[wp.int32]:
    """
    Evenly spaced integers over the half-open interval ``[start, stop)`` (``numpy.arange``).

    Called with a varying number of positional arguments, exactly as [`numpy.arange`][]:
    ``arange(stop, device=...)`` runs from ``0``, ``arange(start, stop, device=...)`` from
    ``start``, and ``arange(start, stop, step, device=...)`` spaces the values by ``step``. A
    ``step`` may be negative, in which case the interval runs downwards.

    Parameters
    ----------
    start
        Start of the interval, included. Read as ``stop`` when ``stop`` is omitted, in which case
        the interval starts at ``0``.
    stop
        End of the interval, excluded.
    step
        Spacing between consecutive values, so ``out[i + 1] - out[i] == step``. Must be non-zero.
    device
        Warp device for the result. Keyword-only, unlike the first three, so the positional
        arguments stay [`numpy.arange`][]'s; required, because nothing in this package allocates
        onto Warp's ambient current device.

    Returns
    -------
    wp.array[wp.int32]
        ``(n,)`` values on ``device``, ``n = max(0, ceil((stop - start) / step))``.

    Raises
    ------
    ValueError
        If ``step`` is zero, or the first or last value does not fit in ``int32``.

    Notes
    -----
    There is no ``dtype`` argument, which is the one place this departs from [`numpy.arange`][]'s
    signature. Every index buffer in this package is ``int32``, so a second width has no caller,
    and registering the kernel overloads for widths nothing reaches would cost compile time on
    every rebuild. The range check above is what stands in for choosing a wider dtype: a range
    that does not fit raises rather than silently wrapping.

    See Also
    --------
    [`arange_repeat`][ordito.array.arange_repeat]
        The same range with each value repeated a fixed number of times.
    [`numpy.arange`][]

    Examples
    --------
    Mirrors [`numpy.arange`][], with one, two or three positional arguments:

    ```python
    import warp as wp

    import ordito as od

    device = wp.get_device()
    print(od.array.arange(5, device=device).numpy().tolist())  # [0, 1, 2, 3, 4]
    print(od.array.arange(2, 11, 3, device=device).numpy().tolist())  # [2, 5, 8]
    print(od.array.arange(3, 0, -1, device=device).numpy().tolist())  # [3, 2, 1]
    ```
    """
    if stop is None:
        start, stop = 0, start
    if step == 0:
        raise ValueError("step must be non-zero")
    # ``ceil((stop - start) / step)`` in integers, correct for either sign of ``step``: Python's
    # ``//`` floors, so negating both sides of the division ceils.
    n = max(0, -((start - stop) // step))
    if n > 0:
        _check_int32_fits(start, "start")
        _check_int32_fits(start + (n - 1) * step, "stop")
    out = _launch.empty(n, dtype=wp.int32, device=device)
    if n == 0:
        return out
    if start == 0 and step == 1:
        _launch.launch(kernel_array.ARANGE[wp.int32], dim=n, inputs=[out], device=device)
    else:
        _launch.launch(
            kernel_array.ARANGE_AFFINE[wp.int32],
            dim=n,
            inputs=[wp.int32(start), wp.int32(step), out],
            device=device,
        )
    return out


def arange_repeat(count: int, repeats: int, device: wp.DeviceLike) -> wp.array[wp.int32]:
    """
    Fill ``out[i] = i // repeats`` (``numpy.repeat`` of an index range).

    Parameters
    ----------
    count
        Number of elements; must be non-negative.
    repeats
        How many consecutive entries share an index; must be positive.
    device
        Warp device for the result.

    Returns
    -------
    wp.array[wp.int32]
        ``(count,)`` array on ``device``.

    Raises
    ------
    ValueError
        If ``count`` is negative, ``repeats`` is not positive, or the largest value does not fit
        in ``int32``.

    See Also
    --------
    [`arange`][ordito.array.arange]
        The range this repeats, and whose ``Notes`` explain why neither takes a ``dtype``.
    [`numpy.repeat`][]

    Examples
    --------
    The first ``count`` entries of ``numpy.repeat(numpy.arange(n), repeats)``:

    ```python
    import warp as wp

    import ordito as od

    indices = od.array.arange_repeat(7, 3, wp.get_device())
    print(indices.numpy().tolist())  # [0, 0, 0, 1, 1, 1, 2]
    ```
    """
    if count < 0:
        raise ValueError(f"count must be non-negative, got {count}")
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}")
    if count > 0:
        _check_int32_fits((count - 1) // repeats, "count // repeats")
    out = _launch.empty(count, dtype=wp.int32, device=device)
    if count > 0:
        _launch.launch(
            kernel_array.ARANGE_REPEAT[wp.int32],
            dim=count,
            inputs=[wp.int32(repeats), out],
            device=device,
        )
    return out


def sort_pair_indices(n: int, fill_value: int, device: wp.DeviceLike) -> wp.array[wp.int32]:
    """
    Fill ``[0, 1, ..., n-1, fill_value, ..., fill_value]`` (length ``2 * n``).

    The payload buffer ``warp.utils.radix_sort_pairs`` wants: the first half seeded with the
    identity permutation, the second half (its scratch) filled with a padding value.

    Parameters
    ----------
    n
        Number of real entries; the result has length ``2 * n``.
    fill_value
        Padding written into the upper half.
    device
        Warp device for the result.

    Returns
    -------
    wp.array[wp.int32]
        ``(2 * n,)`` array on ``device``.

    Raises
    ------
    ValueError
        If ``n`` is negative, or ``n - 1`` / ``fill_value`` does not fit in ``int32``.

    See Also
    --------
    [`sort_and_argsort`][ordito.array.sort_and_argsort]
    [`arange`][ordito.array.arange]
        Whose ``Notes`` explain why neither takes a ``dtype``.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    payload = od.array.sort_pair_indices(3, -1, wp.get_device())
    print(payload.numpy().tolist())  # [0, 1, 2, -1, -1, -1]
    ```
    """
    if n < 0:
        raise ValueError(f"n must be non-negative, got {n}")
    if n > 0:
        _check_int32_fits(n - 1, "n")
    _check_int32_fits(fill_value, "fill_value")
    out = _launch.empty(2 * n, dtype=wp.int32, device=device)
    if n > 0:
        _launch.launch(
            kernel_array.SORT_PAIR_INDICES[wp.int32],
            dim=2 * n,
            inputs=[wp.int32(n), wp.int32(fill_value), out],
            device=device,
        )
    return out


def pack_1d_arrays(
    arrays: Sequence[wp.array[DType]], *, copy: bool = True
) -> tuple[wp.array[DType], wp.array[wp.int32]]:
    """
    Concatenate several 1-D ``warp.array`` instances into one buffer plus per-segment offsets.

    Segment ``i`` occupies ``flat[offsets[i] : offsets[i + 1]]``. This is the usual packed
    representation for variable-length per-item lists on the device (no nested arrays).

    !!! note "The packed pair is spelled values first, then total-terminated offsets"
        This function is where the package's convention is stated, because it is the primitive the
        others are built on: **a packed buffer and its offsets are returned, and accepted, values
        first, and the offsets are the ``n + 1`` total-terminated CSR form** (``scipy``'s
        ``indptr``): item ``i`` is ``values[offsets[i] : offsets[i + 1]]``, ``offsets[0] == 0``,
        ``offsets[n] == values.shape[0]``, and a size is the difference of two neighbouring
        entries -- there is no separate sizes array. An empty packed result has ``offsets == [0]``.
        Every public function that hands back such a pair --
        [`boundary_loops_with_offsets`][ordito.boundary.boundary_loops_with_offsets],
        [`successor_cycles`][ordito.graph.successor_cycles],
        [`query_ball_with_offsets`][ordito.neighbors.query_ball_with_offsets],
        [`geodesic_ball`][ordito.neighbors.geodesic_ball],
        [`vertex_face_adjacency`][ordito.adjacency.vertex_face_adjacency],
        [`vertex_one_rings`][ordito.halfedge.vertex_one_rings] and the
        [`ordito.geodesic_walk`][ordito.geodesic_walk] tracers among them -- and every function
        that *takes* one ([`split`][ordito.array.split],
        [`submeshes_from_face_groups`][ordito.selection.submeshes_from_face_groups]) uses the same
        order and form. Both halves are ``wp.int32`` in the common case, so a transposed unpack
        type-checks, runs, and indexes garbage; there is nothing but the convention to lean on.
        Where a third array rides along it is a *per-item* one and goes last, as in
        ``(ring_halfedges, offsets, is_boundary)``.

    Parameters
    ----------
    arrays
        Non-empty sequence of 1-D arrays sharing the same ``dtype`` and ``device``.
    copy
        Keep ``False`` for a read-only result. ``arrays`` that are already consecutive non-empty
        views of one buffer -- what [`split`][ordito.array.split] returns with ``copy=False`` --
        are then handed back as that buffer's span instead of being copied into a new one, so the
        ``split`` round trip costs nothing at all. The default copies, so writing into ``flat`` is
        safe; with ``copy=False`` such a write reaches the segments.

    Returns
    -------
    flat
        ``(sum(a.size for a in arrays),)`` array, same ``dtype`` and ``device`` as the inputs.
    offsets
        ``(len(arrays) + 1,)`` total-terminated offsets, same ``device`` as the inputs:
        ``offsets[0] == 0`` and ``offsets[-1] == flat.size``.

    Raises
    ------
    ValueError
        If ``arrays`` is empty, any input is not rank-1, or their ``dtype`` differs.
    RuntimeError
        If the segments are not all on one device.

    See Also
    --------
    [`split`][ordito.array.split]
        The inverse: recovers the per-segment arrays from ``(flat, offsets)``.
    [`concatenate`][ordito.array.concatenate]

    Examples
    --------
    Three segments of lengths 2, 1 and 3 pack into six values and four offsets:

    ```python
    import warp as wp

    import ordito as od

    segments = [
        wp.array([1, 2], dtype=wp.int32),
        wp.array([3], dtype=wp.int32),
        wp.array([4, 5, 6], dtype=wp.int32),
    ]
    flat, offsets = od.array.pack_1d_arrays(segments)
    print(flat.numpy().tolist())  # [1, 2, 3, 4, 5, 6]
    print(offsets.numpy().tolist())  # [0, 2, 3, 6]
    ```
    """
    flat, offsets = _pack_segments(arrays, caller="pack_1d_arrays", copy=copy)
    return flat, _launch.array([*offsets, flat.size], dtype=wp.int32, device=flat.device)


def concatenate(arrays: Sequence[wp.array[DType]], *, copy: bool = True) -> wp.array[DType]:
    """
    Concatenate 1-D ``warp.array`` instances in order (``numpy.concatenate``).

    Parameters
    ----------
    arrays
        Non-empty sequence of rank-1 arrays sharing the same ``dtype`` and ``device``.
        Empty segments are allowed.
    copy
        Keep ``False`` for a read-only result, which then costs nothing when the segments already
        tile one buffer -- see [`pack_1d_arrays`][ordito.array.pack_1d_arrays].

    Returns
    -------
    wp.array
        ``(sum(a.size for a in arrays),)`` contiguous array on the input device. When ``arrays`` has
        a single element, that array is returned without copying whatever ``copy`` says, since there
        is nothing to concatenate it with.

    Raises
    ------
    ValueError
        If ``arrays`` is empty, any input is not rank-1, or their ``dtype`` differs.
    RuntimeError
        If the segments are not all on one device.

    See Also
    --------
    [`pack_1d_arrays`][ordito.array.pack_1d_arrays]
    [`concatenate`][ordito.combine.concatenate]
        The mesh-level operation of the same name, which joins ``(vertices, faces)`` pairs and
        reindexes as it goes. Both names are required: this one mirrors
        [`numpy.concatenate`][], that one [`trimesh.util.concatenate`][].
    [`numpy.concatenate`][]

    Examples
    --------
    Mirrors [`numpy.concatenate`][] for rank-1 arrays:

    ```python
    import warp as wp

    import ordito as od

    first = wp.array([1.0, 2.0], dtype=wp.float32)
    second = wp.array([3.0], dtype=wp.float32)
    print(od.array.concatenate([first, second]).numpy().tolist())  # [1.0, 2.0, 3.0]
    ```
    """
    if len(arrays) == 0:
        raise ValueError("arrays must be non-empty")
    if len(arrays) == 1:
        arr = arrays[0]
        if int(arr.ndim) != 1:
            raise ValueError(f"concatenate requires rank-1 arrays, got ndim={arr.ndim}")
        return arr
    return _pack_segments(arrays, caller="concatenate", copy=copy)[0]


def split(
    array: wp.array[DType],
    offsets: wp.array[wp.int32] | Sequence[int],
    *,
    copy: bool = False,
    row_size: int = 1,
) -> list[wp.array[DType]]:
    """
    Break a packed 1-D array into its per-segment arrays (``numpy.split``).

    The inverse of [`pack_1d_arrays`][ordito.array.pack_1d_arrays]: segment ``i`` is
    ``array[offsets[i] : offsets[i + 1]]``. One host readback of ``offsets`` (none when they are
    passed as a host sequence), then zero copies by default -- the segments are views into
    ``array``, which they keep alive.

    Parameters
    ----------
    array
        ``(row_size * offsets[-1],)`` array to split, any ``dtype``.
    offsets
        ``(n_segments + 1,)`` total-terminated ``wp.int32`` offsets: ``offsets[0] == 0``,
        non-decreasing, and ``offsets[-1]`` equal to ``array``'s row count -- exactly what
        [`pack_1d_arrays`][ordito.array.pack_1d_arrays] and
        [`counts_to_offsets`][ordito.array.counts_to_offsets] return. ``[0]`` describes no
        segments. A host sequence of ints with the same contents is accepted too, for a caller
        that already holds the bounds.
    copy
        When ``True``, return independent copies, each in its own allocation, instead of views.
    row_size
        Number of elements each offset counts. With ``row_size=3`` the offsets index the rows of a
        flat ``(3 * n_faces,)`` face buffer, and segment ``i`` is
        ``array[3 * offsets[i] : 3 * offsets[i + 1]]`` -- the form
        [`split_with_offsets`][ordito.combine.split_with_offsets] returns its face offsets in.

    Returns
    -------
    list[wp.array]
        One array per segment, on ``array.device``, in segment order. Empty list when
        ``offsets == [0]``.

    Raises
    ------
    ValueError
        If ``array`` or ``offsets`` is not rank-1, ``row_size`` is not positive or does not divide
        ``array``'s length, ``offsets`` is empty, or ``offsets`` is not a non-decreasing sequence
        from ``0`` to ``array``'s row count -- which is what an unterminated, length-``n_segments``
        offsets array fails.
    RuntimeError
        If ``array`` and ``offsets`` are not all on one device.

    See Also
    --------
    [`pack_1d_arrays`][ordito.array.pack_1d_arrays]
        The inverse: packs per-segment arrays into one buffer plus these offsets.
    [`split`][ordito.combine.split]
        The mesh-level operation of the same name, which separates a mesh into connected
        components. Both names are required: this one mirrors [`numpy.split`][], that one
        ``trimesh.Trimesh.split``.
    [`numpy.split`][]

    Examples
    --------
    Unlike [`numpy.split`][], the bounds are total-terminated offsets rather than split points:

    ```python
    import warp as wp

    import ordito as od

    values = wp.array([1, 2, 3, 4, 5, 6], dtype=wp.int32)
    offsets = wp.array([0, 2, 3, 6], dtype=wp.int32)
    segments = od.array.split(values, offsets)
    print([segment.numpy().tolist() for segment in segments])  # [[1, 2], [3], [4, 5, 6]]
    ```
    """
    on_device = isinstance(offsets, wp.array)
    # Host bounds carry no device, and walking them for one costs a call per bound.
    require_same_device(array=array, offsets=offsets if on_device else None)
    if int(array.ndim) != 1:
        raise ValueError(f"split requires a rank-1 array, got ndim={array.ndim}")
    offsets_ndim = int(offsets.ndim) if on_device else np.ndim(offsets)
    if offsets_ndim != 1:
        raise ValueError(f"split requires rank-1 offsets, got ndim={offsets_ndim}")
    n = array.size
    if row_size < 1 or n % row_size != 0:
        raise ValueError(
            f"row_size must be positive and divide the array length {n}, got {row_size}"
        )
    n_offsets = offsets.size if on_device else len(offsets)
    if n_offsets == 0:
        raise ValueError("split requires total-terminated offsets of length n_segments + 1, got []")
    if n_offsets == 1 and n == 0:
        # No segments over an empty array: the only valid entry is the ``0`` both ends must be.
        return []

    # The one readback, unless the caller already holds the bounds on the host. ``.numpy()`` of a
    # CPU array is a view, so the bounds are built in a fresh buffer rather than in place.
    bounds_np = np.array(read_array(offsets) if on_device else offsets, dtype=np.int64)
    n_rows = n // row_size
    if bounds_np[0] != 0 or bounds_np[-1] != n_rows or bool((bounds_np[1:] < bounds_np[:-1]).any()):
        raise ValueError(
            f"offsets must be total-terminated: start at 0, be non-decreasing and end at the row "
            f"count {n_rows}, got {bounds_np.tolist()}"
        )
    if bounds_np.size == 1:
        return []
    if row_size != 1:
        bounds_np *= row_size
    bounds = bounds_np.tolist()
    return _copy_segments(array, bounds) if copy else _segment_views(array, bounds)


def _segment_views(array: wp.array[DType], bounds: Sequence[int]) -> list[wp.array[DType]]:
    """
    Return the views ``array[a:b]`` for every consecutive pair of ``bounds``.

    A Warp slice is built in interpreted Python (``__getitem__`` into ``__init__``), and for a
    contiguous rank-1 base its whole state is a plain ``__dict__`` of which only ``ptr``, ``shape``,
    ``size`` and ``capacity`` depend on the bounds. So one real slice serves as a template and every
    segment is ``object.__new__`` plus a copy of its dictionary with those four patched: the same
    object a slice would be, ``_ref`` included (it is what keeps ``array`` alive), for a fraction of
    the construction cost. ``test_segment_views_match_real_slices`` compares the two dictionaries
    key by key, so a Warp release that adds or renames per-view state fails there rather than here.

    Anything the template cannot describe takes real slices: a ``requires_grad`` base (a slice
    also carries a ``grad`` view of its own), a non-contiguous or empty base, or a subclass. A
    zero-length segment at the very end is stamped too, although Warp rejects the slice
    ``array[n:n]``: its state is exactly that of an interior empty slice, one past the last element.
    """
    n = array.size
    if type(array) is not wp.array or array.requires_grad or not array.is_contiguous or n == 0:
        return [
            odt.as_dense(array[begin:end])
            if end > begin
            else _launch.empty(0, dtype=array.dtype, device=array.device)
            for begin, end in itertools.pairwise(bounds)
        ]
    template = array[0:1].__dict__
    # ``n > 0`` here, so the array has an address and a stride.
    stride = cast("int", array.strides[0])
    base_ptr = cast("int", array.ptr)
    new = object.__new__
    views: list[wp.array[DType]] = []
    for begin, end in itertools.pairwise(bounds):
        size = end - begin
        state = template.copy()
        state["ptr"] = base_ptr + begin * stride
        state["shape"] = (size,)
        state["size"] = size
        state["capacity"] = size * stride
        view = new(wp.array)
        view.__dict__ = state
        views.append(view)
    return views


def _copy_segments(array: wp.array[DType], bounds: Sequence[int]) -> list[wp.array[DType]]:
    """
    Return an independent copy of every segment ``array[a:b]`` of consecutive ``bounds``.

    Each segment gets its own allocation rather than a view of one shared buffer, because a shared
    allocation would mean holding one segment pins the whole buffer alive -- the opposite of what
    ``split(copy=True)`` promises. The allocations cannot be batched, but the copies can: where
    [`_launch.segments_in_one_launch`][ordito._launch.segments_in_one_launch] takes it (from
    ``PACK_SEGMENTS_KERNEL_FROM`` segments, and on the CPU only for segments small on average),
    one launch over a descriptor table of the destinations fills them all
    (``kernels.array.unpack_segment_words``, the packing kernel run backwards), in place of one
    ``wp.clone`` -- an allocation and a copy -- per segment. Anything the word copy cannot address
    clones per segment: a ``requires_grad`` base (a clone carries its own gradient), a
    non-contiguous one, or a dtype whose itemsize is not a multiple of four.
    """
    n_segments = len(bounds) - 1
    words_per_element = _words_per_element(array.dtype)
    if (
        not _launch.segments_in_one_launch(
            n_segments, (bounds[-1] - bounds[0]) * words_per_element, array.device
        )
        or words_per_element == 0
        or type(array) is not wp.array
        or array.requires_grad
        or not array.is_contiguous
    ):
        return [_launch.clone(segment) for segment in _segment_views(array, bounds)]
    device = array.device
    sizes = [end - begin for begin, end in itertools.pairwise(bounds)]
    segments = [
        _launch.empty(size, dtype=array.dtype, device=device, pinned=array.pinned) for size in sizes
    ]
    table = _word_segment_table(
        [segment.ptr or 0 for segment in segments], sizes, bounds[:-1], words_per_element, device
    )
    if table is not None:
        descriptor, width = table
        _launch.launch(
            kernel_array.unpack_segment_words,
            dim=(n_segments, width),
            inputs=[_as_words(array, words_per_element), wp.int32(width)],
            outputs=[descriptor],
            device=device,
        )
    return segments


def _pack_segments(
    arrays: Sequence[wp.array[DType]], *, caller: str, copy: bool = True
) -> tuple[wp.array[DType], list[int]]:
    """
    Validate rank-1 segments and copy them into one contiguous buffer.

    The shared body of [`pack_1d_arrays`][ordito.array.pack_1d_arrays] and
    [`concatenate`][ordito.array.concatenate] -- its only two callers -- which differ only in
    whether the caller wants the segment offsets back as a device array.

    **The offsets come back as a host list, and only ``pack_1d_arrays`` converts.** They are
    computed on the host in the first place, from each segment's ``shape``, and ``concatenate``
    discards the offsets entirely, taking ``[0]`` of this return. Converting here would make one
    of the two callers pay for a buffer it never reads; the conversion therefore sits in the
    caller that wants it, which is also the only place the *convention* for the pair (values
    first) is stated.

    With ``copy=False`` the result may be one of the inputs' own storage rather than a fresh
    buffer -- see [`_tiled_span`][ordito.array._tiled_span] for when, and for why the choice
    cannot be made here.
    """
    if len(arrays) == 0:
        raise ValueError("arrays must be non-empty")

    # The device check belongs here rather than in each public caller because *this* is where the
    # answer's device is chosen -- ``arrays[0]``'s, arbitrarily. Without it a mixed sequence does
    # not fail: ``wp.copy`` transfers across devices happily, so the result is a silently migrated
    # buffer on whichever segment happened to be first, which then decides the device of every
    # launch built on it downstream. Both callers name the parameter ``arrays``, so the labels in
    # the message (``arrays[3]``) point at the segment a caller can identify.
    require_same_device(arrays=arrays)
    dtype = arrays[0].dtype
    device = arrays[0].device
    sizes = []
    for i, arr in enumerate(arrays):
        if int(arr.ndim) != 1:
            raise ValueError(f"{caller} requires rank-1 arrays, got ndim={arr.ndim} at index {i}")
        if arr.dtype != dtype:
            raise ValueError(
                f"all arrays must have the same dtype, got {dtype} and {arr.dtype} at index {i}"
            )
        sizes.append(arr.size)

    offsets = list(itertools.accumulate(sizes[:-1], initial=0))
    total = offsets[-1] + sizes[-1]
    if not copy:
        already_packed = _tiled_span(arrays, sizes, total)
        if already_packed is not None:
            return already_packed, offsets

    flat = _launch.empty(total, dtype=dtype, device=device)
    if not _pack_in_one_launch(arrays, sizes, offsets, flat):
        # One ``wp.copy`` per segment: the fallback, and the right answer below the threshold above
        # (a copy is cheaper than a launch, so a handful of segments never earns the descriptor).
        # Graph capture cannot amortize this loop either, since the segment
        # pointers change on every call, so a recorded graph could never be replayed against new
        # segments.
        for arr, offset, n in zip(arrays, offsets, sizes, strict=True):
            if n > 0:
                _launch.copy(flat, arr, dest_offset=offset, count=n)
    return flat, offsets


# Segment count from which the segmented copies run as one launch on CUDA; the CPU also weighs the
# segments' mean size (``_launch.segments_in_one_launch``).
PACK_SEGMENTS_KERNEL_FROM = _launch.SEGMENTS_IN_ONE_LAUNCH_FROM


def _pack_in_one_launch(
    arrays: Sequence[wp.array[DType]],
    sizes: Sequence[int],
    offsets: Sequence[int],
    flat: wp.array[DType],
) -> bool:
    """
    Copy every segment into ``flat`` with a single launch, or return ``False`` if that cannot apply.

    Warp has no array-of-arrays type, but a ``@wp.struct`` may carry a ``wp.array`` field and a
    ``wp.array`` of *that* is a descriptor table a kernel can index — see
    ``kernels.array.pack_segment_words`` for the measurement and for why one kernel serves every
    dtype rather than a table of them. The descriptor is built as a single NumPy structured array
    ([`_launch.struct_records`][ordito._launch.struct_records]) and uploaded once, which matters:
    constructing the struct instances one at a time in Python is almost the whole cost of a
    per-object build, and would give most of the win straight back.

    Returns ``False`` — leaving ``flat`` untouched for the caller's copy loop — where the copies win
    ([`_launch.segments_in_one_launch`][ordito._launch.segments_in_one_launch]), or when the dtype's
    itemsize is not a multiple of four and so cannot be addressed as whole words.
    """
    n_segments = len(arrays)
    words_per_element = _words_per_element(flat.dtype)
    if words_per_element == 0 or not _launch.segments_in_one_launch(
        n_segments, flat.size * words_per_element, flat.device
    ):
        return False
    table = _word_segment_table(
        [arr.ptr or 0 for arr in arrays], sizes, offsets, words_per_element, flat.device
    )
    if table is None:
        return False
    descriptor, width = table
    _launch.launch(
        kernel_array.pack_segment_words,
        dim=(n_segments, width),
        inputs=[descriptor, wp.int32(width)],
        outputs=[_as_words(flat, words_per_element)],
        device=flat.device,
    )
    return True


def _words_per_element(dtype: type) -> int:
    """Return how many 4-byte words one element of ``dtype`` spans; ``0`` if not a whole number."""
    words, remainder = divmod(int(wp.types.type_size_in_bytes(dtype)), 4)
    return 0 if remainder else words


def _word_segment_table(
    pointers: Sequence[int],
    sizes: Sequence[int],
    offsets: Sequence[int],
    words_per_element: int,
    device: wp.DeviceLike,
) -> tuple[wp.array[Any], int] | None:
    """
    Build the ``WordSegment`` descriptor table of a segmented copy, and its launch width.

    Segment ``i`` is ``sizes[i]`` elements at address ``pointers[i]``, and sits at element
    ``offsets[i]`` of the packed buffer. The shared half of the two directions of the segmented
    copy, [`_pack_in_one_launch`][ordito.array._pack_in_one_launch] and
    [`_copy_segments`][ordito.array._copy_segments]. ``None`` when every segment is empty, since
    there is then nothing to launch.
    """
    word_counts = np.asarray(sizes, dtype=np.int64) * words_per_element
    longest = int(word_counts.max())
    if longest == 0:
        return None
    record_np = _launch.struct_records(kernel_array.WordSegment, len(sizes))
    record_np["data"]["data"] = np.asarray(pointers, dtype=np.uint64)
    record_np["data"]["shape"][:, 0] = word_counts
    record_np["data"]["strides"][:, 0] = 4
    record_np["data"]["ndim"] = 1
    record_np["offset"] = np.asarray(offsets, dtype=np.int64) * words_per_element
    record_np["count"] = word_counts
    descriptor = _launch.struct_array(record_np, kernel_array.WordSegment, device)
    return descriptor, _launch.segment_copy_width(longest, descriptor.device)


def _as_words(arr: wp.array[DType], words_per_element: int) -> wp.array[wp.int32]:
    """
    Return a zero-copy ``wp.int32`` handle on a contiguous ``arr``, typed as the words it holds.

    The same reinterpretation ``wp.array.view`` performs, written out because ``view`` refuses a
    dtype of a different size and every dtype wider than four bytes needs exactly that.
    """
    return wp.array(
        ptr=arr.ptr, dtype=wp.int32, shape=arr.size * words_per_element, device=arr.device
    )


def _tiled_span(
    arrays: Sequence[wp.array[DType]], sizes: Sequence[int], total: int
) -> wp.array[DType] | None:
    """
    Return the span these segments already occupy, when they are consecutive views of one buffer.

    ``split`` and [`pack_1d_arrays`][ordito.array.pack_1d_arrays] are documented inverses, and the
    round trip is common: [`boundary_loops`][ordito.boundary.boundary_loops] slices one packed
    buffer into per-loop views and every batched consumer of those loops packs them straight back.
    Copying there would rebuild a buffer that already exists, one ``wp.copy`` per segment to move
    data that never needs to move.

    It runs only for a caller that asked (``copy=False``), because a packer that *sometimes* aliases
    is a trap: ``combine.concatenate`` adds each piece's vertex offset into the packed face buffer
    **in place**, so a view handed to it rewrites the caller's own faces. Which callers write is not
    inferable from here, so the choice stays theirs.

    The gate is *identity* on the base rather than adjacency of the pointers. Two separately
    allocated buffers can land adjacent in Warp's memory pool by luck, and an adjacency test would
    then alias or copy depending on the allocator. Requiring a common base restricts the fast path
    to callers already holding aliases of one allocation -- exactly the ``split`` round trip.

    ``_ref`` is Warp's own back-reference from a slice to the array it keeps alive (Warp 1.20); it
    is read through ``getattr`` and every conclusion drawn from it is re-checked against the public
    ``ptr`` / ``shape`` / ``strides`` / ``dtype`` / ``device``, so a release that drops the
    attribute loses the fast path rather than the correctness. ``None`` when the segments are not
    one buffer's, which is the ordinary case.
    """
    if any(n <= 0 for n in sizes):
        return None  # a zero-length segment has no address to chain through
    base = _view_base(arrays[0])
    if int(base.ndim) != 1 or not base.is_contiguous or base.dtype != arrays[0].dtype:
        return None
    stride = cast("int", base.strides[0])
    first_ptr, base_ptr = arrays[0].ptr, base.ptr
    if first_ptr is None or base_ptr is None:
        return None  # only a zero-capacity array has no address
    cursor = first_ptr
    for arr, n in zip(arrays, sizes, strict=True):
        # A direct view of ``base`` -- every segment ``split`` returns -- answers in one lookup.
        if (
            (getattr(arr, "_ref", None) is not base and _view_base(arr) is not base)
            or not arr.is_contiguous
            or arr.strides[0] != stride
            or arr.ptr != cursor
        ):
            return None
        cursor += n * stride
    start, remainder = divmod(first_ptr - base_ptr, stride)
    if remainder or start < 0 or start + total > base.size:
        return None
    return odt.as_dense(base[start : start + total])


def _view_base(arr: wp.array[DType]) -> wp.array[DType]:
    """Resolve a slice view to the allocation it reads, or return an owning array unchanged."""
    while (parent := getattr(arr, "_ref", None)) is not None:
        arr = parent
    return arr


def allclose(
    a: wp.array[wp.Float] | wp.array[wp.vec3],
    b: wp.array[wp.Float] | wp.array[wp.vec3],
    *,
    rtol: float = ALLCLOSE_RTOL,
    atol: float = ALLCLOSE_ATOL,
) -> bool:
    """
    Test whether two arrays are element-wise equal within a tolerance (``numpy.allclose``).

    Reduces ``|a - b| <= atol + rtol * |b|`` (element-wise, and component-wise for ``wp.vec3``)
    to a single Python ``bool`` on-device, without copying either array to the host. Matches the
    asymmetric ``numpy.allclose`` / ``torch.allclose`` tolerance convention.

    Parameters
    ----------
    a
        ``(n,)`` array of any float dtype (``float16`` / ``float32`` / ``float64``) or of
        ``wp.vec3``, on the target device.
    b
        ``(n,)`` array of the same dtype as ``a``.
    rtol
        Relative tolerance. Defaults to ``1e-05``. Converted to ``a``'s precision.
    atol
        Absolute tolerance. Defaults to ``1e-08``. Converted to ``a``'s precision, so a
        ``float16`` comparison cannot resolve a tolerance below its own epsilon.

    Returns
    -------
    bool
        ``True`` when every element (every component, for ``wp.vec3``) is within tolerance.
        ``True`` for empty inputs, following the ``numpy.allclose`` convention.

    Raises
    ------
    ValueError
        If ``a`` and ``b`` have different lengths or dtypes.
    RuntimeError
        If ``a`` and ``b`` are not all on one device.

    Examples
    --------
    Mirrors [`numpy.allclose`][] with its default tolerances:

    ```python
    import warp as wp

    import ordito as od

    a = wp.array([1.0, 2.0, 3.0], dtype=wp.float32)
    print(od.array.allclose(a, wp.array([1.0, 2.0, 3.000001], dtype=wp.float32)))  # True
    print(od.array.allclose(a, wp.array([1.0, 2.0, 3.1], dtype=wp.float32)))  # False
    ```
    """
    require_same_device(a=a, b=b)
    if a.dtype != b.dtype:
        raise ValueError(f"allclose requires matching dtypes, got {a.dtype} and {b.dtype}")
    n = a.size
    if n != b.size:
        raise ValueError(f"allclose requires equal lengths, got {n} and {b.size}")
    if n == 0:
        return True

    # The predicate folds into its own reduction: one launch and one four-byte accumulator, rather
    # than a ``wp.map`` into an ``(n,)`` mask and a whole ``reduce.all`` over it. See
    # ``kernels/reduce.ALLCLOSE_1D_TILED``, including why it is a table of concrete kernels.
    tolerance = wp.float32 if a.dtype == wp.vec3 else a.dtype
    flag = _launch.ones(1, dtype=wp.int32, device=a.device)
    _launch.launch_tiled(
        kernel_reduce.ALLCLOSE_1D_TILED[a.dtype],
        dim=kernel_reduce.blocks_1d(n),
        inputs=[a, b, tolerance(rtol), tolerance(atol)],
        outputs=[flag],
        block_dim=TILE_1D,
        device=a.device,
    )
    return bool(int(read_scalar(flag, 0)) != 0)


def sort_and_argsort(
    keys: _SortableArrayT, *, end_bit: int | None = None
) -> tuple[_SortableArrayT, wp.array[wp.int32]]:
    """
    Ascending sort of ``keys`` together with the permutation that produced it.

    Both halves of ``numpy.sort`` and ``numpy.argsort`` at once: a radix sort produces the ordered
    keys as a side effect of computing the order, so returning only one of the two would throw work
    away. ``sorted_keys[i] == keys[order[i]]``.

    Wraps ``warp.utils.radix_sort_pairs``, which needs double-width scratch for both the keys and
    the payload; this allocates that scratch, seeds the payload with ``0..n-1`` and hands back
    length-``n`` views of the sorted prefixes.

    Parameters
    ----------
    keys
        ``(n,)`` sort keys (any radix-sortable scalar dtype; see
        [`sortable_dtype`][ordito.typing.sortable_dtype] for which those are).
    end_bit
        Exclusive upper bound on the key bits the radix sort orders, for integer keys known to be
        non-negative and below ``2**end_bit`` (a face id below ``n_faces`` needs
        ``(n_faces - 1).bit_length()`` bits). ``None`` sorts the whole key width.

    Returns
    -------
    sorted_keys : wp.array
        ``(n,)`` view of the ascending keys.
    order : wp.array[wp.int32]
        ``(n,)`` view of the original index of each sorted key.

    Notes
    -----
    Both results are **views** into the scratch buffers, kept alive by the returned arrays. Clone
    them if they must outlive the caller's frame alongside another sort.

    The sort is **stable**: equal keys keep their input order, so ``order`` is ascending within
    each run of duplicate keys. ``warp.utils.radix_sort_pairs`` documents this ("the sort is
    stable and operates in linear time"), it is inherent to its LSD radix passes, and it is
    verified on both devices against ``numpy.argsort(kind="stable")``. Callers may rely on it --
    [`split_with_offsets`][ordito.combine.split_with_offsets] does, to keep faces ascending within
    each component.

    See Also
    --------
    [`sort_and_argsort_in_place`][ordito.array.sort_and_argsort_in_place]
        The same sort over buffers a producer kernel has already written.
    [`sort_rows`][ordito.array.sort_rows]
    [`sortable_dtype`][ordito.typing.sortable_dtype]

    Examples
    --------
    [`numpy.sort`][] and ``numpy.argsort(kind="stable")`` in one call; the two equal keys keep
    their input order:

    ```python
    import warp as wp

    import ordito as od

    keys = wp.array([3, 1, 2, 1], dtype=wp.int32)
    sorted_keys, order = od.array.sort_and_argsort(keys)
    print(sorted_keys.numpy().tolist())  # [1, 1, 2, 3]
    print(order.numpy().tolist())  # [1, 3, 2, 0]
    ```
    """
    device = keys.device
    n = keys.size
    if n == 0:
        return keys, _launch.empty(0, dtype=wp.int32, device=device)
    keys_buffer, order_buffer = _launch.sort_buffers(n, keys.dtype, device)
    # The keys and the identity payload into the sort's leading halves in one launch.
    _launch.launch(
        kernel_array.KEYS_AND_IDENTITY[keys.dtype],
        dim=n,
        inputs=[keys, keys_buffer, order_buffer],
        device=device,
    )
    sorted_keys, order = sort_and_argsort_in_place(keys_buffer, order_buffer, end_bit=end_bit)
    return cast(_SortableArrayT, sorted_keys), order


def sort_and_argsort_in_place(
    keys_buffer: _SortableArrayT, order_buffer: wp.array[wp.int32], *, end_bit: int | None = None
) -> tuple[_SortableArrayT, wp.array[wp.int32]]:
    """
    Ascending sort of keys a producer wrote into a radix sort's buffers, with its permutation.

    [`sort_and_argsort`][ordito.array.sort_and_argsort] for a caller whose own kernel computes the
    keys: it writes them, and the identity permutation, straight into the leading halves of the
    double-width buffers ``warp.utils.radix_sort_pairs`` sorts in, so the keys are never copied
    into the sort's buffer. Allocate both buffers with ``wp.empty``-style storage: the upper halves
    are the sort's scratch and need no initial value.

    Parameters
    ----------
    keys_buffer
        ``(2 * n,)`` buffer whose first ``n`` entries are the sort keys (any dtype Warp's radix
        sort orders: ``int32``, ``uint32``, ``int64``, ``uint64``, ``float32``, ``float64``).
        Sorted in place.
    order_buffer
        ``(2 * n,)`` ``int32`` buffer whose first ``n`` entries are the payload the sort carries,
        usually ``0, 1, ..., n - 1``. Permuted in place.
    end_bit
        Exclusive upper bound on the key bits the radix sort orders, for integer keys known to be
        non-negative and below ``2**end_bit``. ``None`` sorts the whole key width.

    Returns
    -------
    sorted_keys : wp.array
        ``(n,)`` view of the ascending keys: the leading half of ``keys_buffer``.
    order : wp.array[wp.int32]
        ``(n,)`` view of the payload in sorted order: the leading half of ``order_buffer``.

    Raises
    ------
    ValueError
        If the buffers are not both rank-1 of one even length.
    RuntimeError
        If ``keys_buffer`` and ``order_buffer`` are not on one device.

    Notes
    -----
    Stable, like [`sort_and_argsort`][ordito.array.sort_and_argsort]: equal keys keep their payload
    order.

    See Also
    --------
    [`sort_and_argsort`][ordito.array.sort_and_argsort]
        The same sort of an existing key array.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    keys_buffer = wp.array([3, 1, 2, 1, 0, 0, 0, 0], dtype=wp.int32)
    order_buffer = wp.array([0, 1, 2, 3, 0, 0, 0, 0], dtype=wp.int32)
    sorted_keys, order = od.array.sort_and_argsort_in_place(keys_buffer, order_buffer)
    print(sorted_keys.numpy().tolist())  # [1, 1, 2, 3]
    print(order.numpy().tolist())  # [1, 3, 2, 0]
    ```
    """
    require_same_device(keys_buffer=keys_buffer, order_buffer=order_buffer)
    n2 = keys_buffer.size
    if (
        int(keys_buffer.ndim) != 1
        or int(order_buffer.ndim) != 1
        or n2 % 2
        or order_buffer.size != n2
    ):
        raise ValueError(
            "sort_and_argsort_in_place requires rank-1 key and order buffers of one even length, "
            f"got {tuple(keys_buffer.shape)} and {tuple(order_buffer.shape)}"
        )
    n = n2 // 2
    if n == 0:
        return keys_buffer, order_buffer
    _launch.radix_sort_pairs(keys_buffer, order_buffer, count=n, end_bit=end_bit)
    return _launch.view(keys_buffer, 0, n), _launch.view(order_buffer, 0, n)


def sort_rows(data: odt.Array2dInt32 | odt.Array2dFloat32) -> None:
    """
    Sort each row of a 2D array independently, in place, ascending.

    Each row is treated as its own radix-sort segment, so rows are reordered internally
    but their relative row order is unaffected.

    Parameters
    ----------
    data
        ``(n, w)`` ``int32`` or ``float32`` device array sorted in place, row by row.

    Raises
    ------
    TypeError
        If ``data`` is not ``int32`` or ``float32``.

    Notes
    -----
    Rows no wider than ``SORT_ROWS_INSERTION_MAX_COLS`` are sorted by a per-row insertion sort (one
    thread per row); wider rows fall back to a segmented radix sort. The narrow path is not a
    micro-optimization: ``segmented_sort_pairs`` pays a fixed cost per *segment*, which for rows
    this narrow dominates the comparison work by orders of magnitude.

    The dtype restriction comes from that fallback -- ``warp.utils.segmented_sort_pairs`` takes
    ``int32`` or ``float32`` keys and nothing else -- and it is checked up front rather than left
    to whichever path a row width happens to select, so the accepted dtypes do not depend on ``w``.

    Examples
    --------
    ``numpy.sort(rows, axis=1)``, in place:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([[3, 1, 2], [9, 7, 8]], dtype=wp.int32)
    od.array.sort_rows(rows)
    print(rows.numpy().tolist())  # [[1, 2, 3], [7, 8, 9]]
    ```
    """
    # The narrow path's margin, for whoever considers deleting it: a fixed per-segment cost in
    # ``segmented_sort_pairs`` dominates the comparison work for rows this narrow, where a plain
    # compare-and-swap needs none of it.
    #
    # The dtype guard is here rather than at the wide branch because without it the two paths
    # disagree: the insertion kernel is generic, so without it a ``float64`` table sorts silently
    # at ``w <= SORT_ROWS_INSERTION_MAX_COLS`` and raises ``RuntimeError: Unsupported data type:
    # float64`` from inside Warp one column later. Support that turns on the row width is worse
    # than no support.
    if data.dtype not in (wp.int32, wp.float32):
        raise TypeError(f"sort_rows requires an int32 or float32 array, got {data.dtype}")
    n = data.size
    n_rows, n_cols = int(data.shape[0]), int(data.shape[1])
    if n_rows == 0 or n_cols < 2:
        return
    if n_cols <= SORT_ROWS_INSERTION_MAX_COLS:
        _launch.launch(
            kernel_array.SORT_ROWS_INSERTION[data.dtype],
            dim=n_rows,
            inputs=[data],
            device=data.device,
        )
        return

    # ``data.dtype`` is a union, so the buffer reads as an array of the union; Warp's stub wants one
    # dtype per array, which the guard above already established.
    data_buffer = cast(
        "wp.array[wp.int32] | wp.array[wp.float32]",
        _launch.empty(n * 2, dtype=data.dtype, device=data.device),
    )
    _launch.copy(data_buffer, data, count=n)
    # The payload is never read: only the keys come back. Its lower half needs no identity and its
    # upper half is sort scratch.
    indices_buffer = _launch.empty(2 * n, dtype=wp.int32, device=data.device)
    segment_start_indices = arange(0, (n // n_cols + 1) * n_cols, n_cols, device=data.device)
    wp.utils.segmented_sort_pairs(
        data_buffer, indices_buffer, n, segment_start_indices=segment_start_indices
    )
    _launch.copy(data, data_buffer, count=n)


def triplet_buffers(
    n_triplets: int, dtype: type[odt.Block], device: wp.DeviceLike
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[odt.Block]]:
    """
    Uninitialized ``(rows, cols, values)`` COO buffers for one ``csr_from_triplets`` build.

    Parameters
    ----------
    n_triplets
        Length of each of the three buffers: the number of ``(row, col, value)`` entries the
        writing kernel will emit, counting duplicates, since
        [`csr_from_triplets`][ordito.array.csr_from_triplets]
        sums entries that land on the same position.
    dtype
        Element type of the value buffer. A scalar (``wp.float32`` / ``wp.float64``) for a
        1x1-block matrix, or a matrix type (``wp.mat22d``) for a block matrix.
    device
        Warp device for all three buffers.

    Returns
    -------
    rows, cols, values
        ``(n_triplets,)`` each, on ``device``; ``values`` takes ``dtype``. All three are
        **uninitialized** -- the caller's kernel is expected to write every entry.

    Notes
    -----
    ``wp.empty`` rather than ``wp.zeros`` deliberately: a triplet writer fills all three buffers,
    so zeroing them first would be three wasted launches. A kernel that emits *fewer* than
    ``n_triplets`` entries must therefore write an explicit structural zero (typically a
    self-entry) or point the slot outside the matrix, where the build drops it; every operator
    build in this package keeps numerical zeros -- see the note on
    [`index_sparse`][ordito.array.index_sparse], the one caller that prunes.

    See Also
    --------
    [`index_sparse`][ordito.array.index_sparse]

    Examples
    --------
    Fill the three buffers, then assemble them; the two ``(0, 0)`` triplets sum:

    ```python
    import warp as wp

    import ordito as od

    rows, cols, values = od.array.triplet_buffers(3, wp.float32, wp.get_device())
    wp.copy(rows, wp.array([0, 1, 0], dtype=wp.int32))
    wp.copy(cols, wp.array([0, 1, 0], dtype=wp.int32))
    wp.copy(values, wp.array([1.0, 3.0, 1.0], dtype=wp.float32))
    matrix = od.array.csr_from_triplets(2, 2, rows, cols, values)
    print(matrix.nnz_sync())  # 2
    print(matrix.values.numpy()[:2].tolist())  # [2.0, 3.0]
    ```
    """
    rows = _launch.empty(n_triplets, dtype=wp.int32, device=device)
    cols = _launch.empty(n_triplets, dtype=wp.int32, device=device)
    values = _launch.empty(n_triplets, dtype=dtype, device=device)
    return rows, cols, values


def empty_square_bsr(
    n_rows: int, dtype: type[odt.Block], device: wp.DeviceLike
) -> odt.BsrMatrix[odt.Block]:
    """
    Zero-nnz ``(n_rows, n_rows)`` operator, the ``n_faces == 0`` return several assemblers share.

    A square BSR matrix with no faces to assemble from is still a valid, correctly-shaped
    operator -- just an empty one -- so [`laplacian.cotmatrix`][ordito.laplacian.cotmatrix],
    [`laplacian.connection_laplacian`][ordito.laplacian.connection_laplacian],
    [`laplacian.graph_laplacian`][ordito.laplacian.graph_laplacian] and
    [`energies`][ordito.energies]'s assembly wrappers all construct this exact matrix for their
    empty-mesh early return.

    Parameters
    ----------
    n_rows
        Row and column count of the square matrix.
    dtype
        Element type of the (empty) value buffer -- a scalar for a 1x1-block matrix, or a matrix
        type (e.g. ``wp.mat22d``) for a block matrix.
    device
        Warp device for the matrix.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, n_rows)`` square matrix with zero stored entries, on ``device``.

    See Also
    --------
    [`bsr_from_csr`][ordito.array.bsr_from_csr]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    matrix = od.array.empty_square_bsr(4, wp.float32, wp.get_device())
    print(matrix.shape)  # (4, 4)
    print(matrix.nnz)  # 0
    ```
    """
    return bsr_from_csr(
        n_rows,
        n_rows,
        _launch.zeros(n_rows + 1, dtype=wp.int32, device=device),
        _launch.empty(0, dtype=wp.int32, device=device),
        _launch.empty(0, dtype=dtype, device=device),
        nnz=0,
    )


def bsr_from_csr(
    n_rows: int,
    n_cols: int,
    offsets: wp.array[wp.int32],
    columns: wp.array[wp.int32],
    values: wp.array[odt.Block, Any],
    *,
    nnz: int | None = None,
) -> odt.BsrMatrix[odt.Block]:
    """
    Wrap compressed-row arrays that already hold a matrix's storage as a ``BsrMatrix``, no copy.

    ``values``' dtype is the block type: a scalar for a 1x1-block (CSR) matrix, or a matrix type
    such as ``wp.mat22d``. Row ``i``'s entries are ``columns[offsets[i] : offsets[i + 1]]``, and
    every ``warp.sparse`` operation expects them sorted by column with no duplicates.

    Parameters
    ----------
    n_rows, n_cols
        Block row and column counts.
    offsets
        ``(n_rows + 1,)`` row offsets, total-terminated (``offsets[-1]`` is the stored entry
        count).
    columns, values
        ``(n_capacity,)`` each, one element per stored entry, ``n_capacity >= offsets[-1]``. A
        longer buffer is a capacity, as ``warp.sparse`` itself allocates.
    nnz
        The stored entry count, when the host knows it. ``None`` records the buffers' length as an
        upper bound and starts the asynchronous copy of ``offsets[-1]`` that
        ``BsrMatrix.nnz_sync()`` then completes -- the state ``warp.sparse.bsr_from_triplets``
        leaves, with no host synchronization here.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, n_cols)`` compact matrix holding exactly these arrays.

    Raises
    ------
    ValueError
        If ``offsets`` is not ``n_rows + 1`` long, or ``columns`` and ``values`` differ in length.

    See Also
    --------
    [`csr_from_keys`][ordito.array.csr_from_keys]
    [`csr_from_triplets`][ordito.array.csr_from_triplets]

    Examples
    --------
    The matrix ``[[1, 0], [2, 3]]`` from its compressed rows, applied to ``[1, 1]``:

    ```python
    import warp as wp
    import warp.sparse as wps

    import ordito as od

    offsets = wp.array([0, 1, 3], dtype=wp.int32)
    columns = wp.array([0, 0, 1], dtype=wp.int32)
    values = wp.array([1.0, 2.0, 3.0], dtype=wp.float32)
    matrix = od.array.bsr_from_csr(2, 2, offsets, columns, values, nnz=3)
    print(matrix.shape)  # (2, 2)
    ones = wp.ones(2, dtype=wp.float32)
    print(wps.bsr_mv(matrix, ones).numpy().tolist())  # [1.0, 5.0]
    ```
    """
    if offsets.size != n_rows + 1:
        raise ValueError(f"offsets must have n_rows + 1 = {n_rows + 1} entries, got {offsets.size}")
    if columns.size != int(values.shape[0]):
        raise ValueError(
            f"columns and values must have one element per entry, got {columns.size} and "
            f"{values.shape[0]}"
        )
    matrix = odt.bsr_matrix_t(values.dtype)()
    matrix.nrow = n_rows
    matrix.ncol = n_cols
    matrix.offsets = offsets
    matrix.columns = columns
    matrix.values = values
    matrix.row_counts = None
    if nnz is None:
        matrix.notify_nnz_changed(nnz_capacity=columns.size)
    else:
        matrix.notify_nnz_changed(nnz=nnz)
    return matrix


def bsr_with_values(
    matrix: odt.SparseMatrix, values: wp.array[odt.Block, Any]
) -> odt.BsrMatrix[odt.Block]:
    """
    Build a sparse matrix with ``matrix``'s sparsity pattern and the given block values.

    The pattern is **shared**, not copied: the result holds ``matrix``'s ``offsets``, ``columns``
    and ``row_counts`` arrays, and ``matrix`` itself is not referenced. It is how a system whose
    pattern is known to equal an existing operator's -- a mass-plus-stiffness system over a
    Laplacian that already stores every diagonal -- is built without merging two patterns.

    Parameters
    ----------
    matrix
        ``(n_rows, n_cols)`` operator, in blocks, whose pattern the result takes. Rewriting that
        pattern in place afterwards rewrites the result's too.
    values
        ``(matrix.values.shape[0],)`` one block per storage slot of ``matrix``, laid out as
        ``matrix.values`` is; its dtype is the result's block type. A matrix assembled from keys
        can hold more slots than stored entries (its ``nnz``): the entries come first, in
        ``columns`` order, and the slots past them are carried along but never read.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, n_cols)`` blocks, as ``matrix``, with ``matrix``'s stored entry count.

    Raises
    ------
    ValueError
        If ``values`` does not hold one block per storage slot of ``matrix``
        (``matrix.values.shape[0]``).
    RuntimeError
        If ``matrix`` and ``values`` are not on one device.

    See Also
    --------
    [`bsr_from_csr`][ordito.array.bsr_from_csr]
    [`block_diag`][ordito.array.block_diag]

    Examples
    --------
    All-one values on a cotangent Laplacian's pattern: each row then sums to its stored count, a
    vertex's degree plus its diagonal (5 or 6 neighbours on an icosphere). ``values`` is sized
    like ``L.values``, which here holds more slots than ``L``'s 1122 stored entries:

    ```python
    import warp as wp

    import ordito as od

    vertices, faces = od.creation.icosphere(subdivisions=2)
    L = od.laplacian.cotmatrix(vertices, faces)
    print(L.nnz_sync(), L.values.shape[0])  # 1122 2082
    ones = wp.full(L.values.shape[0], 1.0, dtype=wp.float32)
    counts = od.array.bsr_with_values(L, ones)
    print(counts.offsets is L.offsets)  # True
    row_sums = (counts @ wp.full(counts.shape[0], 1.0, dtype=wp.float32)).numpy()
    print(row_sums.min(), row_sums.max())  # 6.0 7.0
    ```
    """
    require_same_device(matrix=matrix, values=values)
    if values.shape[0] != matrix.values.size:
        raise ValueError(
            f"values must hold one block per storage slot of matrix.values "
            f"({matrix.values.shape[0]}), got {values.shape[0]}"
        )
    result = odt.bsr_matrix_t(values.dtype)()
    result.nrow = int(matrix.nrow)
    result.ncol = int(matrix.ncol)
    result.offsets = matrix.offsets
    result.columns = matrix.columns
    result.values = values
    result.row_counts = matrix.row_counts
    result.notify_nnz_changed(nnz=int(matrix.nnz))
    return result


# ``block_diag``'s results, keyed weakly by the first operator of the stack.
_BLOCK_DIAG_CACHE: weakref.WeakKeyDictionary[
    odt.SparseMatrix, dict[tuple[int, ...], tuple[tuple[object, ...], odt.BsrMatrix[wp.float64]]]
] = weakref.WeakKeyDictionary()


def block_diag(matrices: Sequence[odt.SparseMatrix]) -> odt.BsrMatrix[wp.float64]:
    """
    Stack square sparse operators into one block-diagonal ``float64`` operator.

    The operator ``scipy.sparse.block_diag`` builds. Its use here is to solve several independent
    systems as one: a single conjugate-gradient iteration over the stack advances every block at
    once, in the launches of one solve rather than several, and stops when the slowest block does.
    A ``wp.mat22d`` operator enters as its scalar expansion over interleaved unknowns -- the memory
    of a ``wp.vec2d`` array viewed as ``float64`` -- so a tangent-field system and scalar systems
    stack together.

    The result is **kept per set of operators**: a later call with the same operators, over the
    same storage, returns the same matrix, so a solve against it replays its recorded loop (see
    [`solve_spd`][ordito.linalg.solve_spd]). The stack is a copy, so values rewritten in place
    in one of ``matrices`` afterwards do not reach it.

    Parameters
    ----------
    matrices
        One or more square operators, ``float64`` or ``wp.mat22d`` blocks, on one device.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n, n)`` operator whose row count ``n`` is the sum of the blocks' scalar row counts, in
        the order given.

    Raises
    ------
    ValueError
        If ``matrices`` is empty, or holds an operator that is not square or has another block type.
    RuntimeError
        If ``matrices`` are not all on one device.

    See Also
    --------
    [`solve_spd_settled`][ordito.linalg.solve_spd_settled]
    [`replicated_operator`][ordito.linalg.replicated_operator]

    Examples
    --------
    ```python
    import ordito as od

    sphere_vertices, sphere_faces = od.creation.icosphere(subdivisions=1)
    box_vertices, box_faces = od.creation.box()
    sphere_system = od.heat.heat_operators(sphere_vertices, sphere_faces)[0]
    box_system = od.heat.heat_operators(box_vertices, box_faces)[0]
    stacked = od.array.block_diag([sphere_system, box_system])
    print(sphere_system.shape, box_system.shape, stacked.shape)  # (42, 42) (8, 8) (50, 50)
    ```
    """
    require_same_device(matrices=list(matrices))
    if len(matrices) == 0:
        raise ValueError("block_diag needs at least one operator")
    for matrix in matrices:
        if matrix.values.dtype not in (wp.float64, wp.mat22d) or matrix.nrow != matrix.ncol:
            raise ValueError(
                "block_diag stacks square float64 or wp.mat22d operators, got a "
                f"{matrix.nrow} x {matrix.ncol} operator of {matrix.values.dtype}"
            )
    identity = tuple(
        i
        for matrix in matrices
        for i in (id(matrix.offsets), id(matrix.columns), id(matrix.values))
    )
    entries = _BLOCK_DIAG_CACHE.setdefault(matrices[0], {})
    cached = entries.get(identity)
    if cached is not None:
        return cached[1]
    blocks = [
        scalar_expansion(matrix) if matrix.values.dtype == wp.mat22d else matrix
        for matrix in matrices
    ]
    device = blocks[0].device
    n_rows = sum(int(block.nrow) for block in blocks)
    capacity = sum(block.values.size for block in blocks)
    # The descriptor table filled as host records and uploaded as words, so Warp never rebuilds the
    # struct's record layout to convert a list of instances.
    records = _launch.struct_records(kernel_array.CsrBlock, len(blocks))
    for name in ("offsets", "columns", "values"):
        field = records[name]
        arrays = [getattr(block, name) for block in blocks]
        # A zero-capacity array has no allocation (``ptr`` is ``None``): null, never read.
        field["data"] = [int(arr.ptr or 0) for arr in arrays]
        field["shape"][:, 0] = [int(arr.shape[0]) for arr in arrays]
        field["strides"][:, 0] = [int(arr.strides[0]) for arr in arrays]
        field["ndim"] = 1
    records["n_rows"] = [int(block.nrow) for block in blocks]
    offsets = _launch.empty(n_rows + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(capacity, dtype=wp.int32, device=device)
    values = _launch.empty(capacity, dtype=wp.float64, device=device)
    if n_rows == 0:
        _launch.zero_(offsets)
    else:
        _launch.launch(
            kernel_array.stack_block_diagonal,
            dim=n_rows,
            inputs=[_launch.struct_array(records, kernel_array.CsrBlock, device)],
            outputs=[offsets, columns, values],
            device=device,
        )
    # A capacity, as the blocks' own counts are: the offsets bound every row.
    stacked = bsr_from_csr(n_rows, n_rows, offsets, columns, values, nnz=capacity)
    # The entry holds every block's arrays, so the identities in its key cannot be reused.
    held = tuple((matrix.offsets, matrix.columns, matrix.values) for matrix in matrices)
    entries[identity] = (held, stacked)
    return stacked


# ``scalar_expansion``'s results, keyed weakly by the block operator they expand.
_EXPANSION_CACHE: weakref.WeakKeyDictionary[
    odt.SparseMatrix,
    tuple[tuple[tuple[int, int, int], tuple[object, ...]], odt.BsrMatrix[wp.float64]],
] = weakref.WeakKeyDictionary()


def scalar_expansion(matrix: odt.SparseMatrix) -> odt.BsrMatrix[wp.float64]:
    """
    Return a ``wp.mat22d`` operator as the ``float64`` CSR over its interleaved unknowns.

    Unknown ``i`` of the block operator becomes unknowns ``2 * i`` and ``2 * i + 1``, so a
    ``wp.vec2d`` right-hand side or solution is the same bytes as the ``float64`` vector this
    matrix acts on. The scalar operator is the one ``scipy.sparse.bsr_matrix(...).tocsr()``
    builds.

    The storage is allocated once per operator and its values are rewritten on every call, so
    values changed in place are what the returned matrix holds, and repeated calls return the
    same matrix object (a solver state kept for it is reused). An operator whose arrays are
    replaced is expanded into new storage.

    Parameters
    ----------
    matrix
        ``(n, n)`` block sparse operator with ``wp.mat22d`` blocks.

    Returns
    -------
    odt.BsrMatrix[wp.float64]
        ``(2 * n, 2 * n)`` scalar sparse operator. It aliases storage the next call on the same
        operator overwrites.

    Raises
    ------
    ValueError
        If ``matrix`` does not have ``wp.mat22d`` blocks.

    See Also
    --------
    [`block_diag`][ordito.array.block_diag] : Stacks expanded operators with scalar ones.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    offsets = wp.array([0, 1], dtype=wp.int32)
    columns = wp.array([0], dtype=wp.int32)
    values = wp.array([wp.mat22d(2.0, 1.0, 1.0, 3.0)], dtype=wp.mat22d)
    matrix = od.array.bsr_from_csr(1, 1, offsets, columns, values)
    scalar = od.array.scalar_expansion(matrix)
    print(scalar.shape)  # (2, 2)
    print(scalar.values.numpy().tolist())  # [2.0, 1.0, 1.0, 3.0]
    ```
    """
    if matrix.values.dtype != wp.mat22d:
        raise ValueError(
            f"scalar_expansion expands wp.mat22d operators, got blocks of {matrix.values.dtype}"
        )
    identity = (id(matrix.offsets), id(matrix.columns), id(matrix.values))
    device = matrix.device
    n_rows = int(matrix.nrow)
    cached = _EXPANSION_CACHE.get(matrix)
    if cached is not None and cached[0][0] == identity:
        expanded = cached[1]
    else:
        # Sized off the ``values`` capacity rather than ``nnz``: the row offsets alone bound every
        # row, so a stale capacity's tail is allocated and never read.
        capacity = 4 * matrix.values.size
        offsets = _launch.empty(2 * n_rows + 1, dtype=wp.int32, device=device)
        if n_rows == 0:
            _launch.zero_(offsets)
        expanded = bsr_from_csr(
            2 * n_rows,
            2 * int(matrix.ncol),
            offsets,
            _launch.empty(capacity, dtype=wp.int32, device=device),
            _launch.empty(capacity, dtype=wp.float64, device=device),
            nnz=4 * int(matrix.nnz),
        )
        # The entry holds the block arrays, so the identities in its key cannot be reused.
        _EXPANSION_CACHE[matrix] = (
            (identity, (matrix.offsets, matrix.columns, matrix.values)),
            expanded,
        )
    if n_rows > 0:
        _launch.launch(
            kernel_array.expand_block_csr_2x2,
            dim=n_rows,
            inputs=[matrix.offsets, matrix.columns, matrix.values],
            outputs=[expanded.offsets, expanded.columns, expanded.values],
            device=device,
        )
    return expanded


def csr_key_buffers(
    count: int, device: wp.DeviceLike
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32]]:
    """
    Uninitialized ``(keys, order)`` buffers for one [`csr_from_keys`][ordito.array.csr_from_keys].

    Both are ``2 * count`` long because ``warp.utils.radix_sort_pairs`` sorts in place with its
    upper halves as scratch; a producer writes entry ``i``'s key into ``keys[i]`` and its payload
    (usually ``i`` itself, or anything that locates the entry's value) into ``order[i]``, for
    ``i < count``, and never touches the upper halves.

    Parameters
    ----------
    count
        The number of keys the producer writes, counting duplicates.
    device
        Warp device for both buffers.

    Returns
    -------
    keys, order
        ``(2 * count,)`` each.

    See Also
    --------
    [`csr_from_keys`][ordito.array.csr_from_keys]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    keys, order = od.array.csr_key_buffers(3, wp.get_device())
    print(keys.shape, order.shape)  # (6,) (6,)
    ```
    """
    keys, order = _launch.sort_buffers(count, wp.uint64, device)
    return keys, order


def csr_from_keys(
    keys: wp.array[wp.uint64], order: wp.array[wp.int32], count: int, n_rows: int, n_cols: int
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Sort row-major entry keys and return the CSR pattern they spell, with each entry's positions.

    A producer writes ``count`` keys ``row * n_cols + col`` -- ``kernels/array.csr_key``, which
    maps an index outside the matrix to the sentinel ``n_rows * n_cols`` -- with a payload each,
    into [`csr_key_buffers`][ordito.array.csr_key_buffers]. This sorts them in place (stably, and
    only over the bits ``n_rows * n_cols`` needs), keeps each run of equal in-range keys as one
    entry and drops the sentinels. Entry ``e``'s contributors are the payloads
    ``order[starts[e] : starts[e + 1]]``, in the order the producer wrote them, so a value kernel
    can form the entry's value deterministically. Large sorts on a CUDA device read a few flags back
    to the host, so they cannot be recorded into a graph.

    Parameters
    ----------
    keys, order
        ``(2 * count,)`` sort buffers, holding the keys and payloads in their first halves. Both
        are sorted in place, and both upper halves are overwritten.
    count
        The number of keys written.
    n_rows, n_cols
        The matrix shape the keys encode.

    Returns
    -------
    offsets
        ``(n_rows + 1,)`` row bounds, total-terminated.
    columns
        ``(count,)`` sorted column index of each entry, per row, of which the first
        ``offsets[-1]`` are written.
    starts
        ``(count + 1,)`` sorted positions: entry ``e``'s first sorted position is ``starts[e]`` and
        ``starts[offsets[-1]]`` closes the last. A view of ``keys``' upper half.

    See Also
    --------
    [`csr_from_triplets`][ordito.array.csr_from_triplets]
    [`bsr_from_csr`][ordito.array.bsr_from_csr]

    Examples
    --------
    Four keys of a 2 x 3 matrix: ``(0, 1)`` twice, ``(1, 2)`` once, and the sentinel ``6``, which
    is dropped. Entry 0 collects payloads 0 and 2:

    ```python
    import warp as wp

    import ordito as od

    keys, order = od.array.csr_key_buffers(4, wp.get_device())
    wp.copy(keys, wp.array([1, 5, 1, 6], dtype=wp.uint64))
    wp.copy(order, wp.array([0, 1, 2, 3], dtype=wp.int32))
    offsets, columns, starts = od.array.csr_from_keys(keys, order, 4, 2, 3)
    print(offsets.numpy().tolist())  # [0, 1, 2]
    print(columns.numpy()[:2].tolist())  # [1, 2]
    print(starts.numpy()[:3].tolist())  # [0, 2, 3]
    print(order.numpy()[:3].tolist())  # [0, 2, 1]
    ```
    """
    device = keys.device
    if count == 0:
        return (
            _launch.zeros(n_rows + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.zeros(1, dtype=wp.int32, device=device),
        )
    # Every bound is written by ``csr_from_runs``, the empty matrix's too.
    offsets = _launch.empty(n_rows + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(count, dtype=wp.int32, device=device)
    sentinel = n_rows * n_cols
    sort_row_keys(keys, order, count, n_rows, n_cols)
    # The entries' sorted positions live in the key buffer's upper half, sort scratch too: its
    # ``count`` 8-byte slots hold ``count + 1`` 4-byte ones. ``keys`` and ``order`` are one
    # allocation, which every caller holds while it reads ``starts`` beside ``order``, so the alias
    # costs no memory and saves an allocation.
    starts = _launch.alias(keys, wp.int32, 8 * count, count + 1)
    # The run flags and their scan live in the payload buffer's upper half, which is sort scratch.
    inclusive = _launch.view(order, count, 2 * count)
    if wp.get_device(device).is_cpu:
        # The CPU runs a launch's threads in turn: one thread flags, counts and places every
        # position, the same writes in the same order as the three passes below.
        _launch.launch(
            kernel_array.csr_from_sorted_keys_serial,
            dim=1,
            inputs=[
                keys,
                wp.uint64(sentinel),
                wp.int32(n_rows),
                wp.uint64(n_cols),
                inclusive,
                offsets,
                columns,
                starts,
            ],
            device=device,
        )
        return offsets, columns, starts
    _launch.launch(
        kernel_array.csr_run_flags,
        dim=count,
        inputs=[keys, wp.uint64(sentinel), inclusive],
        device=device,
    )
    _launch.array_scan(inclusive, out_array=inclusive, inclusive=True)
    _launch.launch(
        kernel_array.csr_from_runs,
        dim=count,
        inputs=[
            keys,
            inclusive,
            wp.uint64(sentinel),
            wp.int32(n_rows),
            wp.uint64(n_cols),
            offsets,
            columns,
            starts,
        ],
        device=device,
    )
    return offsets, columns, starts


def csr_from_triplets(
    n_rows: int,
    n_cols: int,
    rows: odt.ArrayNdInt32,
    cols: odt.ArrayNdInt32,
    values: wp.array[odt.Block, Any],
    *,
    prune_numerical_zeros: bool = False,
) -> odt.BsrMatrix[odt.Block]:
    """
    Assemble a sparse matrix from coordinate triplets, summing duplicates.

    The replacement for ``warp.sparse.bsr_from_triplets`` over 1x1 or matrix blocks: a triplet
    whose row or column is outside the matrix is dropped and duplicates are summed in a fixed order,
    so a build repeats bit for bit. Nothing is read back but on a CUDA device from half a million
    triplets, where the build makes two or three small readbacks. It allocates a fraction of
    ``bsr_from_triplets``' scratch. Assemblers whose sparsity follows from
    the mesh write their keys directly with [`csr_from_keys`][ordito.array.csr_from_keys] and
    never materialize the triplets at all.

    Parameters
    ----------
    n_rows, n_cols
        Matrix shape in blocks.
    rows, cols
        ``(n_triplets,)`` ``wp.int32`` block coordinates, one per triplet.
    values
        ``(n_triplets,)`` blocks, one per triplet; its dtype is the matrix's block type
        (``wp.float32``, ``wp.float64``, ``wp.int32`` or ``wp.mat22d``).
    prune_numerical_zeros
        Drop every entry whose *summed* value is exactly zero -- including one whose triplets
        cancel. ``bsr_from_triplets`` instead drops zero-valued triplets before summing and keeps
        an entry that sums to zero, so the two differ only in stored zeros.

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, n_cols)`` assembled matrix. Its ``nnz`` is the triplet count as an upper
        bound until ``nnz_sync()``, exactly as after ``bsr_from_triplets``.

    Raises
    ------
    ValueError
        If ``rows``, ``cols`` and ``values`` differ in length.
    RuntimeError
        If they are not all on one device.
    KeyError
        If ``values``' dtype is not one of the four supported block types.

    See Also
    --------
    [`csr_from_keys`][ordito.array.csr_from_keys]
    [`triplet_buffers`][ordito.array.triplet_buffers]

    Examples
    --------
    The matrix ``[[2, 0], [2, 3]]``, whose ``(0, 0)`` entry is given as two triplets:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([0, 1, 0, 1], dtype=wp.int32)
    cols = wp.array([0, 1, 0, 0], dtype=wp.int32)
    values = wp.array([1.0, 3.0, 1.0, 2.0], dtype=wp.float32)
    matrix = od.array.csr_from_triplets(2, 2, rows, cols, values)
    print(matrix.nnz_sync())  # 3
    print(matrix.offsets.numpy().tolist())  # [0, 1, 3]
    print(matrix.columns.numpy()[:3].tolist())  # [0, 0, 1]
    print(matrix.values.numpy()[:3].tolist())  # [2.0, 2.0, 3.0]
    ```
    """
    require_same_device(rows=rows, cols=cols, values=values)
    count = rows.size
    if cols.size != count or int(values.shape[0]) != count:
        raise ValueError(
            f"rows, cols and values must have equal length, got {count}, {cols.size} and "
            f"{values.shape[0]}"
        )
    device = rows.device
    if count == 0:
        return bsr_from_csr(
            n_rows,
            n_cols,
            _launch.zeros(n_rows + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=values.dtype, device=device),
        )
    if not prune_numerical_zeros:
        by_rows = csr_table_by_rows(
            n_rows, n_cols, kernel_array.CSR_FROM_COLUMNS, rows, cols, 1, values, values.dtype
        )
        if by_rows is not None:
            return bsr_from_csr(n_rows, n_cols, *by_rows)
    keys, order = csr_key_buffers(count, device)
    if prune_numerical_zeros:
        # Zero-valued triplets are never sorted: they cannot change a sum, so this only saves work.
        _launch.launch(
            kernel_array.COO_KEYS_NONZERO[values.dtype],
            dim=count,
            inputs=[
                rows,
                cols,
                values,
                wp.int32(n_rows),
                wp.int32(n_cols),
                values.dtype(),
                keys,
                order,
            ],
            device=device,
        )
    else:
        _launch.launch(
            kernel_array.coo_keys,
            dim=count,
            inputs=[rows, cols, wp.int32(n_rows), wp.int32(n_cols), keys, order],
            device=device,
        )
    return _csr_from_coo_keys(
        n_rows, n_cols, keys, order, values, prune_numerical_zeros=prune_numerical_zeros
    )


def csr_from_coo_keys(
    n_rows: int,
    n_cols: int,
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[odt.Block, Any],
    *,
    prune_numerical_zeros: bool = False,
) -> odt.BsrMatrix[odt.Block]:
    """
    Assemble a sparse matrix from written entry keys, summing each key's ``values``.

    [`csr_from_triplets`][ordito.array.csr_from_triplets] for a producer that writes the keys
    itself: slot ``i < n_triplets`` of [`csr_key_buffers`][ordito.array.csr_key_buffers] holds
    ``kernels/array.csr_key(row, col, n_rows, n_cols)`` and an index into ``values``, so no
    ``rows`` / ``cols`` buffers are written only to be packed. Duplicates are summed in slot order
    and an out-of-range entry (the sentinel key) is dropped, exactly as there.

    Parameters
    ----------
    n_rows, n_cols
        Matrix shape in blocks.
    keys, order
        ``(2 * n_triplets,)`` sort buffers holding the keys and the value indices in their first
        halves. Both are sorted in place, and ``order``'s upper half is overwritten.
    values
        ``(n_triplets,)`` blocks the payloads index (``wp.float32``, ``wp.float64``, ``wp.int32``
        or ``wp.mat22d``).
    prune_numerical_zeros
        Drop every entry whose *summed* value is exactly zero, as
        [`csr_from_triplets`][ordito.array.csr_from_triplets] does. That build also gives each
        zero-valued triplet the sentinel key before sorting, which changes no sum; a producer
        writing its own keys may do the same (``kernels/array.csr_key_nonzero``).

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, n_cols)`` assembled matrix. Its ``nnz`` is ``n_triplets`` as an upper bound
        until ``nnz_sync()``, as after [`csr_from_triplets`][ordito.array.csr_from_triplets].

    Raises
    ------
    ValueError
        If ``keys`` or ``order`` is not ``2 * n_triplets`` long.

    See Also
    --------
    [`csr_from_triplets`][ordito.array.csr_from_triplets]
    [`csr_from_keys`][ordito.array.csr_from_keys]
        The pattern alone, for a producer forming its values per entry.

    Examples
    --------
    The matrix ``[[2, 0], [0, 3]]``, its ``(0, 0)`` entry written as two keys:

    ```python
    import warp as wp

    import ordito as od

    keys, order = od.array.csr_key_buffers(3, wp.get_device())
    wp.copy(keys, wp.array([0, 3, 0], dtype=wp.uint64))
    wp.copy(order, wp.array([0, 1, 2], dtype=wp.int32))
    values = wp.array([1.0, 3.0, 1.0], dtype=wp.float32)
    matrix = od.array.csr_from_coo_keys(2, 2, keys, order, values)
    print(matrix.offsets.numpy().tolist())  # [0, 1, 2]
    print(matrix.values.numpy()[:2].tolist())  # [2.0, 3.0]
    ```
    """
    count = int(values.shape[0])
    if keys.size != 2 * count or order.size != 2 * count:
        raise ValueError(
            f"keys and order must have length {2 * count}, got {keys.size} and {order.size}"
        )
    if count == 0:
        device = keys.device
        return bsr_from_csr(
            n_rows,
            n_cols,
            _launch.zeros(n_rows + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=values.dtype, device=device),
        )
    return _csr_from_coo_keys(
        n_rows, n_cols, keys, order, values, prune_numerical_zeros=prune_numerical_zeros
    )


def csr_transpose(matrix: odt.BsrMatrix[odt.Block]) -> odt.BsrMatrix[odt.Block]:
    """
    Transpose a sparse matrix of scalar blocks.

    The entries keep their values bit for bit and every row of the result is sorted by column, as
    ``warp.sparse.bsr_transposed`` returns them. Nothing is read back but on a CUDA device from half
    a million entries, where two small readbacks are.

    Parameters
    ----------
    matrix
        ``(n_rows, n_cols)`` compact matrix of ``wp.float32``, ``wp.float64`` or ``wp.int32``
        entries. Its ``nnz`` may be a capacity (the stored entries are ``offsets[-1]``).

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_cols, n_rows)`` transpose, its ``nnz`` the same count ``matrix.nnz`` records.

    Raises
    ------
    ValueError
        If ``matrix`` has blocks larger than 1x1.

    See Also
    --------
    [`csr_from_triplets`][ordito.array.csr_from_triplets]

    Examples
    --------
    The transpose of ``[[1, 0], [2, 3]]`` is ``[[1, 2], [0, 3]]``:

    ```python
    import warp as wp

    import ordito as od

    rows = wp.array([0, 1, 1], dtype=wp.int32)
    cols = wp.array([0, 0, 1], dtype=wp.int32)
    values = wp.array([1.0, 2.0, 3.0], dtype=wp.float32)
    transpose = od.array.csr_transpose(od.array.csr_from_triplets(2, 2, rows, cols, values))
    print(transpose.offsets.numpy().tolist())  # [0, 2, 3]
    print(transpose.columns.numpy()[:3].tolist())  # [0, 1, 1]
    print(transpose.values.numpy()[:3].tolist())  # [1.0, 2.0, 3.0]
    ```
    """
    if matrix.block_shape != (1, 1):
        raise ValueError(f"csr_transpose takes 1x1 blocks, got {matrix.block_shape}")
    n_rows = int(matrix.nrow)
    n_cols = int(matrix.ncol)
    count = int(matrix.nnz)
    device = matrix.values.device
    if count == 0 or n_rows == 0:
        return bsr_from_csr(
            n_cols,
            n_rows,
            _launch.zeros(n_cols + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=matrix.values.dtype, device=device),
            nnz=0,
        )
    dtype = matrix.values.dtype

    def tally(offsets: wp.array[wp.int32], findings: wp.array[wp.int32]) -> None:
        _launch.launch(
            kernel_array.count_transposed_entries,
            dim=n_rows,
            inputs=[matrix.offsets, matrix.columns, n_cols, offsets, findings],
            device=device,
        )

    def scatter(
        offsets: wp.array[wp.int32], columns: wp.array[wp.int32], values: wp.array[Any]
    ) -> None:
        _launch.launch(
            kernel_array.SCATTER_TRANSPOSED_ENTRIES[dtype],
            dim=n_rows,
            inputs=[matrix.offsets, matrix.columns, matrix.values, offsets, columns, values],
            device=device,
        )

    by_rows = csr_by_rows(n_cols, count, dtype, device, tally, scatter)
    if by_rows is not None:
        return bsr_from_csr(n_cols, n_rows, *by_rows)
    # The entries run row-major, so the transpose's columns (the rows) are in slot order: the
    # keys' column field is padded and the sort orders the row bits alone.
    key_cols = _column_ordered_key_cols(n_rows)
    keys, order = csr_key_buffers(count, device)
    _launch.launch(
        kernel_array.csr_transposed_keys,
        dim=n_rows,
        inputs=[
            matrix.offsets,
            matrix.columns,
            wp.int32(n_rows),
            wp.int32(n_cols),
            wp.int32(n_rows if key_cols is None else key_cols),
            keys,
            order,
        ],
        device=device,
    )
    # Every key is distinct, so each run is one entry and its "sum" is its own value.
    return _csr_from_coo_keys(
        n_cols, n_rows, keys, order, odt.as_dense(matrix.values[:count]), key_cols=key_cols
    )


def _csr_from_coo_keys(
    n_rows: int,
    n_cols: int,
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    values: wp.array[odt.Block, Any],
    *,
    prune_numerical_zeros: bool = False,
    key_cols: int | None = None,
) -> odt.BsrMatrix[odt.Block]:
    """
    Sort written COO keys and assemble the matrix they spell, summing each run of ``values``.

    ``keys`` / ``order`` are [`csr_key_buffers`][ordito.array.csr_key_buffers] holding one
    ``kernels/array.csr_key`` and one index into ``values`` per slot in their first halves.
    ``key_cols`` is ``_column_ordered_key_cols``' width for keys written with it in place of
    ``n_cols``, their columns non-decreasing in slot order within each row: the stable sort then
    orders the row bits alone.
    """
    count = int(values.shape[0])
    device = keys.device
    # Every bound is written by the placing pass, the empty matrix's too.
    offsets = _launch.empty(n_rows + 1, dtype=wp.int32, device=device)
    columns = _launch.empty(count, dtype=wp.int32, device=device)
    summed = _launch.empty(count, dtype=values.dtype, device=device)
    # A column field of ``key_cols``, a power of two, is the key's low bits; the radix sort is
    # stable on both devices, so with the columns already in slot order each row's run comes out
    # column-sorted from a sort of the bits above it.
    begin_bit = 0 if key_cols is None else (key_cols - 1).bit_length()
    if key_cols is None:
        key_cols = n_cols
    sentinel = n_rows * key_cols
    _launch.radix_sort_pairs(
        keys, order, count=count, begin_bit=begin_bit, end_bit=_launch.key_bits(sentinel + 1)
    )
    # One pass flags the entries (pruning on each run's sum), one scan numbers the kept ones, and
    # one pass places them, summing each run where it lands; the flags and their scan live in the
    # payload buffer's upper half, which is sort scratch.
    flags = _launch.view(order, count, 2 * count)
    if wp.get_device(device).is_cpu:
        # The CPU runs a launch's threads in turn: one thread flags, counts and places every
        # position, the same writes in the same order as the three passes below.
        _launch.launch(
            kernel_array.CSR_FROM_COO_KEYS_SERIAL[values.dtype],
            dim=1,
            inputs=[
                keys,
                order,
                values,
                wp.uint64(sentinel),
                values.dtype(),
                wp.int32(1 if prune_numerical_zeros else 0),
                wp.int32(n_rows),
                wp.uint64(key_cols),
                flags,
                offsets,
                columns,
                summed,
            ],
            device=device,
        )
        return bsr_from_csr(n_rows, n_cols, offsets, columns, summed)
    if prune_numerical_zeros:
        _launch.launch(
            kernel_array.CSR_NONZERO_RUN_FLAGS[values.dtype],
            dim=count,
            inputs=[keys, order, values, wp.uint64(sentinel), values.dtype(), flags],
            device=device,
        )
    else:
        _launch.launch(
            kernel_array.csr_run_flags,
            dim=count,
            inputs=[keys, wp.uint64(sentinel), flags],
            device=device,
        )
    _launch.array_scan(flags, out_array=flags, inclusive=True)
    _launch.launch(
        kernel_array.CSR_FROM_FLAGGED_RUNS[values.dtype],
        dim=count,
        inputs=[
            keys,
            order,
            values,
            flags,
            wp.uint64(sentinel),
            wp.int32(n_rows),
            wp.uint64(key_cols),
            offsets,
            columns,
            summed,
        ],
        device=device,
    )
    return bsr_from_csr(n_rows, n_cols, offsets, columns, summed)


def index_sparse(
    n_rows: int,
    indices: odt.Array2dInt32,
    data: wp.array[wp.Scalar] | None = None,
    dtype: type[wp.Scalar] | None = None,
    *,
    prune_numerical_zeros: bool = True,
) -> odt.BsrMatrix[wp.Scalar]:
    """
    Build a sparse row/column incidence matrix from flat index columns.

    This mirrors ``trimesh.geometry.index_sparse``, but returns a ``warp.sparse.BsrMatrix``
    in 1x1 BSR (CSR) form instead of ``scipy.sparse.coo_matrix``.

    Parameters
    ----------
    n_rows
        Number of matrix rows (e.g. vertex count). Matrix shape is ``(n_rows, len(indices))``.
    indices
        ``(m, d)`` index rows — typically ``mesh.faces`` with three vertex indices per face.
    data
        ``(m * d,)`` optional values. If omitted, ``wp.ones`` is used; see ``dtype``.
    dtype
        Scalar type for ``wp.ones`` when ``data`` is ``None`` (defaults to ``wp.float32`` if
        ``dtype`` is ``None``). When ``data`` and ``dtype`` are provided, the values of the
        matrix are cast to ``dtype``.
    prune_numerical_zeros
        Forwarded to [`csr_from_triplets`][ordito.array.csr_from_triplets].

    Returns
    -------
    warp.sparse.BsrMatrix
        ``(n_rows, len(indices))`` sparse matrix with 1x1 blocks.

    Raises
    ------
    ValueError
        If ``data`` is given and its size differs from ``indices.size``.
    RuntimeError
        If ``indices`` and ``data`` are not all on one device.

    Examples
    --------
    The vertex-face incidence of two triangles; multiplying by ones counts each vertex's faces:

    ```python
    import warp as wp
    import warp.sparse as wps

    import ordito as od

    faces = wp.array([[0, 1, 2], [2, 1, 3]], dtype=wp.int32)
    incidence = od.array.index_sparse(4, faces)
    print(incidence.shape)  # (4, 2)
    ones = wp.ones(2, dtype=wp.float32)
    print(wps.bsr_mv(incidence, ones).numpy().tolist())  # [1.0, 2.0, 2.0, 1.0]
    ```
    """
    require_same_device(indices=indices, data=data)
    prune_numerical_zeros = prune_numerical_zeros and data is not None
    if data is None:
        by_rows = csr_table_by_rows(
            n_rows,
            int(indices.shape[0]),
            kernel_array.CSR_FROM_INDEX_ROWS,
            indices,
            None,
            int(indices.shape[1]),
            None,
            dtype if dtype is not None else wp.float32,
        )
        if by_rows is not None:
            return bsr_from_csr(n_rows, int(indices.shape[0]), *by_rows)
        data = cast(
            "wp.array[wp.Scalar]",
            _launch.ones(
                indices.size,
                dtype=dtype if dtype is not None else wp.float32,
                device=indices.device,
            ),
        )
    else:
        if data.size != indices.size:
            raise ValueError(
                f"data must have the same size as indices, got {data.size} and {indices.size}"
            )
        if dtype is not None and data.dtype != dtype:
            data = astype(data, dtype)

    n_cols, n_repeats = indices.shape
    count = indices.size
    device = indices.device
    if count == 0:
        return bsr_from_csr(
            n_rows,
            n_cols,
            _launch.zeros(n_rows + 1, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=wp.int32, device=device),
            _launch.empty(0, dtype=data.dtype, device=device),
        )
    # The triplets' keys straight from the index rows: a zero-valued triplet adds nothing to its
    # entry's sum, so pruning on the sums needs no keys of its own.
    # The index rows run in column order, so the keys' column field is padded and the sort
    # orders the row bits alone.
    key_cols = _column_ordered_key_cols(n_cols)
    keys, order = csr_key_buffers(count, device)
    _launch.launch(
        kernel_array.index_sparse_keys,
        dim=count,
        inputs=[
            indices.flatten(),
            wp.int32(n_repeats),
            wp.int32(n_rows),
            wp.int32(n_cols if key_cols is None else key_cols),
        ],
        outputs=[keys, order],
        device=device,
    )
    return _csr_from_coo_keys(
        n_rows,
        n_cols,
        keys,
        order,
        data,
        prune_numerical_zeros=prune_numerical_zeros,
        key_cols=key_cols,
    )


def _column_ordered_key_cols(n_cols: int) -> int | None:
    """
    Power-of-two column field for keys written in column order, or ``None`` past ``int32``.

    A producer whose slots already run in column order within each row (``index_sparse``'s index
    rows, ``csr_transpose``'s row-major entries) writes ``csr_key`` with this in place of
    ``n_cols`` and hands it to ``_csr_from_coo_keys`` as ``key_cols``, whose sort then skips the
    column bits.
    """
    width = 1 << (n_cols - 1).bit_length()
    return width if width <= 1 << 30 else None


def isin(
    elements: odt.ArrayNd, test_elements: wp.array[wp.Int], *, max_index: int | None = None
) -> wp.array[wp.bool]:
    """
    Test whether each element appears in ``test_elements`` (``numpy.isin`` for integers).

    Works for every Warp integer dtype -- ``int8`` through ``int64``, ``uint8`` through ``uint64``
    -- and for negative values. Both arrays must share one dtype.

    Two strategies, chosen by the value **span** ``max - min + 1`` taken over both inputs together.
    When the span is modest relative to ``len(test_elements)``, membership is a boolean lookup table
    indexed by ``value - min`` (fast for dense mesh indices). Otherwise ``test_elements`` is sorted
    and each query is a binary search, which keeps memory bounded when the values are sparse in
    their dtype.

    Parameters
    ----------
    elements
        Integer array of **any rank** on the target device. Membership is a per-element predicate,
        so the array is flattened, tested, and the result reshaped back; nothing in the two
        strategies looks at the shape.
    test_elements
        ``(n_test,)`` values to test membership against, of the same dtype as ``elements``.
    max_index
        Optional exclusive upper bound on the values of **both** arrays, which must then be
        non-negative -- the same escape hatch, and the same shape of it, as
        [`hash_indices_rows`][ordito.grouping.hash_indices_rows]' ``max_index``. Supplying it
        pins the strategy to the direct-index table and skips the two ``ordito.reduce.minmax``
        reductions that would otherwise infer the span, and with them two host readbacks that
        serialise the device pipeline. Must be positive. Pass it wherever the bound is structural,
        as it is for any buffer of mesh vertex indices.

    Returns
    -------
    wp.array[wp.bool]
        ``elements.shape`` membership mask. All ``False`` when either input is empty.

    Raises
    ------
    TypeError
        If either array is not an integer dtype, or the two dtypes differ.
    ValueError
        If ``max_index`` is not positive.

    Warnings
    --------
    A ``max_index`` smaller than the true maximum is a wrong answer, not a raise: a value at or
    above it reads as absent, however far above it lies and on either side of the comparison.
    Unlike [`hash_indices_rows`][ordito.grouping.hash_indices_rows]' bound it is at least
    memory-safe, because the table lookup range-guards each slot.

    See Also
    --------
    [`indices_to_mask`][ordito.array.indices_to_mask]
    [`sortable_dtype`][ordito.typing.sortable_dtype]
    [`numpy.isin`][]

    Notes
    -----
    Dtypes narrower than four bytes are widened to ``int32`` / ``uint32`` (the
    [`sortable_dtype`][ordito.typing.sortable_dtype] rule) before either strategy runs: Warp's
    radix sort does not accept them, and neither does the tiled min/max reduction the span needs.

    There is no ``assume_unique``, and its absence is deliberate rather than an omission:
    [`numpy.isin`][] gains from one because the sort path behind it calls [`numpy.unique`][] on both
    arrays first, and neither strategy here dedups anything -- the table is an idempotent scatter
    and the binary search is over the sorted keys as given, so duplicates on either side are already
    free. What the two strategies *do* pay for is inferring the value span, which is why the
    guarantee this takes is a bound rather than a uniqueness claim.

    Without ``max_index``: two host readbacks, one min/max reduction per input, which is what
    selects the strategy and anchors the table.

    Examples
    --------
    Mirrors [`numpy.isin`][], negative values included:

    ```python
    import warp as wp

    import ordito as od

    elements = wp.array([0, 3, 5, 7, -2], dtype=wp.int32)
    test_elements = wp.array([7, 0, -2], dtype=wp.int32)
    mask = od.array.isin(elements, test_elements)
    print(mask.numpy().tolist())  # [True, False, False, True, True]
    ```
    """
    device = elements.device
    dtype = elements.dtype
    if dtype != test_elements.dtype:
        raise TypeError(
            f"isin requires one dtype for both arrays, got {dtype} and {test_elements.dtype}"
        )
    if not wp.types.type_is_int(dtype) or dtype == wp.bool:
        raise TypeError(f"isin requires an integer dtype, got {dtype}")

    if max_index is not None and max_index <= 0:
        raise ValueError(f"max_index must be positive, got {max_index}")

    k = test_elements.size
    if k == 0 or int(elements.size) == 0:
        return _launch.zeros(elements.shape, dtype=wp.bool, device=device)

    is_flat = int(elements.ndim) == 1
    # Either input may be widened below, to a dtype chosen at runtime.
    elements_flat: odt.ArrayNd = elements if is_flat else elements.flatten()
    tests: odt.ArrayNd = test_elements
    # Widen sub-32-bit dtypes once, up front: neither ``reduce.minmax`` nor the radix sort accepts
    # them, and a widened span cannot overflow the type it is measured in (int8's span reaches 256).
    if wp.types.type_size_in_bytes(dtype) < 4:
        wide = odt.sortable_dtype(dtype)
        elements_flat = astype(elements_flat, wide)
        tests = astype(tests, wide)

    if max_index is not None:
        # A supplied bound is the whole point of the keyword: it is what the two reductions below
        # would have inferred, so it also settles the strategy -- a caller who knows the values are
        # dense mesh indices is describing exactly the table's best case, and honouring a
        # ``_ISIN_MASK_SIZE_FACTOR`` test here would spend the readback to reach the same branch.
        return _reshaped(_isin_lookup_mask(elements_flat, tests, max_index, 0), elements)

    # One ``(min, max)`` accumulator over both inputs, for a single readback: on CUDA one launch
    # over their concatenation; on the CPU the tiled kernel once per input, folding into what the
    # buffer holds, since its ``tile_load`` vectorizes where a lane-strided loop does not.
    reduce_dtype = elements_flat.dtype
    bounds = _launch.pattern(
        [odt.dtype_max(reduce_dtype), odt.dtype_min(reduce_dtype)],
        dtype=reduce_dtype,
        device=device,
    )
    if wp.get_device(device).is_cuda:
        _launch.launch_tiled(
            kernel_reduce.MINMAX_PAIR_1D[reduce_dtype],
            dim=[kernel_reduce.blocks_1d(elements_flat.size + tests.size)],
            inputs=[elements_flat, tests],
            outputs=[bounds],
            block_dim=TILE_1D,
            device=device,
        )
    else:
        for values in (elements_flat, tests):
            _launch.launch_tiled(
                kernel_reduce.MINMAX1D_TILED[reduce_dtype],
                dim=[kernel_reduce.blocks_1d(values.size)],
                inputs=[values, bounds],
                block_dim=TILE_1D,
                device=device,
            )
    offset, high = (int(bound) for bound in read_values(bounds, 0, 2))
    span = high - offset + 1
    if span <= _ISIN_MASK_SIZE_FACTOR * k:
        out_flat = _isin_lookup_mask(elements_flat, tests, span, offset)
    else:
        sorted_tests = _sorted_copy(tests)
        out_flat = _launch.empty(elements_flat.shape, dtype=wp.bool, device=device)
        _launch.launch(
            kernel_array.ISIN_LOOKUP_SORTED[elements_flat.dtype],
            dim=elements_flat.size,
            inputs=[elements_flat, sorted_tests, out_flat],
            device=device,
        )

    return _reshaped(out_flat, elements)


def _reshaped(out_flat: wp.array[wp.bool], elements: odt.ArrayNd) -> wp.array[wp.bool]:
    """Restore ``elements``' shape on a per-element answer computed over its flattened view."""
    return out_flat if int(elements.ndim) == 1 else out_flat.reshape(elements.shape)


def _isin_lookup_mask(
    elements_flat: wp.array[wp.Scalar], test_elements: wp.array[wp.Scalar], span: int, offset: int
) -> wp.array[wp.bool]:
    # The table is anchored at ``offset`` (the global minimum over both inputs) rather than at zero,
    # so it holds negative values and stays span-sized instead of max-sized. Anchoring at zero
    # instead is a *silent wrong answer* for negative input: ``mark_membership_mask`` drops the
    # negative test values as out of range, so they read back as absent. A caller-supplied
    # ``max_index`` anchors at zero precisely because it asserts the values are non-negative.
    #
    # Each side is one guarded launch that shifts and then marks or reads -- see
    # ``kernels/array.py::isin_mark_table`` / ``isin_lookup_mask`` for what that buys and why the
    # guard is required.
    #
    # ``last`` is the largest value the table holds, and both sides are shifted through it so that
    # ``shifted_index`` range-tests before it narrows to int32. Computing it here in Python
    # integers is exact: on the inferred path it is the maximum over both inputs, and on the
    # ``max_index`` path it is ``max_index - 1``, so it is representable in ``dtype`` by
    # construction where ``offset + span`` need not be.
    device = elements_flat.device
    dtype = elements_flat.dtype
    anchor = dtype(offset)
    last = dtype(offset + span - 1)
    membership_wp = _launch.zeros(span, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_array.ISIN_MARK_TABLE[dtype],
        dim=test_elements.size,
        inputs=[test_elements, anchor, last, membership_wp],
        device=device,
    )
    out_mask = _launch.empty(elements_flat.size, dtype=wp.bool, device=device)
    _launch.launch(
        kernel_array.ISIN_LOOKUP_MASK[dtype],
        dim=elements_flat.size,
        inputs=[elements_flat, anchor, last, membership_wp, out_mask],
        device=device,
    )
    return out_mask


def _sorted_copy(values: _ArrayT) -> _ArrayT:
    """
    Ascending-sorted copy of a 1D scalar array.

    The copy is ``sort_and_argsort``'s view of its own key buffer, which the view keeps alive; both
    callers read it once and drop it, so it is not cloned out of the double-width buffer.
    """
    if values.size <= 1:
        return values
    return sort_and_argsort(values)[0]


def flatnonzero(values: wp.array[wp.bool] | wp.array[wp.Scalar]) -> wp.array[wp.int32]:
    """
    Return the indices of the non-zero entries of a 1D array (``numpy.flatnonzero``).

    Takes a boolean mask, which is the common case, or any scalar array — every non-zero value
    selects its index, exactly as ``numpy.flatnonzero`` does, so ``-2`` and ``3`` both count and
    only ``0`` does not.

    Parameters
    ----------
    values
        ``(n,)`` ``wp.bool`` mask, or a ``wp.int32`` / float / other scalar array, on the target
        device.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_nonzero,)`` selected indices on ``values.device``, ascending, ``n_nonzero`` the
        number of non-zero entries. Empty when nothing is non-zero.

    Raises
    ------
    ValueError
        If ``values`` is not rank-1.

    See Also
    --------
    [`indices_to_mask`][ordito.array.indices_to_mask]
    [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]
    [`numpy.flatnonzero`][]

    Examples
    --------
    Mirrors [`numpy.flatnonzero`][], for a mask or any scalar array:

    ```python
    import warp as wp

    import ordito as od

    mask = wp.array([False, True, True, False], dtype=wp.bool)
    print(od.array.flatnonzero(mask).numpy().tolist())  # [1, 2]
    values = wp.array([0, 2, 0, -1, 5], dtype=wp.int32)
    print(od.array.flatnonzero(values).numpy().tolist())  # [1, 3, 4]
    ```
    """
    if int(values.ndim) != 1:
        raise ValueError(f"flatnonzero requires a 1D array, got ndim={values.ndim}")

    device = values.device
    n = values.size
    if n == 0:
        return _launch.empty(0, dtype=wp.int32, device=device)

    if values.dtype == wp.bool and wp.get_device(device).is_cuda and n >= _FLATNONZERO_BITS_FROM:
        # The mask through its ranked bitmask: a 32nd of the flags' bytes.
        n_words = (n + 31) // 32
        buffer = _launch.zeros(2 * n_words, dtype=wp.int32, device=device)
        words = _launch.view_as(_launch.view(buffer, 0, n_words), wp.uint32)
        ranks = _launch.view(buffer, n_words, 2 * n_words)
        _launch.launch(
            kernel_array.mask_ballot_bits,
            dim=n,
            inputs=[values],
            outputs=[words, ranks],
            device=device,
        )
        # The set-bit count sizes the output.
        count = scan_count(ranks)
        out_indices = _launch.empty(count, dtype=wp.int32, device=device)
        if count > 0:
            dim, by_rank = _launch.set_bit_launch(n, count, device)
            _launch.launch(
                kernel_array.set_bit_positions,
                dim=dim,
                inputs=[words, ranks, by_rank],
                outputs=[out_indices],
                device=device,
            )
        return out_indices
    # One buffer for the flags and their scan: the flags are written into it and scanned in place.
    inclusive = _launch.empty(n, dtype=wp.int32, device=device)
    if values.dtype == wp.bool:
        # A mask needs its own kernel: ``wp.Scalar`` does not instantiate for ``wp.bool``, so
        # ``nonzero_flag`` cannot serve one. For every other dtype the plain cast that kernel
        # replaces would copy the *values*, and the scan below would then sum them instead of
        # counting them.
        _launch.launch(kernel_array.bool_flags, dim=n, inputs=[values, inclusive], device=device)
    else:
        _launch.map(kernel_array.nonzero_flag, values, out=inclusive)

    return flatnonzero_in_place(inclusive)


# A mask's flags as counted ballot bits on CUDA from this many entries
# (``kernels/array.mask_ballot_bits``, ``set_bit_positions``): the bits' zeroed buffer and views
# cost ~10 us of host over the flags' ``empty``, and they save the flags' 16 bytes an entry of
# writing, scanning and reading. CUDA bits/flags, interleaved in one process: 1.32-1.38x to 1 M
# entries, 1.15-1.29x at 2-2.6 M, 0.88-0.98x at 8 M, 0.27-0.48x at 84 M (lucy's corners), at
# 50 % and 1 % selected. The CPU device keeps the flags: its bits cost 1.05-1.39x from 64 k to
# 4 M (an ``atomic_or`` and an ``atomic_add`` a position).
_FLATNONZERO_BITS_FROM = 1 << 20


def flatnonzero_in_place(flags: wp.array[wp.int32]) -> wp.array[wp.int32]:
    """
    Return the indices of the ones in a ``0`` / ``1`` flag buffer, scanning it in place.

    [`flatnonzero`][ordito.array.flatnonzero] for a caller whose own kernel writes the flags: the
    flags go straight into the buffer the scan runs in, so no mask sits between the kernel and the
    scan. The buffer is consumed -- it holds the flags' inclusive scan on return.

    Parameters
    ----------
    flags
        ``(n,)`` ``int32`` buffer of ``0`` / ``1`` flags. Overwritten with its inclusive scan.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_selected,)`` ascending indices of the ``1`` entries on ``flags.device``,
        ``n_selected`` their count. Empty when none is set.

    See Also
    --------
    [`flatnonzero`][ordito.array.flatnonzero]
        The same indices of an existing mask or scalar array.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    flags = wp.array([0, 1, 1, 0, 1], dtype=wp.int32)
    print(od.array.flatnonzero_in_place(flags).numpy().tolist())  # [1, 2, 4]
    print(flags.numpy().tolist())  # [0, 1, 2, 2, 3]
    ```
    """
    device = flags.device
    n_out = _scan_selection(flags)
    out_indices = _launch.empty(n_out, dtype=wp.int32, device=device)
    if n_out > 0:
        _launch.launch(
            kernel_scatter.scatter_index_where_scanned,
            dim=flags.size,
            inputs=[flags, out_indices],
            device=device,
        )
    return out_indices


def compress_in_place(flags: wp.array[wp.int32], values: wp.array[wp.vec3]) -> wp.array[wp.vec3]:
    """
    Return the values at the ones of a ``0`` / ``1`` flag buffer, scanning it in place.

    ``numpy.compress(flags, values)`` for a caller whose own kernel writes the flags: the
    [`flatnonzero_in_place`][ordito.array.flatnonzero_in_place] counterpart that writes each
    selected value to its compact slot, so no index buffer is built and gathered back. The buffer
    is consumed -- it holds the flags' inclusive scan on return.

    Parameters
    ----------
    flags
        ``(n,)`` ``int32`` buffer of ``0`` / ``1`` flags. Overwritten with its inclusive scan.
    values
        ``(n,)`` values on ``flags.device``.

    Returns
    -------
    wp.array[wp.vec3]
        ``(n_selected,)`` the selected values, in ascending index order.

    See Also
    --------
    [`flatnonzero_in_place`][ordito.array.flatnonzero_in_place]
        The indices of the ones instead of the values there.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    flags = wp.array([0, 1, 0, 1], dtype=wp.int32)
    values = wp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
                      dtype=wp.vec3)
    print(od.array.compress_in_place(flags, values).numpy()[:, 0].tolist())  # [1.0, 3.0]
    ```
    """
    device = flags.device
    n_out = _scan_selection(flags)
    out_values = _launch.empty(n_out, dtype=wp.vec3, device=device)
    if n_out > 0:
        _launch.launch(
            kernel_scatter.scatter_value_where_scanned,
            dim=flags.size,
            inputs=[flags, values, out_values],
            device=device,
        )
    return out_values


def _scan_selection(flags: wp.array[wp.int32]) -> int:
    """Scan ``flags`` in place and return how many were set (one tail readback)."""
    if flags.size == 0:
        return 0
    # Scanned in place, which ``wp.utils.array_scan`` supports on both devices -- the host scan is
    # a sequential loop that reads each element before overwriting it, and CUB's device scan
    # accepts aliased input and output. The total is the scan's last element, so one 4-byte tail
    # read sizes the output, and the scatter recovers each flag as the step between neighbouring
    # scan values.
    return scan_count(flags)


def gather(
    src: wp.array[DType] | odt.ArrayNd,
    indices: wp.array[wp.int32],
    *,
    out: wp.array[DType] | odt.ArrayNd | None = None,
) -> wp.array[DType] | odt.ArrayNd:
    """
    Dense copy of ``src`` gathered along its first axis by ``indices`` (``numpy.take``).

    Warp's ``src[indices]`` fancy indexing yields a ``warp.indexedarray`` view; this
    materializes a contiguous ``warp.array`` (performing the copy) so callers get a real
    array supporting ``.reshape`` and a stable return type. Works for rank-1 sources
    (``src[indices]``) and rank-2 row gather (``src[indices, :]``), with any scalar or vector
    ``dtype``.

    Only the first axis is indexable, which is what every caller in this package needs. To take a
    *column*, materialize it with ``wp.clone(src[:, k])`` — a column view is strided, and Warp's
    fancy indexing silently ignores the stride of an index array.

    Parameters
    ----------
    src
        ``(n,)`` or ``(n, m)`` ``wp.array`` on the target device.
    indices
        ``(k,)`` indices into the first axis of ``src``. **Must be contiguous**;
        see the warning above.
    out
        ``(k, *src.shape[1:])`` contiguous buffer of ``src``'s dtype on ``src.device`` to write the
        gathered copy into, or ``None`` to allocate one.

    Returns
    -------
    wp.array
        ``(len(indices), *src.shape[1:])`` contiguous gathered copy on ``src.device``, with the
        same ``dtype`` as ``src``: ``out`` when given. Empty along the first axis when
        ``indices`` is empty.

    Raises
    ------
    RuntimeError
        If ``src``, ``indices`` and ``out`` are not all on one device.
    ValueError
        If ``out`` does not have the gathered copy's shape and dtype.

    See Also
    --------
    [`index_sparse`][ordito.array.index_sparse]
    [`remap_indices`][ordito.array.remap_indices]
        The sentinel-preserving variant for index buffers that may carry ``-1`` entries.

    Examples
    --------
    ``numpy.take(src, indices, axis=0)``, for values and for rows:

    ```python
    import warp as wp

    import ordito as od

    indices = wp.array([3, 0, 3], dtype=wp.int32)
    values = wp.array([10, 20, 30, 40], dtype=wp.int32)
    print(od.array.gather(values, indices).numpy().tolist())  # [40, 10, 40]
    rows = wp.array([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=wp.int32)
    print(od.array.gather(rows, indices).numpy().tolist())  # [[6, 7], [0, 1], [6, 7]]
    ```
    """
    require_same_device(src=src, indices=indices, out=out)
    k = indices.size
    out_shape = (k, *(int(dim) for dim in src.shape[1:]))
    if out is None:
        out = _launch.empty(out_shape, dtype=src.dtype, device=src.device)
    elif tuple(int(dim) for dim in out.shape) != out_shape or out.dtype != src.dtype:
        raise ValueError(
            f"out must be a {out_shape} array of {src.dtype}, got {tuple(out.shape)} of {out.dtype}"
        )
    if k == 0:
        return out
    element_words = _words_per_element(src.dtype)
    row_words = element_words * math.prod(out_shape[1:])
    if (
        row_words
        and wp.get_device(src.device).is_cuda
        and src.is_contiguous
        and indices.is_contiguous
        and max(int(src.shape[0]), k) * row_words < 1 << 31
    ):
        # One word kernel for every dtype and rank on CUDA (``kernels/array.gather_words``).
        _launch.launch(
            kernel_array.gather_words,
            dim=k * row_words,
            inputs=[_as_words(src, element_words), indices, row_words],
            outputs=[_as_words(out, element_words)],
            device=src.device,
        )
    else:
        _launch.copy(out, src[indices])
    return out


def astype(values: odt.ArrayNd, dtype: type[DType]) -> wp.array[DType, Any]:
    """
    Element-wise dtype conversion, shape and rank preserved (``numpy.ndarray.astype``).

    The Python-scope counterpart of ``wp.cast``, which exists only inside a kernel. Allocates a
    buffer of ``values``' shape on ``values``' device and fills it with
    [`copyto`][ordito.array.copyto].

    Parameters
    ----------
    values
        ``(n,)`` or ``(n, m)`` Warp array of any scalar or vector dtype.
    dtype
        Target dtype, of the same element shape as ``values.dtype``.

    Returns
    -------
    wp.array
        ``values.shape`` new array on ``values``' device, with element type ``dtype``.

    Raises
    ------
    ValueError
        If ``values`` is rank-2 and not contiguous, since the rank-2 path flattens.

    Notes
    -----
    The output keeps ``values``' shape, so this is not a reinterpretation that changes rank: an
    ``(n, 3)`` ``float32`` read as ``(n,)`` ``wp.vec3`` is a different operation, a ``view`` of a
    contiguous table, as [`hash_rows`][ordito.grouping.hash_rows] and
    [`mean_vertex_normals`][ordito.normals.mean_vertex_normals] do.

    See Also
    --------
    [`copyto`][ordito.array.copyto]
        The same conversion into a buffer the caller already holds.
    [`bitcast_to_int`][ordito.array.bitcast_to_int]
        Reinterpret the *bits* rather than convert the value.

    Examples
    --------
    Mirrors ``numpy.ndarray.astype``; a float converts to an integer by truncation toward zero:

    ```python
    import warp as wp

    import ordito as od

    values = wp.array([1.5, -2.5, 3.0], dtype=wp.float32)
    print(od.array.astype(values, wp.int32).numpy().tolist())  # [1, -2, 3]
    ```
    """
    out = _launch.empty(values.shape, dtype=dtype, device=values.device)
    copyto(out, values)
    return out


def copyto(dst: odt.ArrayNd, src: odt.ArrayNd) -> None:
    """
    Copy ``src`` into ``dst``, converting each element to ``dst``'s dtype (``numpy.copyto``).

    A matching dtype is a plain copy. Otherwise every element is converted as ``wp.cast`` would at
    kernel scope, through a concrete kernel built once per dtype pair -- never through
    ``warp.utils.array_cast``, whose generic kernel rebuilds Warp's whole utility module the first
    time it meets each new pair.

    Parameters
    ----------
    dst
        ``src.shape`` destination, on ``src.device``, of any scalar or vector dtype whose element
        shape matches ``src.dtype``'s. A slice view writes into its parent.
    src
        ``(n,)`` or ``(n, m)`` source array.

    Raises
    ------
    RuntimeError
        If ``dst`` and ``src`` are on different devices.
    ValueError
        If the shapes differ, or if the dtypes differ and either array is rank-2 and not
        contiguous, since the rank-2 conversion flattens.

    See Also
    --------
    [`astype`][ordito.array.astype]
        The same conversion into a new array.

    Examples
    --------
    Mirrors [`numpy.copyto`][], converting ``float64`` into an ``int32`` buffer:

    ```python
    import warp as wp

    import ordito as od

    destination = wp.zeros(3, dtype=wp.int32)
    od.array.copyto(destination, wp.array([1.9, 2.0, -0.5], dtype=wp.float64))
    print(destination.numpy().tolist())  # [1, 2, 0]
    ```
    """
    require_same_device(dst=dst, src=src)
    if tuple(dst.shape) != tuple(src.shape):
        raise ValueError(f"copyto needs matching shapes, got {dst.shape} and {src.shape}")
    if src.size == 0:
        return
    if dst.dtype == src.dtype:
        _launch.copy(dst, src)
        return
    source, target = src, dst
    if int(src.ndim) != 1:
        if not (src.is_contiguous and dst.is_contiguous):
            raise ValueError("copyto requires contiguous arrays to convert rank-2 input")
        source, target = src.flatten(), dst.flatten()
    kernel = kernel_array.cast_kernel(src.dtype, dst.dtype)
    _launch.launch(kernel, dim=source.size, inputs=[source, target], device=src.device)


def index_bound(indices: odt.ArrayNdInt, *, require_non_negative: bool = False) -> int:
    """
    Exclusive upper bound on an index buffer's values, as ``max(indices) + 1``.

    For a face or edge buffer this is the vertex count, and it follows libigl's
    ``F.maxCoeff() + 1`` convention: one past the largest referenced index, so a mesh with trailing
    unreferenced vertices reports fewer than it has. Accepts any ``wp.int32`` index buffer of any
    shape -- a length-``3 * n_faces`` flat triangle buffer, an ``(n, 2)`` edge array -- and reads
    only the 4-byte maximum back to the host.

    Named for the index buffer rather than for vertices because that is all it sees: it is
    index arithmetic, and nothing about it is geometric. Named a *bound* rather than a size
    because that is what a consumer wants it for -- to allocate a table the indices address, or to
    hand [`hash_indices_rows`][ordito.grouping.hash_indices_rows] its radix -- and because a mesh
    with trailing unreferenced vertices has more of them than this reports.

    Parameters
    ----------
    indices
        A ``wp.int32`` index buffer of any shape (e.g. a flat ``faces`` array or a ``(n, 2)``
        edge array).
    require_non_negative
        Raise if any index is negative. Free: the minimum comes out of the same reduction, the
        same buffer and the same host readback as the maximum, so asking for both costs what
        asking for one does. It exists because the pairing it replaces is not free -- a caller
        that takes this bound and then hands it to
        [`hash_indices_rows`][ordito.grouping.hash_indices_rows] with ``validate=True`` reduces
        the same array a second time to re-check a bound derived from it, where only the negative
        half of that check can ever fire. Pass this instead and the packing's ``validate=False``.

    Returns
    -------
    int
        ``max(indices) + 1``, or ``0`` when ``indices`` is empty.

    Raises
    ------
    ValueError
        If ``require_non_negative`` is set and any index is negative.

    Examples
    --------
    A cube's faces reference all eight corners, so the bound is the vertex count:

    ```python
    import ordito as od

    vertices, faces = od.creation.box()
    print(od.array.index_bound(faces, require_non_negative=True))  # 8
    ```
    """
    if int(indices.size) == 0:
        return 0
    # Device-side extrema: only the two clamped ends cross to the host, not the whole buffer.
    low, high = index_extrema(indices)
    if require_non_negative:
        return checked_index_bound(low, high, "indices")
    if low < 0 and high == 0:
        # The maximum clamped at zero: every index may be negative, so measure it.
        return int(od.reduce.max(indices)) + 1
    return high + 1


def indices_to_mask(
    indices: wp.array[wp.int32], n: int, *, device: wp.DeviceLike = None
) -> wp.array[wp.bool]:
    """
    Boolean membership mask of length ``n`` marking each value in ``indices`` as ``True``.

    Wraps the ``mark_membership_mask`` scatter kernel: every ``indices[i]`` sets
    ``out_mask[indices[i]] = True``. The inverse of [`flatnonzero`][ordito.array.flatnonzero].

    Parameters
    ----------
    indices
        ``(k,)`` values in ``[0, n)`` to mark. May be empty.
    n
        Length of the returned mask.
    device
        Target Warp device. Defaults to ``indices.device``.

    Returns
    -------
    wp.array[wp.bool]
        ``(n,)`` mask, all ``False`` except at positions named by ``indices``.

    See Also
    --------
    [`flatnonzero`][ordito.array.flatnonzero]
    [`isin`][ordito.array.isin]

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    indices = wp.array([3, 1], dtype=wp.int32)
    mask = od.array.indices_to_mask(indices, 5)
    print(mask.numpy().tolist())  # [False, True, False, True, False]
    print(od.array.flatnonzero(mask).numpy().tolist())  # [1, 3]
    ```
    """
    device = device if device is not None else indices.device
    mask = _launch.zeros(n, dtype=wp.bool, device=device)
    k = indices.size
    if k > 0:
        _launch.launch(
            kernel_scatter.mark_membership_mask, dim=k, inputs=[indices, mask], device=device
        )
    return mask


def mask_to_compact_ranks(
    mask: wp.array[wp.bool], *, invert: bool = False
) -> tuple[wp.array[wp.int32], int]:
    """
    Compact index map over the ``True`` entries of a boolean mask, plus their count.

    Not [`flatnonzero`][ordito.array.flatnonzero], though the two come from the same scan:
    ``flatnonzero`` returns *which* elements are selected (length ``count``, values are positions
    into ``mask``), while this returns *where each element lands* in the compacted numbering
    (length ``n``, values are compact ranks). Renumbering consumers — the free/fixed
    degree-of-freedom partitions in [`ordito.smoothing`][ordito.smoothing] and
    [`ordito.linalg`][ordito.linalg] — need this full-length scatter-side form, which
    ``flatnonzero`` cannot provide without an extra pass.

    Parameters
    ----------
    mask
        ``(n,)`` mask.
    invert
        When ``True``, map the ``False`` entries instead. Useful for a free/fixed degree-of-freedom
        partition, where the mask marks the *constrained* entries and the compact map is wanted over
        the unconstrained complement (see [`free_partition`][ordito.linalg.free_partition]).

    Returns
    -------
    compact_ranks : wp.array[wp.int32]
        ``(n,)`` ranks on ``mask.device``: an exclusive scan of the (optionally inverted) mask,
        so ``index_map[i]`` is the compact 0-based rank of element ``i`` among the selected
        entries at or before it (meaningful only where element ``i`` is itself selected).
    count : int
        Total number of selected entries in ``mask``.

    Examples
    --------
    The selected entries 0, 2 and 3 are renumbered 0, 1 and 2; with ``invert=True`` the
    unselected entries 1 and 4 are renumbered 0 and 1:

    ```python
    import warp as wp

    import ordito as od

    mask = wp.array([True, False, True, True, False], dtype=wp.bool)
    ranks, count = od.array.mask_to_compact_ranks(mask)
    print(ranks.numpy().tolist(), count)  # [0, 1, 1, 2, 3] 3
    ranks, count = od.array.mask_to_compact_ranks(mask, invert=True)
    print(ranks.numpy().tolist(), count)  # [0, 0, 1, 1, 1] 2
    ```
    """
    device = mask.device
    n = mask.size
    if n == 0:
        return _launch.zeros(0, dtype=wp.int32, device=device), 0
    # The flags are written straight into the tail of the ``n + 1`` offsets buffer, with its
    # leading zero, and scanned there in place, so the separate flag buffer ``counts_to_offsets``
    # would take them from is never allocated. Declined (2026-11-13, CUDA, interleaved in one
    # process): ``flatnonzero``'s counted ballot bits and a rank pass a position
    # (``kernels/array.bit_slot``) in place of the scan of ``n`` flags, 1.5-1.6x up to 2.6 M
    # entries, 1.12-1.28x at 8-16 M, 0.69-0.72x from 32 M, where the flags leave L2. Every caller
    # ranks a vertex mask (``linalg.free_partition``, smoothing), under that size on ``lucy``.
    buffer = _launch.empty(n + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_array.mask_rank_flags, dim=n, inputs=[mask, bool(invert), buffer], device=device
    )
    flags = _launch.view(buffer, 1, n + 1)
    return _launch.view(buffer, 0, n), _scan_into_tail(buffer, flags, flags)


def bit_ranks(
    words: wp.array[wp.uint32], *, out: wp.array[wp.int32] | None = None
) -> wp.array[wp.int32]:
    """
    Return each word's inclusive count of set bits over a ``uint32`` bitmask.

    The rank table of a bitmask stored 32 flags to a word: ``ranks[w]`` is the number of set bits
    in ``words[0 : w + 1]``, so the last entry is the population, the set bits before position
    ``p`` are ``ranks[p >> 5]`` less the set bits of word ``p >> 5`` at or past ``p``
    (``kernels/array.bit_rank``), and the ``k``-th set bit lies in the first word whose rank
    passes ``k`` (``kernels/array.nth_bit_position``). A flag a position stored this way and
    ranked takes a 32nd of an ``int32`` flag's memory and scan.

    Parameters
    ----------
    words
        ``(n_words,)`` bitmask, bit ``p & 31`` of word ``p >> 5`` the flag of position ``p``.
    out
        ``(n_words,)`` buffer on ``words.device`` to write the ranks into, or ``None`` to allocate
        one.

    Returns
    -------
    wp.array[wp.int32]
        ``(n_words,)`` inclusive running count of the words' set bits, on ``words.device``:
        ``out`` when given.

    Raises
    ------
    RuntimeError
        If ``words`` and ``out`` are on different devices.
    ValueError
        If ``out`` does not hold one entry per word.

    See Also
    --------
    [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]
    [`flatnonzero`][ordito.array.flatnonzero]

    Examples
    --------
    Three set bits in the first word, none in the second, one in the third:

    ```python
    import warp as wp

    import ordito as od

    words = wp.array([0b1011, 0, 0b100], dtype=wp.uint32)
    print(od.array.bit_ranks(words).numpy().tolist())  # [3, 3, 4]
    ```
    """
    require_same_device(words=words, out=out)
    if out is None:
        ranks = _launch.empty(words.size, dtype=wp.int32, device=words.device)
    elif out.size != words.size:
        raise ValueError(f"out must hold {words.size} ranks, one per word, got {out.size}")
    else:
        ranks = out
    if words.size == 0:
        return ranks
    _launch.map(kernel_array.popcount32, words, out=ranks)
    _launch.array_scan(ranks, out_array=ranks, inclusive=True)
    return ranks


def counts_to_offsets(counts: wp.array[wp.int32]) -> tuple[wp.array[wp.int32], int]:
    """
    Total-terminated exclusive prefix sum of ``counts``, plus their total.

    The CSR-building step that turns per-element counts into row starts. Done in **one** scan pass
    and one 4-byte host read: the scan runs *inclusive* into the tail of an ``n + 1`` buffer whose
    leading zero is already in place, which makes the first ``n`` entries the exclusive sum and the
    last entry the total. The obvious spelling -- one exclusive scan for the offsets and a second
    inclusive scan (or a ``reduce.sum``) for the total -- costs a second full pass over ``counts``,
    and reading the total as ``inclusive.numpy()[-1]`` copies the whole array to the host to look at
    one element of it.

    Parameters
    ----------
    counts
        ``(n,)`` per-element counts.

    Returns
    -------
    offsets : wp.array[wp.int32]
        ``(n + 1,)`` total-terminated offsets (the package's one convention, stated at
        [`pack_1d_arrays`][ordito.array.pack_1d_arrays]): element ``i`` owns
        ``[offsets[i], offsets[i + 1])`` and ``offsets[n] == total``. ``[0]`` when ``counts`` is
        empty.
    total : int
        Sum of ``counts``, read back so a caller sizing an output needs no second device access.

    Notes
    -----
    **This is for callers that want ``total``**, which it reads back unconditionally, and a host
    readback serialises the device pipeline. A caller that only needs the offsets and already knows
    its buffer size should keep the open-coded ``wp.zeros(n + 1)`` plus a scan into ``[1:]``, as
    ``halfedge.vertex_one_rings`` and ``adjacency.vertex_face_adjacency`` do: both size their
    payload from ``3 * n_faces`` and would gain a synchronization they currently do not have.

    See Also
    --------
    [`flatnonzero`][ordito.array.flatnonzero]
    [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]

    Examples
    --------
    Element 1 owns no entries, so its range ``[2, 2)`` is empty:

    ```python
    import warp as wp

    import ordito as od

    offsets, total = od.array.counts_to_offsets(wp.array([2, 0, 3], dtype=wp.int32))
    print(offsets.numpy().tolist(), total)  # [0, 2, 2, 5] 5
    ```
    """
    # The unconditional readback of ``total`` is a host synchronization -- which is why the Notes
    # section advises open-coding the scan when only the offsets are wanted.
    n = counts.size
    device = counts.device
    if n == 0:
        return _launch.zeros(1, dtype=wp.int32, device=device), 0
    # The leading zero is the first exclusive offset; the inclusive scan fills the rest, so
    # ``buffer[n]`` is the total and ``buffer[:n]`` the exclusive offsets. A long buffer zeroes
    # that one slot rather than all of them.
    if n >= (_HEAD_ZERO_FROM_CUDA if wp.get_device(device).is_cuda else _HEAD_ZERO_FROM_CPU):
        buffer = _launch.empty(n + 1, dtype=wp.int32, device=device)
        _launch.zero_(_launch.view(buffer, 0, 1))
    else:
        buffer = _launch.zeros(n + 1, dtype=wp.int32, device=device)
    return buffer, _scan_into_tail(buffer, counts, _launch.view(buffer, 1, n + 1))


# ``counts_to_offsets`` zeroes only its leading slot from this many counts, and the whole buffer
# below: a memset of one slot costs ~1 us of host beside the ``empty``, a whole one its bytes.
# New/old, interleaved in one process: CUDA 1.02-1.04x to 4 M counts, 0.83-0.86x at 8 M and 28 M;
# CPU 1.06-1.10x to 16 k, par at 32 k, 0.95x at 69 k, 0.77-0.79x at 871 k and 4 M.
_HEAD_ZERO_FROM_CUDA = 1 << 23
_HEAD_ZERO_FROM_CPU = 1 << 16


def _scan_into_tail(
    buffer: wp.array[wp.int32], counts: wp.array[wp.int32], tail: wp.array[wp.int32]
) -> int:
    """
    Scan ``counts`` inclusively into ``tail`` (``buffer[1:]``) and read the total off the end.

    The shared tail of [`counts_to_offsets`][ordito.array.counts_to_offsets] and
    [`mask_to_compact_ranks`][ordito.array.mask_to_compact_ranks]. ``counts`` may *be* ``tail``:
    ``wp.utils.array_scan`` scans in place on both devices (see
    [`flatnonzero`][ordito.array.flatnonzero]), which is what lets the mask form skip its own flag
    buffer.
    """
    _launch.array_scan(counts, out_array=tail, inclusive=True)
    return int(read_scalar(buffer))


def remap_indices(indices: wp.array[wp.int32], remap: wp.array[wp.int32]) -> wp.array[wp.int32]:
    """
    Remap an index buffer through a lookup table, passing negative (sentinel) entries through.

    Not a plain [`gather`][ordito.array.gather]: the ``-1`` slots that mark padded or removed
    entries in an index buffer must survive the remap unchanged, where a gather would read out of
    bounds on them. [`ordito.repair`][ordito.repair] relies on this — its functions preserve
    ``-1`` face sentinels through vertex renumbering (see ``remove_unreferenced_vertices``).

    Parameters
    ----------
    indices
        ``(n,)`` indices into ``remap`` (e.g. a flat face buffer). Negative entries are passed
        through unchanged.
    remap
        ``(n_table,)`` lookup table (e.g. old-to-new vertex index map).

    Returns
    -------
    wp.array[wp.int32]
        ``(n,)`` array on ``indices.device`` with ``out[i] = remap[indices[i]]``
        for non-negative ``indices[i]``, and ``out[i] = indices[i]`` otherwise.

    Raises
    ------
    RuntimeError
        If ``indices`` and ``remap`` are not all on one device.

    See Also
    --------
    [`gather`][ordito.array.gather]
        The sentinel-free form: a dense first-axis gather for index buffers known to be in range.

    Examples
    --------
    ```python
    import warp as wp

    import ordito as od

    indices = wp.array([2, -1, 0], dtype=wp.int32)
    remap = wp.array([10, 11, 12], dtype=wp.int32)
    print(od.array.remap_indices(indices, remap).numpy().tolist())  # [12, -1, 10]
    ```
    """
    require_same_device(indices=indices, remap=remap)
    n = indices.size
    device = indices.device
    if n == 0:
        return _launch.empty(0, dtype=wp.int32, device=device)
    out = _launch.empty(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_array.gather_1d_skip_negative, dim=n, inputs=[indices, remap, out], device=device
    )
    return out


def trim_to_count(
    counter: wp.array[wp.int32], *buffers: wp.array[DType, Any]
) -> tuple[int, list[wp.array[DType, Any]]]:
    """
    Trim atomic-append output buffers to the number of elements actually written.

    A kernel that emits an unpredictable number of results cannot size its output ahead of
    time. The usual pattern is to over-allocate the output buffers to a safe upper bound and
    have each thread claim its slots with ``wp.atomic_add`` on a shared length-1 ``counter``,
    writing into ``buffer[slot]``. After the launch, only the first ``n_out`` slots hold valid
    data and the tail is uninitialized, but ``n_out`` is known only on the device.

    This finalizes that pattern: it reads the counter back to the host once, then copies the
    valid prefix ``buffer[:n_out]`` of each over-allocated buffer into a freshly allocated,
    exact-size array. Pass every buffer filled by the same counter in one call so they are all
    trimmed to a consistent length.

    Parameters
    ----------
    counter
        ``(1,)`` array holding the final atomic-append count on the target device.
    *buffers
        Over-allocated output buffers to trim, all indexed along their first axis by the same
        counter. Any rank and ``dtype``; trailing dimensions are preserved.

    Returns
    -------
    n_out : int
        The counter value: the number of valid leading elements in each buffer.
    trimmed : list[wp.array]
        One contiguous ``(n_out, *buffer.shape[1:])`` copy per input buffer, in order, each on
        its buffer's device.

    Examples
    --------
    A kernel appended two results into buffers sized for four:

    ```python
    import warp as wp

    import ordito as od

    counter = wp.array([2], dtype=wp.int32)
    values = wp.array([7, 9, 0, 0], dtype=wp.int32)
    points = wp.zeros(4, dtype=wp.vec3)
    n_out, (values, points) = od.array.trim_to_count(counter, values, points)
    print(n_out, values.numpy().tolist(), points.shape)  # 2 [7, 9] (2,)
    ```
    """
    n_out = int(read_scalar(counter, 0))
    trimmed = []
    for buffer in buffers:
        out_shape = (n_out, *(int(dim) for dim in buffer.shape[1:]))
        out = _launch.empty(out_shape, dtype=buffer.dtype, device=buffer.device)
        if n_out > 0:
            # A contiguous buffer's rows are its leading elements, copied with no view built.
            if buffer.is_contiguous:
                _launch.copy(out, buffer, count=int(out.size))
            else:
                _launch.copy(out, buffer[:n_out])
        trimmed.append(out)
    return n_out, trimmed


def bitcast_to_int(
    data: wp.array[wp.Scalar], count: int | None = None
) -> wp.array[wp.int32] | wp.array[wp.int64]:
    """
    Reinterpret an array's underlying bits as a same-width signed integer dtype.

    32-bit-or-narrower dtypes (``wp.int32``, ``wp.uint32``, ``wp.float32``, and narrower) are
    reinterpreted as ``wp.int32``; wider dtypes (``wp.int64``, ``wp.uint64``, ``wp.float64``) as
    ``wp.int64``. Narrower-than-32-bit floating point values are first upcast to ``wp.float32``
    (a numeric cast, not a bit reinterpretation) so every dtype narrower than 32 bits shares one
    ``wp.int32`` key space: an integer key for equality or hashing whatever the scalar dtype.

    Parameters
    ----------
    data
        ``(n,)`` ``wp.array`` of any scalar dtype.
    count
        Output length. Defaults to ``data.shape[0]``. When greater than the input length, the
        tail is left uninitialized (over-allocation for in-place radix-sort scratch).

    Returns
    -------
    wp.array[wp.int32] | wp.array[wp.int64]
        ``(count,)`` bit-reinterpreted (or, for sub-32-bit floats, upcast-then-reinterpreted)
        copy on ``data.device``.

    See Also
    --------
    [`bitcast_from_int`][ordito.array.bitcast_from_int]

    Examples
    --------
    The IEEE-754 bits of ``1.0`` and ``-0.0`` as ``int32``; ``float64`` would give ``int64``:

    ```python
    import warp as wp

    import ordito as od

    bits = od.array.bitcast_to_int(wp.array([1.0, -0.0], dtype=wp.float32))
    print(bits.dtype is wp.int32, bits.numpy().tolist())  # True [1065353216, -2147483648]
    ```
    """
    n_bits = wp.types.type_size_in_bytes(data.dtype) * 8
    n = data.size
    # ``is None``, not ``or``: zero is a legitimate length and ``or`` would read it as "not passed"
    # and hand back the whole buffer -- an ``n``-element array of stale bits where the caller asked
    # for an empty one. The signature already spells the distinction; only this line lost it.
    count = n if count is None else count
    copy_count = min(n, count)
    target = wp.int64 if n_bits > 32 else wp.int32

    # ``count=0`` reaches ``wp.copy`` as *"copy the whole source"* -- a documented
    # back-compatibility rule in Warp 1.20 (``if count == 0: count = src.size``), so the zero that
    # means "nothing" and the zero that means "everything" are the same argument. Into a length-0
    # destination that is not even a clean refusal: it raises ``TypeError: unsupported operand
    # type(s) for +: 'NoneType' and 'int'`` from inside the copy. Returning the empty allocation
    # here is both the right answer and the only way to state it (a zero-length slice for the
    # ``copyto`` paths below would raise too).
    if copy_count == 0:
        return cast(
            "wp.array[wp.int32] | wp.array[wp.int64]",
            _launch.empty(count, dtype=target, device=data.device),
        )

    if n_bits > 32:
        reinterpreted = _launch.empty(count, dtype=wp.int64, device=data.device)
        _launch.copy(reinterpreted, data, count=copy_count)
        return reinterpreted

    reinterpreted = _launch.empty(count, dtype=wp.int32, device=data.device)
    if wp.types.type_is_float(data.dtype):
        src = data
        if n_bits < 32:
            src = _launch.empty(copy_count, dtype=wp.float32, device=data.device)
            copyto(src, odt.as_dense(data[:copy_count]))
        _launch.copy(reinterpreted, src, count=copy_count)
    else:
        copyto(odt.as_dense(reinterpreted[:copy_count]), odt.as_dense(data[:copy_count]))
    return reinterpreted


def bitcast_from_int(
    data: wp.array[wp.int32] | wp.array[wp.int64], dtype: type[wp.Scalar], count: int | None = None
) -> wp.array[wp.Scalar]:
    """
    Inverse of [`bitcast_to_int`][ordito.array.bitcast_to_int]: recover the original dtype.

    Reinterprets (same-width) or upcasts-then-reinterprets (narrower target) the bits produced
    by ``bitcast_to_int`` back into ``dtype``.

    Parameters
    ----------
    data
        ``(n,)`` ``wp.array[wp.int32]`` or ``wp.array[wp.int64]``, typically the output of
        [`bitcast_to_int`][ordito.array.bitcast_to_int].
    dtype
        Target scalar dtype to reinterpret ``data`` as.
    count
        Output length. Defaults to ``data.shape[0]``. When greater than the input length, the
        tail is left uninitialized.

    Returns
    -------
    wp.array[wp.Scalar]
        ``(count,)`` array of dtype ``dtype`` on ``data.device``.

    See Also
    --------
    [`bitcast_to_int`][ordito.array.bitcast_to_int]

    Examples
    --------
    The round trip restores the values bit for bit, the sign of ``-0.0`` included:

    ```python
    import warp as wp

    import ordito as od

    bits = od.array.bitcast_to_int(wp.array([1.0, -0.0], dtype=wp.float32))
    print(od.array.bitcast_from_int(bits, wp.float32).numpy().tolist())  # [1.0, -0.0]
    ```
    """
    n_bits = wp.types.type_size_in_bytes(data.dtype) * 8
    n_target_bits = wp.types.type_size_in_bytes(dtype) * 8
    n = data.size
    # ``is None`` rather than ``or``, and the zero-length short circuit, both for the reasons
    # recorded at ``bitcast_to_int``: Warp reads ``count=0`` as "copy everything".
    count = n if count is None else count
    copy_count = min(n, count)
    if copy_count == 0:
        return _launch.empty(count, dtype=dtype, device=data.device)

    if n_bits == n_target_bits:
        reinterpreted = _launch.empty(count, dtype=dtype, device=data.device)
        _launch.copy(reinterpreted, data, count=copy_count)
        return reinterpreted

    if wp.types.type_is_float(dtype) and n_bits > n_target_bits:
        wide_dtype = getattr(wp, f"float{n_bits}")
        wide = _launch.empty(count, dtype=wide_dtype, device=data.device)
        _launch.copy(wide, data, count=copy_count)
        reinterpreted_casted = _launch.empty(count, dtype=dtype, device=data.device)
        copyto(odt.as_dense(reinterpreted_casted[:copy_count]), odt.as_dense(wide[:copy_count]))
    else:
        reinterpreted_casted = _launch.empty(count, dtype=dtype, device=data.device)
        copyto(odt.as_dense(reinterpreted_casted[:copy_count]), odt.as_dense(data[:copy_count]))
    return reinterpreted_casted


# ---------------------------------------------------------------------------
# Private cross-cutting helpers (used by a single external caller today; promote to public
# only with demonstrated cross-module demand).
# ---------------------------------------------------------------------------


def _check_int32_fits(value: int, name: str) -> None:
    # The range guard for the three index-buffer builders, which are ``int32`` by signature. It is
    # what stands in for a ``dtype`` argument on them: a range too wide for the buffer raises here
    # instead of wrapping silently in the ``wp.int32(...)`` constructor a few lines on.
    vmin = odt.dtype_min(wp.int32)
    vmax = odt.dtype_max(wp.int32)
    if value < vmin or value > vmax:
        raise ValueError(f"{name}={value} is out of range for int32 [{vmin}, {vmax}]")
