"""Regression tests for ``ordito.geometry`` against ``trimesh.geometry`` (CPU reference)."""

from __future__ import annotations

import gc
from typing import Any, TypeVar, cast

import numpy as np
import numpy.typing as npt
import pytest
import pytorch3d.ops as p3d_ops
import scipy.sparse
import torch
import trimesh as tm
import warp as wp
import warp.sparse as wps

import ordito as od
import ordito.typing as odt
from ordito import _common, _launch
from ordito.kernels import array as kernel_array
from tests.conversions import bsr_to_dense, points_to_warp, scipy_to_bsr, warp_empty

DType = TypeVar("DType")


@pytest.mark.parity("arange", "numpy")
@pytest.mark.parametrize(
    "args",
    [(8,), (0,), (3, 11), (0, 18, 3), (2, 20, 6), (11, 3, -2), (5, 5), (5, 2), (-4, 4), (-4, 4, 3)],
)
def test_arange_matches_numpy(device: str, args: tuple[int, ...]) -> None:
    """
    Class A: the merged range reproduces [`numpy.arange`][] over every positional arity.

    The cases are chosen so each one exercises something the single-argument form cannot: the
    two- and three-argument overloads, a negative ``step`` (a descending interval), an empty
    result from ``start == stop`` and from ``start > stop`` with a positive step, and negative
    values, which the ``i * step`` kernel would get wrong if it dropped ``start``.
    """
    out_wp = od.array.arange(*args, device=device)
    assert np.array_equal(out_wp.numpy(), np.arange(*args, dtype=np.int32))


@pytest.mark.parametrize("n", [5, 0], ids=["five", "zero"])
def test_sort_pair_indices(device: str, n: int) -> None:
    """``0 .. n - 1`` followed by ``n`` copies of the fill value; ``n == 0`` allocates empty."""
    fill = -1
    out_wp = od.array.sort_pair_indices(n, fill, device)
    expected_np = np.concatenate([np.arange(n), np.full(n, fill)]).astype(np.int32)
    assert out_wp.shape == (2 * n,)
    assert np.array_equal(out_wp.numpy(), expected_np)


@pytest.mark.parametrize(
    ("count", "repeats"), [(9, 3), (0, 4)], ids=["nine_by_three", "zero_count"]
)
def test_arange_repeat(device: str, count: int, repeats: int) -> None:
    """Each of ``0 .. count // repeats - 1`` repeated ``repeats`` times; zero allocates empty."""
    out_wp = od.array.arange_repeat(count, repeats, device)
    expected_np = np.repeat(np.arange(count // repeats, dtype=np.int32), repeats)
    assert out_wp.shape == (count,)
    assert np.array_equal(out_wp.numpy(), expected_np)


def test_index_builders_are_int32_and_guard_the_range(device: str) -> None:
    """
    Not a library comparison: the dtype contract of the three index-buffer builders.

    They are ``int32`` by signature -- the ``dtype=`` keyword they used to advertise accepted only
    ``wp.int32`` and raised a ``KeyError`` from the kernel table for every other value, so it was
    removed rather than widened. The dtype assert is what makes that a stated contract instead of
    an accident of the default, and it is a *membership* check of the kind a value comparison
    cannot make: a builder that silently returned ``int64`` would still compare equal to numpy.

    The range guard is the other half. With no ``dtype`` to widen to, a range too large for the
    buffer must raise rather than wrap, and each of the three reaches that check by a different
    route -- the interval's endpoints, the repeated index, and the padding value.
    """
    assert od.array.arange(4, device=device).dtype == wp.int32
    assert od.array.arange_repeat(9, 3, device).dtype == wp.int32
    assert od.array.sort_pair_indices(5, -1, device).dtype == wp.int32

    # Each raises before it allocates, so these cost nothing despite the sizes named.
    with pytest.raises(ValueError, match=r"start=.* out of range for int32"):
        od.array.arange(2**31, 2**31 + 2, device=device)
    with pytest.raises(ValueError, match=r"out of range for int32"):
        od.array.arange_repeat(2**31 + 1, 1, device)
    with pytest.raises(ValueError, match=r"fill_value=.* out of range for int32"):
        od.array.sort_pair_indices(1, 2**31, device)


@pytest.mark.parity("concatenate_arrays", "numpy")
@pytest.mark.parity("pack_1d_arrays", "numpy")
@pytest.mark.parity("split_array", "numpy")
@pytest.mark.parametrize("copy", [False, True])
def test_the_packing_family_matches_numpy(device: str, copy: bool) -> None:
    """
    Class A on all three: ``np.concatenate``, a ``cumsum`` of the lengths, and ``np.split``.

    The three primitives are one round trip, so they are asserted as one -- and against the NumPy
    calls the benchmark rows are timed against rather than against a literal, which is what makes
    this a comparison instead of a restatement. The offsets are host metadata on both sides, so
    ``pack_1d_arrays``' second return has an exact NumPy counterpart and not merely a compatible
    shape.

    Both ``copy`` modes are run because ``np.split`` has the same two and names them the same way:
    its result is views, and a copy is one ``np.copy`` per piece. The values are identical either
    way, which is the point -- what differs is storage, and that is asserted in
    ``test_split_views_share_storage_and_copies_do_not`` instead.

    A **zero-length segment** is in the middle of the input on purpose. It is the case an offsets
    scheme gets wrong (two consecutive offsets that are equal), and the one where ``np.split`` and
    ordito could plausibly disagree about which piece is empty. The packed buffer and its offsets
    land on the segments' device. A single array concatenates to itself, uncopied.
    """
    rng = np.random.default_rng(3)
    parts_np = [
        np.ascontiguousarray(rng.integers(0, 100, size=size).astype(np.int32))
        for size in (4, 1, 0, 7)
    ]
    parts_wp = [wp.array(part, dtype=wp.int32, device=device) for part in parts_np]

    flat_np = np.concatenate(parts_np)
    offsets_np = np.cumsum([0] + [part.size for part in parts_np])
    assert np.array_equal(od.array.concatenate(parts_wp).numpy(), flat_np)
    assert od.array.concatenate(parts_wp[:1]) is parts_wp[0]  # one array is returned as is

    packed_wp, packed_offsets_wp = od.array.pack_1d_arrays(parts_wp)
    assert packed_wp.device == device
    assert packed_offsets_wp.device == device
    assert np.array_equal(packed_wp.numpy(), flat_np)
    assert np.array_equal(packed_offsets_wp.numpy(), offsets_np.astype(np.int32))

    split_np = np.split(flat_np, offsets_np[1:-1])
    if copy:
        split_np = [np.copy(part) for part in split_np]
    segments_wp = od.array.split(packed_wp, packed_offsets_wp, copy=copy)
    assert len(segments_wp) == len(split_np)
    for segment_wp, part_np in zip(segments_wp, split_np, strict=True):
        assert np.array_equal(segment_wp.numpy(), part_np)


@pytest.mark.parity("concatenate_arrays", "pytorch3d")
def test_the_packing_family_matches_pytorch3d(device: str) -> None:
    """
    Class B: pytorch3d's ``packed_to_padded`` is ordito's ``(flat, offsets)`` densified.

    The transform is the padding itself: pytorch3d's packed form is ordito's flat buffer verbatim
    and its padded form is a dense ``(n_segments, max_size)`` block zero-filled past each segment's
    length -- so ``split`` produces exactly the rows of that block, and ``padded_to_packed`` undoes
    it byte-for-byte.

    The convention worth pinning is the second argument: pytorch3d's ``first_idxs`` are **starting
    indices, not counts**, which makes them ``pack_1d_arrays``' ``offsets`` without its trailing
    total -- measured ``[0, 3, 8]`` for segment lengths ``(3, 5, 2)`` from both sides, against
    ordito's ``[0, 3, 8, 10]``. That trailing total is what ``padded_to_packed`` wants as
    ``total_size``; handing it a mismatched size does not raise, it **corrupts the heap** (the
    C++ kernels bounds-check nothing), which is why the sizes below are read off the buffers.
    """
    rng = np.random.default_rng(9)
    segments_np = [rng.normal(size=length).astype(np.float32) for length in (3, 5, 2)]
    flat_wp, offsets_wp = od.array.pack_1d_arrays(
        [wp.array(segment_np, dtype=wp.float32, device=device) for segment_np in segments_np]
    )
    flat_np, offsets_np = flat_wp.numpy(), offsets_wp.numpy()
    first_p3d = cast(
        "torch.LongTensor", torch.as_tensor(offsets_np[:-1].astype(np.int64), device=device)
    )

    assert np.array_equal(offsets_np, np.array([0, 3, 8, 10], dtype=np.int32))
    padded_p3d = p3d_ops.packed_to_padded(
        torch.as_tensor(flat_np, device=device), first_p3d, max(len(s) for s in segments_np)
    )
    repacked_p3d = p3d_ops.padded_to_packed(padded_p3d, first_p3d, flat_np.size)

    assert padded_p3d.shape == (len(segments_np), 5)
    assert np.array_equal(repacked_p3d.cpu().numpy(), flat_np)
    parts_wp = od.array.split(flat_wp, offsets_wp)
    padded_np = padded_p3d.cpu().numpy()
    for index, part_wp in enumerate(parts_wp):
        length = part_wp.size
        assert np.array_equal(padded_np[index, :length], part_wp.numpy())
        assert np.array_equal(padded_np[index, length:], np.zeros(5 - length, dtype=np.float32))


def test_pack_1d_arrays_reuses_what_split_produced(device: str) -> None:
    """
    Ordito against ordito: ``pack_1d_arrays(split(flat), copy=False)`` hands ``flat`` back.

    The oracle for the *values* is the ``copy=True`` default, which every other test in this file
    exercises; what only this can check is that the free path is taken at all and that it is taken
    **only** where the segments really tile one buffer -- an adjacency test would also fire on two
    separate allocations the memory pool happened to place end to end, and would then silently turn
    a caller's copy into an alias.
    """
    flat_wp = wp.array(np.arange(12, dtype=np.int32), dtype=wp.int32, device=device)
    offsets_wp = wp.array(np.array([0, 3, 8, 12], dtype=np.int32), dtype=wp.int32, device=device)
    segments_wp = od.array.split(flat_wp, offsets_wp)

    packed_wp, packed_offsets_wp = od.array.pack_1d_arrays(segments_wp, copy=False)
    assert packed_wp.ptr == flat_wp.ptr
    assert np.array_equal(packed_wp.numpy(), flat_wp.numpy())
    assert np.array_equal(packed_offsets_wp.numpy(), offsets_wp.numpy())
    assert od.array.concatenate(segments_wp, copy=False).ptr == flat_wp.ptr
    # The default still copies, so a caller that writes into the result is unaffected.
    assert od.array.pack_1d_arrays(segments_wp)[0].ptr != flat_wp.ptr

    # Rows of a buffer allocated two-dimensional: no one-dimensional base to alias.
    grid_wp = wp.array(np.arange(12, dtype=np.int32).reshape(3, 4), dtype=wp.int32, device=device)
    for label, sequence in (
        ("out of order", segments_wp[::-1]),
        ("a gap between them", [segments_wp[0], segments_wp[2]]),
        ("separate allocations", [wp.clone(segment) for segment in segments_wp]),
        (
            "an empty segment among them",
            [segments_wp[0], warp_empty(0, wp.int32, device), segments_wp[1]],
        ),
        (
            "rows of a two-dimensional buffer",
            [cast("wp.array[wp.int32]", grid_wp[row]) for row in range(3)],
        ),
    ):
        rebuilt_wp, _ = od.array.pack_1d_arrays(sequence, copy=False)
        assert rebuilt_wp.ptr != sequence[0].ptr, label
        assert np.array_equal(
            rebuilt_wp.numpy(), np.concatenate([piece.numpy() for piece in sequence])
        ), label


def test_pack_1d_arrays_copy_false_aliases_a_boundary_loop_pack(
    torus_irregular_holes: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Ordito against ordito: the round trip the flag exists for, on a real mesh.

    ``boundary_loops`` slices one packed buffer into per-rim views and both loop measures pack them
    straight back, which on ``dragon``'s 407 rims was 407 ``warp.copy`` calls rebuilding a buffer
    that already existed. The oracle for the values is the copying default; what this adds is that
    the free path fires on loops nobody constructed by hand, which the synthetic case above cannot
    show. That the measures themselves are unaffected is
    [`test_loop_perimeters_and_directed_areas_match_meshlib`]'s job.
    """
    _mesh_tm, mesh_wp = torus_irregular_holes
    loops_wp = od.boundary.boundary_loops(mesh_wp.points, mesh_wp.indices)
    assert len(loops_wp) > 1

    packed_wp, offsets_wp = od.array.pack_1d_arrays(loops_wp, copy=False)
    assert packed_wp.ptr == loops_wp[0].ptr
    assert np.array_equal(packed_wp.numpy(), od.array.pack_1d_arrays(loops_wp)[0].numpy())
    assert np.array_equal(
        packed_wp.numpy(), np.concatenate([loop_wp.numpy() for loop_wp in loops_wp])
    )
    assert offsets_wp.numpy()[0] == 0
    assert offsets_wp.numpy()[-1] == packed_wp.size


@pytest.mark.parametrize(
    ("dtype", "dtype_np", "sizes"),
    [
        pytest.param(wp.int32, np.int32, "mixed", id="int32-one-launch"),
        pytest.param(wp.vec3, np.float32, "mixed", id="vec3-one-launch"),
        pytest.param(wp.uint8, np.uint8, "mixed", id="uint8-copy-loop"),
        pytest.param(wp.int32, np.int32, "empty", id="int32-all-empty"),
    ],
)
def test_pack_1d_arrays_past_the_one_launch_threshold_matches_numpy(
    device: str, dtype: type, dtype_np: type, sizes: str
) -> None:
    """
    Class A: ``np.concatenate`` and a ``cumsum`` of the lengths, over forty separate allocations.

    Forty segments is past ``PACK_SEGMENTS_KERNEL_FROM``, and at most eight elements each are far
    below the CPU's mean-size limit, so ``int32`` and ``vec3`` take the one-launch word copy on both
    devices, ``uint8`` (not whole 4-byte words) the per-segment copy loop at the same count, and
    forty empty segments the descriptor-less early exit. The segments are fresh allocations, so the
    ``copy=False`` alias path cannot answer instead.
    """
    assert od.array.PACK_SEGMENTS_KERNEL_FROM <= 40
    rng = np.random.default_rng(23)
    lengths = rng.integers(0, 9, size=40) if sizes == "mixed" else np.zeros(40, dtype=np.int64)
    width = 3 if dtype is wp.vec3 else 1
    parts_np = [
        (
            rng.integers(0, 200, size=(int(n), width))
            if width > 1
            else rng.integers(0, 200, int(n))
        ).astype(dtype_np)
        for n in lengths
    ]
    parts_wp = [wp.array(part, dtype=dtype, device=device) for part in parts_np]

    packed_wp, offsets_wp = od.array.pack_1d_arrays(parts_wp)
    flat_np = np.concatenate(parts_np)
    assert flat_np.shape[0] == int(lengths.sum())
    assert np.array_equal(packed_wp.numpy(), flat_np)
    assert np.array_equal(offsets_wp.numpy(), np.cumsum([0, *lengths.tolist()]).astype(np.int32))


def test_split_views_share_storage_and_copies_do_not(device: str) -> None:
    """Default segments alias the packed buffer; ``copy=True`` detaches them."""
    flat_wp = wp.array(np.arange(6, dtype=np.int32), dtype=wp.int32, device=device)
    offsets_wp = wp.array(np.array([0, 2, 6], dtype=np.int32), dtype=wp.int32, device=device)

    views = od.array.split(flat_wp, offsets_wp)
    copies = od.array.split(flat_wp, offsets_wp, copy=True)
    flat_wp.fill_(9)

    assert np.array_equal(views[0].numpy(), np.array([9, 9], dtype=np.int32))
    assert np.array_equal(copies[0].numpy(), np.array([0, 1], dtype=np.int32))
    assert np.array_equal(copies[1].numpy(), np.array([2, 3, 4, 5], dtype=np.int32))


def test_split_rejects_bad_offsets(device: str) -> None:
    """``[0, 2]`` over four elements is the unterminated form, and is rejected like the rest."""
    flat_wp = wp.array(np.arange(4, dtype=np.int32), dtype=wp.int32, device=device)
    for bad in ([1, 2, 4], [0, 3, 2, 4], [0, 5], [0, 2], [0]):
        offsets_wp = wp.array(np.array(bad, dtype=np.int32), dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match="offsets must be total-terminated"):
            od.array.split(flat_wp, offsets_wp)
    with pytest.raises(ValueError, match="total-terminated"):
        od.array.split(flat_wp, warp_empty(0, wp.int32, device))


@pytest.mark.parametrize("copy", [False, True])
def test_split_accepts_host_offsets(device: str, copy: bool) -> None:
    """
    Ordito against ordito: host bounds split exactly as the same bounds on the device do.

    The device offsets carry the ``numpy.split`` oracle through the tests above; the host form
    exists for a caller that already holds the bounds, and must validate the same way. The bounds
    end in an empty segment *at the end* of the buffer, which the copy form must copy rather than
    slice (Warp rejects ``arr[n:n]``); its view form is ``test_segment_views_match_real_slices``'
    last segment, compared key by key against a real slice.
    """
    flat_wp = wp.array(np.arange(6, dtype=np.int32), dtype=wp.int32, device=device)
    bounds = [0, 2, 2, 6, 6]
    offsets_wp = wp.array(np.array(bounds, dtype=np.int32), dtype=wp.int32, device=device)

    segments_host = od.array.split(flat_wp, bounds, copy=copy)
    segments_device = od.array.split(flat_wp, offsets_wp, copy=copy)

    assert [s.numpy().tolist() for s in segments_host] == [
        s.numpy().tolist() for s in segments_device
    ]
    assert [s.numpy().tolist() for s in segments_host] == [[0, 1], [], [2, 3, 4, 5], []]
    with pytest.raises(ValueError, match="offsets must be total-terminated"):
        od.array.split(flat_wp, [0, 2])


# One-, two- and three-word elements: index loops and neighbour lists (``int32``), ``float64``,
# and mesh components and traced polylines (``vec3``); ``float32`` is the gradient base.
_SPLIT_LAYOUTS: dict[type, tuple[type, int]] = {
    wp.int32: (np.int32, 1),
    wp.float32: (np.float32, 1),
    wp.float64: (np.float64, 1),
    wp.vec3: (np.float32, 3),
}
_SPLIT_DTYPES = [wp.int32, wp.float64, wp.vec3]


def _warp_array_of(
    dtype: type[DType], n: int, device: str, *, requires_grad: bool = False
) -> wp.array[DType]:
    """Build a length-``n`` array of ``dtype`` whose every scalar component is distinct."""
    scalar_np, width = _SPLIT_LAYOUTS[dtype]
    values_np = np.arange(n * width, dtype=scalar_np)
    shaped_np = values_np.reshape(n, width) if width > 1 else values_np
    return wp.array(shaped_np, dtype=dtype, device=device, requires_grad=requires_grad)


@pytest.mark.parametrize("dtype", _SPLIT_DTYPES, ids=lambda d: d.__name__)
def test_segment_views_match_real_slices(device: str, dtype: type) -> None:
    """
    Ordito against Warp: every view ``split`` builds carries exactly a real slice's state.

    ``split`` stamps its views from one template slice's ``__dict__`` rather than slicing per
    segment, so the claim is that the two objects are indistinguishable. It is checked key by key
    -- the same key set, and equal values everywhere except ``_ref``, which must be the base array
    itself -- so a Warp release that adds, drops or renames per-view state fails here. The bounds
    include an interior empty segment, which Warp can slice, and a trailing one, which it cannot
    (``arr[n:n]`` raises): that one is compared against an interior empty slice moved one past the
    last element.
    """
    n = 37
    base_wp = _warp_array_of(dtype, n, device)
    starts = [0, 5, 5, 6, 20, 37]
    bounds = [*starts, n]
    offsets_wp = wp.array(np.array(bounds, dtype=np.int32), dtype=wp.int32, device=device)

    views_wp = od.array.split(base_wp, offsets_wp)

    assert len(views_wp) == len(starts)
    stride = int(cast("int", base_wp.strides[0]))
    for view_wp, begin, end in zip(views_wp, bounds[:-1], bounds[1:], strict=True):
        if end > begin or end < n:
            slice_state = dict(base_wp[begin:end].__dict__)
        else:
            slice_state = dict(base_wp[0:0].__dict__)
            slice_state["ptr"] = int(cast("int", base_wp.ptr)) + begin * stride
        view_state = view_wp.__dict__
        assert type(view_wp) is type(base_wp)
        assert sorted(view_state) == sorted(slice_state)
        assert view_state["_ref"] is base_wp
        assert slice_state["_ref"] is base_wp
        for key, value in slice_state.items():
            if key != "_ref":
                assert view_state[key] == value, key
        assert np.array_equal(view_wp.numpy(), base_wp.numpy()[begin:end])


@pytest.mark.parametrize("dtype", [wp.int32, wp.vec3], ids=lambda d: d.__name__)
def test_segment_views_keep_their_base_alive_and_write_through(device: str, dtype: type) -> None:
    """
    Ordito against NumPy: stamped views outlive their base and a kernel writing one writes it.

    One scalar and one three-wide dtype: the lifetime and the launch pointer do not depend on the
    element type beyond its stride, which ``test_segment_views_match_real_slices`` pins for every
    dtype in ``_SPLIT_DTYPES``.

    The base is dropped and the pool churned before the views are read, so a view that did not hold
    its base would read recycled memory. ``wp.copy`` into a view and ``wp.clone`` of the trailing
    empty one exercise the pointer every stamped view is launched with.
    """
    n = 29
    base_wp = _warp_array_of(dtype, n, device)
    expected_np = base_wp.numpy().copy()
    starts = [0, 7, 7, 18, 29]
    offsets_wp = wp.array(np.array([*starts, n], dtype=np.int32), dtype=wp.int32, device=device)
    views_wp = od.array.split(base_wp, offsets_wp)

    wp.copy(views_wp[2], views_wp[3], count=7)  # elements 18..24 over elements 7..13
    wp.synchronize_device(device)
    del base_wp
    gc.collect()
    _churn = [wp.zeros(n * 4, dtype=dtype, device=device) for _ in range(8)]

    trailing_wp = wp.clone(views_wp[-1])
    assert trailing_wp.size == 0
    bounds = [*starts, n]
    expected_np[7:14] = expected_np[18:25]
    for view_wp, begin, end in zip(views_wp, bounds[:-1], bounds[1:], strict=True):
        assert np.array_equal(view_wp.numpy(), expected_np[begin:end])
    del _churn


@pytest.mark.parametrize("dtype", [*_SPLIT_DTYPES, wp.uint8], ids=lambda d: d.__name__)
def test_split_copies_past_the_one_launch_threshold(device: str, dtype: type) -> None:
    """
    Ordito against NumPy: ``copy=True`` over enough segments for the one-launch copy is exact.

    Forty short segments -- past ``PACK_SEGMENTS_KERNEL_FROM``, and below the CPU's mean-size
    limit -- with an interior and a trailing empty one, each checked against the NumPy slice and
    for owning its storage: no copy may point into the base, and rewriting the base afterwards must
    leave every copy unchanged. ``uint8``, whose
    elements are not whole 4-byte words, is the per-segment clone fallback at the same count.
    """
    assert od.array.PACK_SEGMENTS_KERNEL_FROM <= 40
    layouts = {**_SPLIT_LAYOUTS, wp.uint8: (np.uint8, 1)}
    scalar_np, width = layouts[dtype]
    n = 211
    values_np = (np.arange(n * width) % 251).astype(scalar_np)
    shaped_np = values_np.reshape(n, width) if width > 1 else values_np
    base_wp = wp.array(shaped_np, dtype=dtype, device=device)
    starts = np.linspace(0, n - 11, 38).astype(np.int32).tolist()
    starts = [*starts[:5], starts[5], *starts[5:], n]  # an interior and a trailing empty segment
    assert len(starts) == 40
    offsets_wp = wp.array(np.array([*starts, n], dtype=np.int32), dtype=wp.int32, device=device)

    copies_wp = od.array.split(base_wp, offsets_wp, copy=True)
    base_begin = int(cast("int", base_wp.ptr))
    base_end = base_begin + n * int(cast("int", base_wp.strides[0]))
    base_wp.zero_()

    bounds = [*starts, n]
    assert len(copies_wp) == len(starts)
    for copy_wp, begin, end in zip(copies_wp, bounds[:-1], bounds[1:], strict=True):
        assert copy_wp.dtype == dtype
        assert copy_wp.size == end - begin
        assert copy_wp._ref is None  # pyright: ignore[reportPrivateUsage]
        if end > begin:
            assert not base_begin <= int(cast("int", copy_wp.ptr)) < base_end
        assert np.array_equal(copy_wp.numpy(), shaped_np[begin:end])


@pytest.mark.parametrize("dtype", [wp.int32, wp.vec3], ids=lambda d: d.__name__)
def test_segmented_copies_of_large_segments_match_numpy(device: str, dtype: type) -> None:
    """
    Class A: ``np.concatenate`` and ``np.split`` over forty segments too large for the CPU's launch.

    Forty segments of a few thousand elements average past
    ``_launch.SEGMENTS_IN_ONE_LAUNCH_CPU_MEAN_WORDS``, so the CPU copies them one at a time while
    CUDA still copies them in one launch. The gate's answer is asserted, so neither arm drifts onto
    the other path unseen. ``concatenate`` and ``split(copy=True)`` both, with an interior empty
    segment.
    """
    device_wp = wp.get_device(device)
    width = 3 if dtype is wp.vec3 else 1
    rng = np.random.default_rng(29)
    lengths = rng.integers(2500, 3500, size=40)
    lengths[11] = 0
    words = int(lengths.sum()) * width
    assert _launch.segments_in_one_launch(lengths.size, words, device_wp) == device_wp.is_cuda
    scalar_np = np.float32 if width > 1 else np.int32
    parts_np = [
        rng.random((int(n), width)).astype(scalar_np)
        if width > 1
        else rng.integers(0, 1 << 30, int(n)).astype(scalar_np)
        for n in lengths
    ]
    parts_wp = [wp.array(part_np, dtype=dtype, device=device) for part_np in parts_np]
    concatenated_np = np.concatenate(parts_np)

    assert np.array_equal(od.array.concatenate(parts_wp).numpy(), concatenated_np)
    base_wp = wp.array(concatenated_np, dtype=dtype, device=device)
    offsets_np = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int32)
    copies_wp = od.array.split(
        base_wp, wp.array(offsets_np, dtype=wp.int32, device=device), copy=True
    )
    assert len(copies_wp) == lengths.size
    for copy_wp, part_np in zip(copies_wp, parts_np, strict=True):
        assert np.array_equal(copy_wp.numpy(), part_np)


def test_segment_views_fall_back_for_grad_and_strided_bases(device: str) -> None:
    """
    Ordito against NumPy: the bases a template cannot describe still split correctly.

    A ``requires_grad`` base yields non-empty segments that carry their own ``grad`` view, as a
    real slice does, and a strided base (every other element) yields views reading the right
    elements.
    """
    starts = [0, 3, 3, 8]
    offsets_wp = wp.array(np.array([*starts, 10], dtype=np.int32), dtype=wp.int32, device=device)
    grad_wp = _warp_array_of(wp.float32, 10, device, requires_grad=True)
    grad_views_wp = od.array.split(grad_wp, offsets_wp)
    assert all(
        view.requires_grad and view.grad is not None for view in grad_views_wp if view.size > 0
    )
    first_grad_wp, base_grad_wp = grad_views_wp[0].grad, grad_wp.grad
    assert first_grad_wp is not None
    assert base_grad_wp is not None
    assert int(cast("int", first_grad_wp.ptr)) == int(cast("int", base_grad_wp.ptr))

    wide_wp = _warp_array_of(wp.int32, 20, device)
    strided_wp = odt.as_dense(wide_wp[::2])
    assert not strided_wp.is_contiguous
    strided_views_wp = od.array.split(strided_wp, offsets_wp)
    strided_np = wide_wp.numpy()[::2]
    for view_wp, begin, end in zip(strided_views_wp, starts, [*starts[1:], 10], strict=True):
        assert np.array_equal(view_wp.numpy(), strided_np[begin:end])


def test_split_row_size_counts_rows(device: str) -> None:
    """Class A: ``row_size=3`` splits a flat face buffer at ``3 * offsets``, as numpy does."""
    flat_np = np.arange(3 * 7, dtype=np.int32)
    flat_wp = wp.array(flat_np, dtype=wp.int32, device=device)
    offsets_wp = wp.array(np.array([0, 2, 2, 5, 7], dtype=np.int32), dtype=wp.int32, device=device)

    segments_wp = od.array.split(flat_wp, offsets_wp, row_size=3)

    segments_np = np.split(flat_np, [6, 6, 15])
    assert len(segments_wp) == len(segments_np)
    for segment_wp, segment_np in zip(segments_wp, segments_np, strict=True):
        assert np.array_equal(segment_wp.numpy(), segment_np)
    with pytest.raises(ValueError, match="row_size"):
        od.array.split(flat_wp, offsets_wp, row_size=2)
    with pytest.raises(ValueError, match="offsets must be total-terminated"):
        od.array.split(
            flat_wp,
            wp.array(np.array([0, 8], dtype=np.int32), dtype=wp.int32, device=device),
            row_size=3,
        )


@pytest.mark.parity("allclose", "numpy")
@pytest.mark.parametrize(
    ("dtype_wp", "dtype_np"),
    [(wp.float32, np.float32), (wp.float64, np.float64), (wp.vec3, np.float32)],
    ids=["float32", "float64", "vec3"],
)
def test_allclose_matches_numpy(device: str, dtype_wp: type, dtype_np: type) -> None:
    """
    Class A against [`numpy.allclose`][], on a close pair and a far one.

    The tolerances must instantiate at the input's precision, not always at ``float32``.
    """
    rng = np.random.default_rng(95)
    shape = (6, 3) if dtype_wp is wp.vec3 else (18,)
    a_np = rng.standard_normal(shape).astype(dtype_np)
    a_wp = wp.array(a_np, dtype=dtype_wp, device=device)
    close_wp = wp.array(a_np + dtype_np(1e-9), dtype=dtype_wp, device=device)
    far_wp = wp.array(a_np + dtype_np(1e-2), dtype=dtype_wp, device=device)
    assert od.array.allclose(a_wp, close_wp) == bool(np.allclose(a_np, a_np + dtype_np(1e-9)))
    assert od.array.allclose(a_wp, far_wp) == bool(np.allclose(a_np, a_np + dtype_np(1e-2)))


@pytest.mark.parity("sort_and_argsort", "numpy")
@pytest.mark.parametrize(
    "dtype", [wp.int32, wp.uint32, wp.int64, wp.uint64, wp.float32, wp.float64]
)
def test_sort_and_argsort_every_key_dtype_is_a_stable_argsort(device: str, dtype: type) -> None:
    """
    Class A: every radix-sortable key dtype against ``numpy.argsort(kind="stable")``.

    The keys and the identity payload are seeded in one launch per dtype, so each registered
    overload is reached; a small key range makes ties, where only a stable sort matches. The
    ``int32`` keys also sort over ``end_bit``, the bit length of the largest key, at lengths 1, 2
    and 1000: a sort that stopped a bit short would misorder the keys with that top bit set.
    """
    rng = np.random.default_rng(33)
    keys_np = rng.integers(0, 50, size=5000).astype(wp.dtype_to_numpy(dtype))
    cases: list[tuple[np.ndarray, int | None]] = [(keys_np, None)]
    if dtype is wp.int32:
        for n in (1, 2, 1000):
            bounded_np = rng.integers(0, max(n // 3, 1), size=n).astype(np.int32)
            cases.append((bounded_np, max(1, int(bounded_np.max()).bit_length())))
    assert np.unique(keys_np).size > 1
    for case_np, end_bit in cases:
        keys_wp = wp.array(case_np, dtype=dtype, device=device)
        kwargs = {} if end_bit is None else {"end_bit": end_bit}
        sorted_keys_wp, order_wp = od.array.sort_and_argsort(keys_wp, **kwargs)
        order_np = np.argsort(case_np, kind="stable").astype(np.int32)
        assert np.array_equal(order_wp.numpy(), order_np)
        assert np.array_equal(sorted_keys_wp.numpy(), case_np[order_np])


def test_sort_and_argsort_in_place(device: str) -> None:
    """
    Ordito against ordito: the buffer form returns what ``sort_and_argsort`` returns on its keys.

    ``sort_and_argsort`` carries the ``numpy`` oracle above; this pins the in-place entry point a
    producer kernel feeds, whose upper halves arrive holding garbage the sort must not read.
    """
    rng = np.random.default_rng(35)
    keys_np = rng.standard_normal(4000).astype(np.float32)
    keys_np[::7] = keys_np[1::7][: keys_np[::7].size]  # ties, so stability is visible
    n = keys_np.size
    garbage_np = rng.standard_normal(n).astype(np.float32)
    keys_buffer = wp.array(np.concatenate([keys_np, garbage_np]), dtype=wp.float32, device=device)
    order_buffer = wp.array(
        np.concatenate([np.arange(n), rng.integers(-5, 5, n)]).astype(np.int32), device=device
    )
    sorted_keys_wp, order_wp = od.array.sort_and_argsort_in_place(keys_buffer, order_buffer)
    expected_keys_wp, expected_order_wp = od.array.sort_and_argsort(
        wp.array(keys_np, dtype=wp.float32, device=device)
    )
    assert sorted_keys_wp.shape == (n,)
    assert np.array_equal(order_wp.numpy(), expected_order_wp.numpy())
    assert np.array_equal(sorted_keys_wp.numpy(), expected_keys_wp.numpy())
    empty_keys_wp, empty_order_wp = od.array.sort_and_argsort_in_place(
        warp_empty(0, wp.int32, device), warp_empty(0, wp.int32, device)
    )
    assert empty_keys_wp.shape == (0,)
    assert empty_order_wp.shape == (0,)
    for n_keys, n_order in ((6, 4), (5, 5)):  # unpaired, then odd
        with pytest.raises(ValueError, match="one even length"):
            od.array.sort_and_argsort_in_place(
                wp.zeros(n_keys, dtype=wp.int32, device=device),
                wp.zeros(n_order, dtype=wp.int32, device=device),
            )


@pytest.mark.parity("sort_rows", "numpy")
@pytest.mark.parametrize("n_cols", [1, 4, 12])
@pytest.mark.parametrize(("dtype", "dtype_np"), [(wp.float32, np.float32), (wp.int32, np.int32)])
def test_sort_rows(device: str, n_cols: int, dtype: type, dtype_np: type) -> None:
    """
    Class A: ``np.sort(axis=1)``, on both sides of ``SORT_ROWS_INSERTION_MAX_COLS``.

    Four columns take the in-register insertion sort, twelve the segmented radix sort, and one
    column is the no-op early return; the integer rows carry duplicates within a row.
    """
    assert 4 <= od.array.SORT_ROWS_INSERTION_MAX_COLS < 12
    rng = np.random.default_rng(42)
    data = rng.integers(-50, 50, size=(32, n_cols)).astype(dtype_np)
    if dtype is wp.float32:
        data = rng.random(size=(32, n_cols), dtype=np.float32) - np.float32(0.5)
    sorted_data_np = np.sort(data, axis=1)

    data_wp = odt.as_array2d(wp.array(data, dtype=dtype, device=device), dtype)
    od.array.sort_rows(data_wp)
    assert np.array_equal(data_wp.numpy(), sorted_data_np)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.mat22d])
def test_triplet_buffers(dtype: type, device: str) -> None:
    """
    Three same-length buffers on the requested device, int32 indices and ``dtype`` values.

    A zero-entry build is a real case (an empty mesh), so the buffers must also allocate empty.
    """
    for n_triplets in (12, 0):
        rows_wp, cols_wp, values_wp = od.array.triplet_buffers(n_triplets, dtype, device)

        for buffer_wp in (rows_wp, cols_wp, values_wp):
            assert buffer_wp.shape == (n_triplets,)
            assert wp.get_device(str(buffer_wp.device)) == wp.get_device(device)
        assert rows_wp.dtype == wp.int32
        assert cols_wp.dtype == wp.int32
        assert values_wp.dtype == dtype


def test_bsr_with_values_shares_the_pattern(device: str) -> None:
    """
    Not a library comparison: the result is ``matrix``'s pattern under the new values.

    All-one values over a cotangent Laplacian's pattern make each row sum to its stored count, and
    the pattern arrays are ``matrix``'s own. A ``values`` sized off ``nnz`` rather than the storage
    slots raises.
    """
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=2, device=device)
    laplacian_wp = od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=wp.float64)
    n = int(laplacian_wp.nrow)
    ones_wp = wp.full(laplacian_wp.values.shape[0], 1.0, dtype=wp.float64, device=device)
    counts_wp = od.array.bsr_with_values(laplacian_wp, ones_wp)
    assert counts_wp.offsets is laplacian_wp.offsets
    assert counts_wp.columns is laplacian_wp.columns
    offsets_np = laplacian_wp.offsets.numpy()
    row_sums_wp = wp.zeros(n, dtype=wp.float64, device=device)
    odt.bsr_mv(counts_wp, wp.ones(n, dtype=wp.float64, device=device), row_sums_wp)
    assert np.array_equal(row_sums_wp.numpy(), np.diff(offsets_np).astype(np.float64))
    with pytest.raises(ValueError, match="storage slot"):
        od.array.bsr_with_values(laplacian_wp, odt.as_dense(ones_wp[:-1]))


@pytest.mark.parity("block_diag", "scipy")
def test_block_diag_matches_scipy(device: str) -> None:
    """
    Class A, against ``scipy.sparse.block_diag`` of the same operators written out densely.

    The stack mixes a ``wp.mat22d`` operator -- entering as its scalar expansion over interleaved
    unknowns -- with two scalar ones, one of them a duplicate-accumulating triplet build whose
    ``nnz`` is a stale capacity: a stack sized off that field would place the
    second block's rows at the wrong entries. A repeated call returns the same matrix, which is what
    lets a solve against it replay its recorded loop.
    """
    rng = np.random.default_rng(29)
    n_blocks = 6
    dense_block_np = rng.standard_normal((2 * n_blocks, 2 * n_blocks))
    blocks_np = dense_block_np.reshape(n_blocks, 2, n_blocks, 2).transpose(0, 2, 1, 3)
    rows_np, cols_np = np.meshgrid(np.arange(n_blocks), np.arange(n_blocks), indexing="ij")
    vector_wp = wps.bsr_from_triplets(
        n_blocks,
        n_blocks,
        wp.array(rows_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(cols_np.ravel().astype(np.int32), dtype=wp.int32, device=device),
        wp.array(np.ascontiguousarray(blocks_np.reshape(-1, 2, 2)), dtype=wp.mat22d, device=device),
    )
    assert odt.has_blocks(vector_wp, wp.mat22d)
    n = 9
    rows = rng.integers(0, n, 40).astype(np.int32)
    cols = rng.integers(0, n, 40).astype(np.int32)
    vals = rng.standard_normal(40)
    scalar_coo_np = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n, n))
    scalar_wp = scipy_to_bsr(scalar_coo_np, device)
    # Duplicates, so the triplet build's ``nnz`` really is a capacity.
    assert len(set(zip(rows.tolist(), cols.tolist(), strict=True))) < rows.size
    scalar_np = scalar_coo_np.toarray()

    stacked_wp = od.array.block_diag((vector_wp, scalar_wp, scalar_wp))

    expected_np = scipy.sparse.block_diag((dense_block_np, scalar_np, scalar_np)).toarray()
    assert stacked_wp.nrow == expected_np.shape[0]
    assert np.allclose(
        bsr_to_dense(stacked_wp, expected_np.shape[0]), expected_np, rtol=1e-12, atol=1e-12
    )
    assert od.array.block_diag((vector_wp, scalar_wp, scalar_wp)) is stacked_wp


def test_block_diag_stacks_zero_row_operators(device: str) -> None:
    """
    Class A, against ``scipy.sparse.block_diag`` with an empty operator between two others.

    A zero-row operator has no entry storage (its ``columns`` and ``values`` hold no allocation),
    which once made the stack raise a ``TypeError`` instead of contributing nothing. A stack of only
    such operators is the empty operator.
    """
    rng = np.random.default_rng(41)
    first_np = scipy.sparse.random(5, 5, density=0.5, random_state=rng, format="coo")
    second_np = scipy.sparse.random(3, 3, density=0.5, random_state=rng, format="coo")
    empty_wp = od.array.empty_square_bsr(0, wp.float64, device)
    assert first_np.nnz > 0
    assert second_np.nnz > 0

    stacked_wp = od.array.block_diag(
        (scipy_to_bsr(first_np, device), empty_wp, scipy_to_bsr(second_np, device))
    )

    expected_np = scipy.sparse.block_diag((first_np, second_np)).toarray()
    assert stacked_wp.nrow == expected_np.shape[0] == 8
    assert np.allclose(bsr_to_dense(stacked_wp, 8), expected_np, rtol=1e-12, atol=1e-12)

    empty_stack_wp = od.array.block_diag(
        (empty_wp, od.array.empty_square_bsr(0, wp.float64, device))
    )
    assert empty_stack_wp.nrow == empty_stack_wp.ncol == 0
    assert np.array_equal(empty_stack_wp.offsets.numpy(), [0])


def test_scalar_expansion_matches_scipy(device: str) -> None:
    """
    Class A, against ``scipy.sparse.bsr_matrix(...).toarray()`` of the same 2 x 2 blocks.

    The operator is a duplicate-accumulating triplet build, so its ``nnz`` is a stale capacity.
    A repeated call returns the same matrix, and values rewritten in place are what it then holds:
    the storage is kept per operator and rewritten on every call.
    """
    rng = np.random.default_rng(31)
    n_blocks = 7
    rows = rng.integers(0, n_blocks, 30).astype(np.int32)
    cols = rng.integers(0, n_blocks, 30).astype(np.int32)
    blocks_np = rng.standard_normal((30, 2, 2))
    assert len(set(zip(rows.tolist(), cols.tolist(), strict=True))) < rows.size
    matrix_wp = wps.bsr_from_triplets(
        n_blocks,
        n_blocks,
        wp.array(rows, dtype=wp.int32, device=device),
        wp.array(cols, dtype=wp.int32, device=device),
        wp.array(blocks_np, dtype=wp.mat22d, device=device),
    )
    assert odt.has_blocks(matrix_wp, wp.mat22d)
    count = int(matrix_wp.offsets.numpy()[n_blocks])
    expected_np = scipy.sparse.bsr_matrix(
        (
            matrix_wp.values.numpy()[:count],
            matrix_wp.columns.numpy()[:count],
            matrix_wp.offsets.numpy()[: n_blocks + 1],
        ),
        shape=(2 * n_blocks, 2 * n_blocks),
    ).toarray()
    assert np.ptp(expected_np) > 1e-3

    scalar_wp = od.array.scalar_expansion(matrix_wp)

    assert (scalar_wp.nrow, scalar_wp.ncol) == (2 * n_blocks, 2 * n_blocks)
    assert np.allclose(bsr_to_dense(scalar_wp, 2 * n_blocks), expected_np, rtol=1e-12, atol=1e-12)
    matrix_wp.values.assign(
        wp.array(2.0 * matrix_wp.values.numpy(), dtype=wp.mat22d, device=device)
    )
    assert od.array.scalar_expansion(matrix_wp) is scalar_wp

    # No block row expands to no scalar row.
    empty_wp = od.array.scalar_expansion(od.array.empty_square_bsr(0, wp.mat22d, device))
    assert (int(empty_wp.nrow), int(empty_wp.ncol)) == (0, 0)
    assert np.array_equal(empty_wp.offsets.numpy(), [0])
    assert np.allclose(
        bsr_to_dense(scalar_wp, 2 * n_blocks), 2.0 * expected_np, rtol=1e-12, atol=1e-12
    )


@pytest.mark.parity("csr_from_keys", "scipy")
def test_csr_from_keys_matches_scipy(device: str) -> None:
    """
    Class B: ``scipy.sparse.coo_matrix(...).tocsr()``, values summed through ``starts``.

    Random duplicated keys plus sentinels (``n_rows * n_cols``, which must be dropped). Offsets and
    columns are compared directly; the per-entry value is rebuilt by summing the payload's values
    over ``order[starts[e] : starts[e + 1]]`` and compared with scipy's summed duplicates, and each
    run's payloads must be in ascending (written) order.
    """
    n_rows, n_cols, count = 6, 5, 80
    rng = np.random.default_rng(31)
    rows_np = rng.integers(0, n_rows, size=count)
    cols_np = rng.integers(0, n_cols, size=count)
    sentinel_np = rng.random(count) < 0.15
    keys_np = np.where(sentinel_np, n_rows * n_cols, rows_np * n_cols + cols_np).astype(np.uint64)
    values_np = rng.random(count)

    keys_wp, order_wp = od.array.csr_key_buffers(count, device)
    wp.copy(keys_wp, wp.array(keys_np, dtype=wp.uint64, device=device))
    wp.copy(order_wp, wp.array(np.arange(count, dtype=np.int32), dtype=wp.int32, device=device))
    offsets_wp, columns_wp, starts_wp = od.array.csr_from_keys(
        keys_wp, order_wp, count, n_rows, n_cols
    )

    kept = ~sentinel_np
    csr_sp = scipy.sparse.coo_matrix(
        (values_np[kept], (rows_np[kept], cols_np[kept])), shape=(n_rows, n_cols)
    ).tocsr()
    csr_sp.sum_duplicates()
    csr_sp.sort_indices()
    nnz = csr_sp.nnz
    assert 0 < nnz < kept.sum()
    offsets_np = offsets_wp.numpy()
    assert np.array_equal(offsets_np, csr_sp.indptr)
    assert np.array_equal(columns_wp.numpy()[:nnz], csr_sp.indices)
    starts_np = starts_wp.numpy()
    order_np = order_wp.numpy()
    summed_np = np.array(
        [values_np[order_np[starts_np[e] : starts_np[e + 1]]].sum() for e in range(nnz)]
    )
    assert np.allclose(summed_np, csr_sp.data, rtol=1e-5, atol=1e-5)
    for e in range(nnz):
        run_np = order_np[starts_np[e] : starts_np[e + 1]]
        assert np.all(np.diff(run_np) > 0)


@pytest.mark.parametrize("case", ["plain", "sentinels", "repeated", "hub", "unordered", "far"])
@pytest.mark.parametrize("deterministic", [True, False])
def test_csr_from_keys_by_rows(
    monkeypatch: pytest.MonkeyPatch, device: str, case: str, deterministic: bool
) -> None:
    """
    Ordito against ordito: many keys' counting sort gives the radix sort's pattern and payloads.

    ``test_csr_from_keys_matches_scipy`` carries the oracle for the radix sort, whose few keys take
    it, so the size gate is forced each way. ``repeated`` writes every payload twice, on one key
    now and then. Sentinels in deterministic mode, whose own order is arrival's, a long row, a
    payload out of order and keys far from their rows' order past the cache are the radix sort's.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("the CPU keeps the radix sort")
    n_rows, n_cols, count = 700, 900, 9_000
    rng = np.random.default_rng(37)
    rows_np = rng.integers(0, n_rows, size=count)
    cols_np = rng.integers(0, n_cols, size=count) // 60
    payload_np = np.arange(count, dtype=np.int32)
    if case == "hub":
        rows_np[::40] = 3
    keys_np = (rows_np * n_cols + cols_np).astype(np.uint64)
    if case == "repeated":
        payload_np //= 2
        keys_np[1 : count // 2 : 2] = keys_np[: count // 2 : 2]
    elif case == "unordered":
        payload_np[[10, 4_000]] = payload_np[[4_000, 10]]
    elif case == "sentinels":
        keys_np[rng.random(count) < 0.1] = n_rows * n_cols

    def buffers() -> tuple[wp.array[wp.uint64], wp.array[wp.int32]]:
        keys_wp, order_wp = od.array.csr_key_buffers(count, device)
        wp.copy(keys_wp, wp.array(keys_np, dtype=wp.uint64, device=device))
        wp.copy(order_wp, wp.array(payload_np, dtype=wp.int32, device=device))
        return keys_wp, order_wp

    def pattern() -> tuple[np.ndarray, ...]:
        keys_wp, order_wp = buffers()
        offsets_wp, columns_wp, starts_wp = od.array.csr_from_keys(
            keys_wp, order_wp, count, n_rows, n_cols
        )
        nnz = int(offsets_wp.numpy()[-1])
        kept = int(np.count_nonzero(keys_np < n_rows * n_cols))
        return (
            offsets_wp.numpy(),
            columns_wp.numpy()[:nnz],
            starts_wp.numpy()[:nnz],
            keys_wp.numpy()[:count],
            order_wp.numpy()[: count if deterministic else kept],
        )

    with od.config.deterministic(deterministic):
        radix = pattern()
        monkeypatch.setattr(_common, "EDGE_BUCKETS_FROM_HALFEDGES", 0)
        if case == "far":
            monkeypatch.setattr(_common, "_EDGE_BUCKETS_ORDERED_FROM_HALFEDGES", 0)
        ranked = _common._rank_row_keys(  # pyright: ignore[reportPrivateUsage]
            *buffers(), count, n_rows, n_cols
        )
        taken = case in ("plain", "repeated") or (case == "sentinels" and not deterministic)
        assert ranked == taken
        counted = pattern()
    assert 0 < radix[1].size < count
    for radix_np, counted_np in zip(radix, counted, strict=True):
        assert np.array_equal(radix_np, counted_np)


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.int32])
def test_csr_from_triplets_matches_warp_sparse(dtype: type, device: str) -> None:
    """
    ``csr_from_triplets`` assembles what ``warp.sparse.bsr_from_triplets`` assembles.

    Not a library comparison: Warp's own builder is the oracle for the replacement. The triplets
    carry duplicates, indices outside the matrix on both axes, and empty rows. The pattern must be
    identical and the values equal to rounding -- bit-identical on CUDA, where both sum in triplet
    order; Warp's CPU path sums in another order.
    """
    rng = np.random.default_rng(3)
    n_rows, n_cols, m = 40, 30, 500
    rows_np = rng.integers(-2, n_rows + 2, m).astype(np.int32)
    cols_np = rng.integers(-2, n_cols + 2, m).astype(np.int32)
    values_np = (rng.standard_normal(m) * 10).astype(wp.dtype_to_numpy(dtype))
    rows_np[rows_np == 7] = 8  # an empty row
    rows_wp = wp.array(rows_np, dtype=wp.int32, device=device)
    cols_wp = wp.array(cols_np, dtype=wp.int32, device=device)
    values_wp = wp.array(values_np, dtype=dtype, device=device)
    warp_wp = wps.bsr_from_triplets(
        n_rows, n_cols, rows_wp, cols_wp, values_wp, prune_numerical_zeros=False
    )
    ours_wp = od.array.csr_from_triplets(n_rows, n_cols, rows_wp, cols_wp, values_wp)
    assert isinstance(warp_wp, odt.BsrMatrix)
    n_entries = warp_wp.nnz_sync()
    assert ours_wp.nnz_sync() == n_entries
    assert np.array_equal(ours_wp.offsets.numpy(), warp_wp.offsets.numpy())
    assert np.array_equal(ours_wp.columns.numpy()[:n_entries], warp_wp.columns.numpy()[:n_entries])
    assert np.allclose(
        ours_wp.values.numpy()[:n_entries], warp_wp.values.numpy()[:n_entries], rtol=1e-6, atol=1e-5
    )


def test_csr_from_triplets_prunes_assembled_zeros(device: str) -> None:
    """
    Pruning drops every entry whose *sum* is zero, where ``bsr_from_triplets`` keeps it.

    Not a library comparison: Warp's builder is the oracle, and the two are meant to differ in one
    way. Warp drops zero-valued triplets before summing, so an entry whose triplets cancel stays,
    holding zero; ``csr_from_triplets`` drops it. Every entry Warp keeps that ours drops must
    therefore hold zero there, and every entry ours keeps must match Warp's.
    """
    # (0, 0): 1 + 2; (1, 1): 3 - 3 cancels; (2, 0): a lone zero triplet; (2, 2): 4.
    rows_wp = wp.array([0, 0, 1, 1, 2, 2], dtype=wp.int32, device=device)
    cols_wp = wp.array([0, 0, 1, 1, 0, 2], dtype=wp.int32, device=device)
    values_wp = wp.array([1.0, 2.0, 3.0, -3.0, 0.0, 4.0], dtype=wp.float32, device=device)
    ours_wp = od.array.csr_from_triplets(
        3, 3, rows_wp, cols_wp, values_wp, prune_numerical_zeros=True
    )
    warp_wp = wps.bsr_from_triplets(3, 3, rows_wp, cols_wp, values_wp, prune_numerical_zeros=True)
    assert odt.has_blocks(warp_wp, wp.float32)
    n_ours, n_warp = ours_wp.nnz_sync(), warp_wp.nnz_sync()
    assert np.array_equal(ours_wp.offsets.numpy(), [0, 1, 1, 2])
    assert np.array_equal(ours_wp.columns.numpy()[:n_ours], [0, 2])
    assert np.array_equal(ours_wp.values.numpy()[:n_ours], [3.0, 4.0])

    def entries(matrix: odt.BsrMatrix[wp.float32], n: int) -> dict[tuple[int, int], float]:
        offsets = matrix.offsets.numpy()
        rows = np.repeat(np.arange(offsets.size - 1), np.diff(offsets))
        return dict(
            zip(
                zip(rows.tolist(), matrix.columns.numpy()[:n].tolist(), strict=True),
                matrix.values.numpy()[:n].tolist(),
                strict=True,
            )
        )

    ours, warp = entries(ours_wp, n_ours), entries(warp_wp, n_warp)
    assert all(warp.get(key) == value for key, value in ours.items())
    dropped = [value for key, value in warp.items() if key not in ours]
    assert dropped == [0.0]  # (1, 1): Warp keeps the cancelled entry


@pytest.mark.parametrize("prune", [False, True])
@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.int32])
def test_csr_from_coo_keys_matches_csr_from_triplets(dtype: type, prune: bool, device: str) -> None:
    """
    Keys written by the caller assemble the matrix the same triplets assemble, bit for bit.

    Ordito against ordito: ``csr_from_triplets`` is pinned to ``bsr_from_triplets`` above, and
    this entry point differs from it only in who writes the keys. Duplicates, out-of-range indices
    (the sentinel key), an otherwise empty row holding a cancelling pair and a zero-valued
    contribution, which pruning must drop, are all present. The keys here keep the zero-valued
    contribution in range, so pruning on the sums alone must match the triplet build, which
    sentinels it before the sort.
    """
    rng = np.random.default_rng(5)
    n_rows, n_cols, m = 40, 30, 500
    rows_np = rng.integers(-2, n_rows + 2, m).astype(np.int32)
    cols_np = rng.integers(-2, n_cols + 2, m).astype(np.int32)
    rows_np[rows_np == 7] = 8  # an empty row
    values_np = (rng.standard_normal(m) * 10).astype(wp.dtype_to_numpy(dtype))
    # Row 7: (7, 3) cancels and (7, 4) is a lone zero, so the row is empty only when pruned.
    rows_np[:3] = 7
    cols_np[:3] = [3, 3, 4]
    values_np[:3] = [5, -5, 0]
    inside = (rows_np >= 0) & (rows_np < n_rows) & (cols_np >= 0) & (cols_np < n_cols)
    keys_np = np.where(
        inside, rows_np.astype(np.uint64) * n_cols + cols_np.astype(np.uint64), n_rows * n_cols
    ).astype(np.uint64)
    keys_wp, order_wp = od.array.csr_key_buffers(m, device)
    wp.copy(keys_wp, wp.array(keys_np, dtype=wp.uint64, device=device))
    wp.copy(order_wp, wp.array(np.arange(m, dtype=np.int32), dtype=wp.int32, device=device))
    values_wp = wp.array(values_np, dtype=dtype, device=device)
    ours_wp = od.array.csr_from_coo_keys(
        n_rows, n_cols, keys_wp, order_wp, values_wp, prune_numerical_zeros=prune
    )
    triplets_wp = od.array.csr_from_triplets(
        n_rows,
        n_cols,
        wp.array(rows_np, dtype=wp.int32, device=device),
        wp.array(cols_np, dtype=wp.int32, device=device),
        values_wp,
        prune_numerical_zeros=prune,
    )
    n_entries = triplets_wp.nnz_sync()
    assert n_entries > n_rows
    offsets_np = triplets_wp.offsets.numpy()
    assert offsets_np[8] - offsets_np[7] == (0 if prune else 2)
    assert ours_wp.nnz_sync() == n_entries
    assert np.array_equal(ours_wp.offsets.numpy(), triplets_wp.offsets.numpy())
    assert np.array_equal(
        ours_wp.columns.numpy()[:n_entries], triplets_wp.columns.numpy()[:n_entries]
    )
    assert np.array_equal(
        ours_wp.values.numpy()[:n_entries], triplets_wp.values.numpy()[:n_entries]
    )


def test_csr_from_coo_keys_rejects_mismatched_buffers(device: str) -> None:
    """Not a parity assert: sort buffers not twice the value count are refused."""
    keys_wp, order_wp = od.array.csr_key_buffers(3, device)
    values_wp = wp.zeros(4, dtype=wp.float32, device=device)
    with pytest.raises(ValueError, match="keys and order must have length 8"):
        od.array.csr_from_coo_keys(2, 2, keys_wp, order_wp, values_wp)
    empty_wp = od.array.csr_from_coo_keys(
        2, 2, *od.array.csr_key_buffers(0, device), wp.zeros(0, dtype=wp.float32, device=device)
    )
    assert np.array_equal(empty_wp.offsets.numpy(), [0, 0, 0])


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.int32])
@pytest.mark.parametrize("synced", [True, False], ids=["synced", "capacity"])
def test_csr_transpose(dtype: type, synced: bool, device: str) -> None:
    """
    ``csr_transpose`` returns the transpose, rows sorted, values bit for bit.

    Class A against NumPy's dense transpose, plus Warp's ``bsr_transposed`` for the stored layout
    (which takes floats only). The input has duplicates summed, empty rows and empty columns, and
    is handed over both with ``nnz`` synced and with ``nnz`` still the triplet count, so the
    capacity tail is exercised.
    """
    rng = np.random.default_rng(11)
    n_rows, n_cols, m = 37, 53, 400
    rows_np = rng.integers(0, n_rows, m).astype(np.int32)
    cols_np = rng.integers(0, n_cols, m).astype(np.int32)
    rows_np[rows_np == 5] = 6  # an empty row
    cols_np[cols_np == 9] = 10  # an empty column
    values_np = (rng.standard_normal(m) * 10).astype(wp.dtype_to_numpy(dtype))
    matrix_wp = od.array.csr_from_triplets(
        n_rows,
        n_cols,
        wp.array(rows_np, dtype=wp.int32, device=device),
        wp.array(cols_np, dtype=wp.int32, device=device),
        wp.array(values_np, dtype=dtype, device=device),
    )

    def dense(matrix: odt.BsrMatrix[Any], shape: tuple[int, int]) -> npt.NDArray[np.float64]:
        offsets = matrix.offsets.numpy()
        stored = int(offsets[-1])
        out = np.zeros(shape)
        rows = np.repeat(np.arange(shape[0]), np.diff(offsets))
        out[rows, matrix.columns.numpy()[:stored]] = matrix.values.numpy()[:stored]
        return out

    dense_np = dense(matrix_wp, (n_rows, n_cols))
    if synced:
        matrix_wp.nnz_sync()
    transposed_wp = od.array.csr_transpose(matrix_wp)
    assert (transposed_wp.nrow, transposed_wp.ncol) == (n_cols, n_rows)
    n_entries = transposed_wp.nnz_sync()
    assert n_entries == matrix_wp.nnz_sync()
    assert np.array_equal(dense(transposed_wp, (n_cols, n_rows)), dense_np.T)
    columns_np = transposed_wp.columns.numpy()[:n_entries]
    offsets_np = transposed_wp.offsets.numpy()
    for row in range(n_cols):
        assert np.all(np.diff(columns_np[offsets_np[row] : offsets_np[row + 1]]) > 0)
    if dtype != wp.int32:
        warp_wp = odt.bsr_transposed(matrix_wp)
        assert np.array_equal(offsets_np, warp_wp.offsets.numpy())
        assert np.array_equal(columns_np, warp_wp.columns.numpy()[:n_entries])
        assert np.array_equal(
            transposed_wp.values.numpy()[:n_entries], warp_wp.values.numpy()[:n_entries]
        )


def _table_for_row_build(shape: str) -> tuple[int, int, npt.NDArray[np.int32], npt.NDArray[Any]]:
    """Return ``(n_rows, n_cols, cells, values)`` of coordinates whose rows have ``shape``."""
    rng = np.random.default_rng(17)
    n_rows, n_cols = 400, 300
    # Lengths up to 8, some empty; ``wide`` adds rows on both sides of the 16 the register network
    # holds, and ``hub`` one row past the longest the build sorts in place.
    lengths = rng.integers(0, 9, n_rows)
    if shape == "wide":
        lengths[[3, 50, 51, 52, 399]] = [15, 16, 17, 80, 40]
    if shape == "hub":
        lengths[7] = 200
    if shape == "crowded":
        lengths += 10
    rows = np.repeat(np.arange(n_rows), lengths)
    cols = np.concatenate([rng.permutation(n_cols)[:length] for length in lengths])
    cells = np.stack([rows, cols], axis=1)
    if shape in ("repeated", "wide"):
        cells = np.concatenate([cells, cells[::3], cells[::7]])
    if shape == "outside":
        cells[::11, 0] = -1
        cells[5::13, 0] = n_rows
        cells[7::17, 1] = n_cols
        cells[9::19, 1] = -3
    cells = cells[rng.permutation(cells.shape[0])].astype(np.int32)
    return n_rows, n_cols, cells, rng.integers(-9, 10, cells.shape[0])


@pytest.mark.parametrize("dtype", [wp.float32, wp.float64, wp.int32])
@pytest.mark.parametrize("shape", ["short", "repeated", "wide", "outside", "hub", "crowded"])
def test_large_csr_builds_match_scipy(
    shape: str, dtype: type, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The row-by-row build of large tables on CUDA, forced at a small size, stores what SciPy does.

    Class A against ``scipy.sparse``: offsets, sorted columns and values of ``csr_from_triplets``,
    and of its transpose by ``csr_transpose``. The values are small integers, so a sum has one
    answer in any order. A ``hub`` row and a ``crowded`` table are refused and take the radix sort,
    as every CPU build does, which the launches recorded here check.
    """
    monkeypatch.setattr(_common, "_CSR_BY_ROWS_FROM_ENTRIES", 1)
    launched: list[str] = []
    launch = _launch.launch

    def recording(kernel: wp.Kernel, *args: Any, **kwargs: Any) -> Any:
        launched.append(kernel.key)
        return launch(kernel, *args, **kwargs)

    monkeypatch.setattr(_launch, "launch", recording)
    n_rows, n_cols, cells_np, values_np = _table_for_row_build(shape)
    matrix_wp = od.array.csr_from_triplets(
        n_rows,
        n_cols,
        wp.array(cells_np[:, 0].copy(), dtype=wp.int32, device=device),
        wp.array(cells_np[:, 1].copy(), dtype=wp.int32, device=device),
        wp.array(values_np, dtype=dtype, device=device),
    )
    by_rows = any(key.startswith("sort_csr_rows") for key in launched)
    assert by_rows == (wp.get_device(device).is_cuda and shape not in ("hub", "crowded"))
    assert any(key.startswith("merge_csr_rows") for key in launched) == (
        by_rows and shape in ("repeated", "wide")
    )

    inside = ((cells_np >= 0) & (cells_np < [n_rows, n_cols])).all(axis=1)
    expected = scipy.sparse.coo_matrix(
        (values_np[inside], (cells_np[inside, 0], cells_np[inside, 1])), shape=(n_rows, n_cols)
    ).tocsr()
    for result_wp, oracle in (
        (matrix_wp, expected),
        (od.array.csr_transpose(matrix_wp), expected.T.tocsr()),
    ):
        oracle.sort_indices()
        n_entries = result_wp.nnz_sync()
        assert n_entries == oracle.nnz
        assert np.array_equal(result_wp.offsets.numpy(), oracle.indptr)
        assert np.array_equal(result_wp.columns.numpy()[:n_entries], oracle.indices)
        assert np.array_equal(result_wp.values.numpy()[:n_entries], oracle.data)


@pytest.mark.parametrize("dtype", [None, wp.float64, wp.int32])
def test_index_sparse_of_a_large_table(
    dtype: type | None, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ``index_sparse`` built row by row counts a corner a face repeats, and drops one out of range.

    Class A against ``scipy.sparse``, at the size gate forced low.
    """
    monkeypatch.setattr(_common, "_CSR_BY_ROWS_FROM_ENTRIES", 1)
    rng = np.random.default_rng(5)
    faces_np = rng.integers(0, 90, (180, 3)).astype(np.int32)
    faces_np[::20, 1] = faces_np[::20, 0]
    faces_np[4] = [-1, 90, 3]
    faces_wp = odt.as_array2d(wp.array(faces_np, dtype=wp.int32, device=device), wp.int32)
    result_wp = od.array.index_sparse(90, faces_wp, dtype=dtype)
    rows_np, cols_np = faces_np.ravel(), np.repeat(np.arange(180), 3)
    inside = (rows_np >= 0) & (rows_np < 90)
    oracle = scipy.sparse.coo_matrix(
        (np.ones(inside.sum()), (rows_np[inside], cols_np[inside])), shape=(90, 180)
    ).tocsr()
    oracle.sort_indices()
    n_entries = result_wp.nnz_sync()
    assert oracle.data.max() == 2.0
    assert np.array_equal(result_wp.offsets.numpy(), oracle.indptr)
    assert np.array_equal(result_wp.columns.numpy()[:n_entries], oracle.indices)
    assert np.array_equal(result_wp.values.numpy()[:n_entries], oracle.data)


@pytest.mark.parametrize("n_rows", [3, 64])
def test_csr_transpose_ignores_a_long_capacity_tail(n_rows: int, device: str) -> None:
    """
    A matrix whose ``nnz`` counts many times its stored entries transposes to the stored ones alone.

    Class A against NumPy's transpose. A mesh operator's ``columns`` and ``values`` can be twice as
    long as its entries; the tail here holds coordinates that would be valid entries, so reading it
    would show, and it is longer than the row count and no multiple of it.
    """
    rng = np.random.default_rng(3)
    dense_np = np.where(rng.random((n_rows, 7)) < 0.4, rng.integers(1, 9, (n_rows, 7)), 0)
    rows_np, cols_np = np.nonzero(dense_np)
    n_entries = rows_np.size
    offsets_np = np.zeros(n_rows + 1, np.int32)
    offsets_np[1:] = np.cumsum((dense_np != 0).sum(axis=1))
    columns_np = np.full(5 * n_entries + 1, 2, np.int32)
    values_np = np.full(5 * n_entries + 1, 99.0, np.float32)
    columns_np[:n_entries] = cols_np
    values_np[:n_entries] = dense_np[rows_np, cols_np]
    matrix_wp = od.array.bsr_from_csr(
        n_rows,
        7,
        wp.array(offsets_np, dtype=wp.int32, device=device),
        wp.array(columns_np, dtype=wp.int32, device=device),
        wp.array(values_np, dtype=wp.float32, device=device),
    )
    transposed_wp = od.array.csr_transpose(matrix_wp)
    assert transposed_wp.nnz_sync() == n_entries
    result_np = np.zeros((7, n_rows))
    bounds_np = transposed_wp.offsets.numpy()
    for row in range(7):
        entries = slice(bounds_np[row], bounds_np[row + 1])
        result_np[row, transposed_wp.columns.numpy()[entries]] = transposed_wp.values.numpy()[
            entries
        ]
    assert np.array_equal(result_np, dense_np.T)


@pytest.mark.parity("index_sparse", "trimesh")
@pytest.mark.parametrize("data", [None, np.arange(1, 13, dtype=np.int32)])
def test_index_sparse(data: npt.NDArray[np.int32] | None, device: str):
    """Class A against ``trimesh.geometry.index_sparse``: the offsets and values as returned."""
    n_rows = 4
    indices = np.array([[0, 1, 2], [0, 3, 1], [1, 2, 3], [0, 2, 3]])

    result_np = tm.geometry.index_sparse(n_rows, indices, data).tocsr()

    indices_wp = odt.as_array2d(wp.array(indices, dtype=wp.int32, device=device), wp.int32)
    data_wp = wp.array(data, dtype=wp.int32, device=device) if data is not None else None

    result_wp = od.array.index_sparse(n_rows, indices_wp, data_wp)
    assert result_wp.values.dtype == (data_wp.dtype if data_wp is not None else wp.float32)
    assert np.array_equal(result_wp.offsets.numpy(), result_np.indptr)
    assert np.array_equal(result_wp.values.numpy(), result_np.data)


@pytest.mark.parity("index_sparse", "trimesh")
def test_index_sparse_of_no_indices(device: str) -> None:
    """Class A against ``trimesh.geometry.index_sparse``: no index, an all-empty row table."""
    result_np = tm.geometry.index_sparse(4, np.zeros((0, 3), dtype=np.int64)).tocsr()
    indices_wp = odt.as_array2d(wp.zeros((0, 3), dtype=wp.int32, device=device), wp.int32)

    result_wp = od.array.index_sparse(4, indices_wp)

    assert (int(result_wp.nrow), int(result_wp.ncol)) == result_np.shape
    assert np.array_equal(result_wp.offsets.numpy(), result_np.indptr)
    assert result_wp.columns.size == result_np.nnz == 0


def test_index_sparse_repeated_indices(device: str):
    n_rows = 4
    indices = np.array([[0, 1, 0], [3, 3, 1], [1, 2, 3]])
    data = np.ones(9, dtype=np.int32)
    result_np = tm.geometry.index_sparse(n_rows, indices, data).tocsr()

    indices_wp = odt.as_array2d(wp.array(indices, dtype=wp.int32, device=device), wp.int32)
    data_wp = wp.array(data, dtype=wp.int32, device=device)

    result_wp = od.array.index_sparse(n_rows, indices_wp, data_wp, dtype=wp.float64)
    assert result_wp.values.dtype == wp.float64
    result_csr = scipy.sparse.csr_matrix(
        (result_wp.values.numpy(), result_wp.columns.numpy(), result_wp.offsets.numpy()),
        shape=result_wp.shape,
    )
    assert np.array_equal(result_csr.todense(), result_np.todense())


def test_index_sparse_uses_the_input_device(device: str) -> None:
    """
    The implicit ``wp.ones`` lands on ``indices``' device, not Warp's current one.

    Needs two devices to say anything, so it skips without CUDA. Before the ``device=`` was
    supplied, ``bsr_from_triplets`` rejected the mixed set with "Rows and columns must reside on
    the destination matrix device, got cuda:0, cuda:0 and cpu" -- and every other test in this file
    passed, because each one runs with its arrays' device already current.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("needs a second device to distinguish 'input' from 'current'")
    indices_wp = odt.as_array2d(
        wp.array(np.array([[0, 1, 2], [1, 2, 3]]), dtype=wp.int32, device=device), wp.int32
    )
    with wp.ScopedDevice("cpu"):
        matrix = od.array.index_sparse(4, indices_wp)
    assert str(matrix.values.device) == str(indices_wp.device)


@pytest.mark.parity("isin", "numpy")
@pytest.mark.parametrize("shape", [(12, 3), (4, 3, 2)], ids=["2d", "rank3"])
def test_isin_matches_numpy_at_every_rank(device: str, shape: tuple[int, ...]) -> None:
    """
    Class A against [`numpy.isin`][]: membership is a per-element predicate, so any rank works.

    Ranks above one round-trip through flatten and reshape; the mask keeps the input's shape.
    """
    rng = np.random.default_rng(13)
    elements_np = rng.integers(0, 15, size=shape, dtype=np.int32)
    test_np = rng.choice(15, size=5, replace=False).astype(np.int32)

    elements_wp = wp.array(elements_np, dtype=wp.int32, device=device)
    test_wp = wp.array(test_np, dtype=wp.int32, device=device)
    mask_wp = od.array.isin(elements_wp, test_wp)
    mask_np = np.isin(elements_np, test_np)
    assert mask_np.any()
    assert not mask_np.all()
    assert mask_wp.shape == shape
    assert np.array_equal(mask_wp.numpy(), mask_np)


_ISIN_DTYPES = [
    (wp.int8, np.int8),
    (wp.uint8, np.uint8),
    (wp.int16, np.int16),
    (wp.uint16, np.uint16),
    (wp.int32, np.int32),
    (wp.uint32, np.uint32),
    (wp.int64, np.int64),
    (wp.uint64, np.uint64),
]


@pytest.mark.parametrize("branch", ["table", "sorted"])
@pytest.mark.parametrize(
    ("dtype_wp", "dtype_np"), _ISIN_DTYPES, ids=lambda d: getattr(d, "__name__", "")
)
def test_isin_integer_dtypes(device: str, dtype_wp: type, dtype_np: type, branch: str) -> None:
    """
    Class A against [`numpy.isin`][]: every Warp integer dtype, on both strategies.

    ``table`` draws values from ``[-60, 60]`` (clipped to the dtype), so the membership-table
    branch runs, sub-32-bit dtypes widened; ``sorted`` spans up to ``2**40``, which dwarfs the test
    set and takes the sort + binary-search branch. On a signed dtype the table branch holds a
    negative element that is a member: the table is anchored at the global minimum, and anchored
    at zero ``mark_membership_mask`` dropped a negative test value as out of range -- a silent
    wrong answer.
    """
    if branch == "table":
        info = np.iinfo(dtype_np)
        low, high = max(int(info.min), -60), min(int(info.max), 60)
        rng = np.random.default_rng(19)
        elements_np = rng.integers(low, high + 1, size=97).astype(dtype_np)
        test_np = rng.integers(low, high + 1, size=11).astype(dtype_np)
    else:
        span = min(int(np.iinfo(dtype_np).max), 2**40)
        test_np = np.array([0, span // 3, span // 2, span], dtype=dtype_np)
        elements_np = np.array([0, 1, span // 2, span], dtype=dtype_np)

    expected_np = np.isin(elements_np, test_np)
    if branch == "table" and np.iinfo(dtype_np).min < 0:
        assert expected_np[elements_np < 0].any()  # non-vacuity: a negative member
    elements_wp = wp.array(elements_np, dtype=dtype_wp, device=device)
    test_wp = wp.array(test_np, dtype=dtype_wp, device=device)
    assert np.array_equal(od.array.isin(elements_wp, test_wp).numpy(), expected_np)


@pytest.mark.parity("flatnonzero", "numpy")
def test_isin_single_test_value_on_the_sorted_branch(device: str) -> None:
    """
    Class A: ``np.isin`` with one test value whose span forbids the membership table.

    A value range of two billion sends ``isin`` to the binary-search branch, and a one-element
    test set is already sorted, so it is searched as given; both answers occur in the input.
    """
    elements_np = np.array([7, 2_000_000_000, -5, 7, 0], dtype=np.int32)
    test_np = np.array([2_000_000_000], dtype=np.int32)
    mask_wp = od.array.isin(
        wp.array(elements_np, dtype=wp.int32, device=device),
        wp.array(test_np, dtype=wp.int32, device=device),
    )
    mask_np = np.isin(elements_np, test_np)
    assert mask_np.any()
    assert not mask_np.all()
    assert np.array_equal(mask_wp.numpy(), mask_np)


@pytest.mark.parametrize(
    ("dtype_wp", "dtype_np"),
    [(wp.int32, np.int32), (wp.int8, np.int8), (wp.float32, np.float32)],
    ids=["int32", "int8", "float32"],
)
def test_flatnonzero_nonboolean(device: str, dtype_wp: type, dtype_np: type) -> None:
    """
    Any non-zero value selects its index, matching ``numpy.flatnonzero``.

    Values above one and negative values both count -- the flag pass must map to 0/1 rather than
    cast, or the prefix sum would total the values instead of counting them.
    """
    values_np = np.array([0, 3, 0, -2, 1, 0, 7, -1], dtype=dtype_np)
    values_wp = wp.array(values_np, dtype=dtype_wp, device=device)
    indices_wp = od.array.flatnonzero(values_wp)
    assert np.array_equal(indices_wp.numpy(), np.flatnonzero(values_np).astype(np.int32))


@pytest.mark.parametrize("first", [False, True])
def test_flatnonzero_matches_numpy_across_scan_blocks(device: str, first: bool) -> None:
    """
    Class A: ``flatnonzero`` equals ``numpy.flatnonzero`` on a mask wide enough to scan in blocks.

    The flags are scanned in place and each selection is recovered as a step between neighbouring
    scan values, so the two things this pins are the in-place scan across many CUDA scan tiles and
    the first element, which has no left neighbour -- hence both values of ``mask[0]``. The
    mask-to-ranks form shares the in-place scan and is checked against the same mask.
    """
    rng = np.random.default_rng(29)
    mask_np = rng.random(1_000_003) < 0.4
    mask_np[0] = first
    mask_wp = wp.array(mask_np, dtype=wp.bool, device=device)
    assert np.array_equal(od.array.flatnonzero(mask_wp).numpy(), np.flatnonzero(mask_np))
    ranks_wp, count = od.array.mask_to_compact_ranks(mask_wp)
    assert count == int(mask_np.sum())
    assert np.array_equal(ranks_wp.numpy(), np.cumsum(mask_np) - mask_np)


@pytest.mark.parametrize("density", [0.4, 0.05], ids=["by-position", "by-rank"])
def test_flatnonzero_bits_matches_numpy(
    device: str, density: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A: a large mask's ballot-bit compaction equals ``numpy.flatnonzero``.

    The CUDA bitmask paths are forced on (below its size gate) over ``2**20 + 3`` entries, so the
    last word is partial, and the two densities take its compaction a thread a position and a
    thread a set bit (``_launch.set_bit_launch``). The CPU device keeps the flags either way.
    """
    monkeypatch.setattr(od.array, "_FLATNONZERO_BITS_FROM", 0)
    rng = np.random.default_rng(37)
    mask_np = rng.random((1 << 20) + 3) < density
    mask_np[-1] = True
    mask_wp = wp.array(mask_np, dtype=wp.bool, device=device)
    assert np.array_equal(od.array.flatnonzero(mask_wp).numpy(), np.flatnonzero(mask_np))
    empty_wp = wp.zeros(mask_np.size, dtype=wp.bool, device=device)
    assert od.array.flatnonzero(empty_wp).size == 0


def test_flatnonzero_indices_to_mask_round_trip(device: str) -> None:
    """
    The two are inverses: each recovers the other's input.

    ``flatnonzero`` returns ascending unique indices, so the mask direction round-trips exactly
    while the index direction round-trips up to ``numpy.unique`` (duplicate indices mark the same
    slot once).
    """
    n = 257
    rng = np.random.default_rng(23)
    mask_np = rng.random(n) < 0.3
    mask_wp = wp.array(mask_np, dtype=wp.bool, device=device)
    assert np.array_equal(
        od.array.indices_to_mask(od.array.flatnonzero(mask_wp), n).numpy(), mask_np
    )

    indices_np = rng.choice(n, size=n // 4, replace=True).astype(np.int32)
    indices_wp = wp.array(indices_np, dtype=wp.int32, device=device)
    assert np.array_equal(
        od.array.flatnonzero(od.array.indices_to_mask(indices_wp, n)).numpy(), np.unique(indices_np)
    )


@pytest.mark.parity("flatnonzero_in_place", "numpy")
@pytest.mark.parity("compress_in_place", "numpy")
@pytest.mark.parametrize("density", [0.0, 0.4, 1.0], ids=["none", "some", "all"])
def test_flatnonzero_and_compress_in_place(device: str, density: float) -> None:
    """
    Class A: the in-place forms equal ``numpy.flatnonzero`` / ``numpy.compress``, leaving the scan.

    ``flatnonzero_in_place`` is the buffer form behind ``parametrization.face_flipped_indices``
    and ``selection.face_indices_from_vertex_indices``; ``compress_in_place`` the value form behind
    ``boundary``'s boundary-vertex positions and ``points.convex_subset``. Each overwrites its flags
    with their inclusive scan. The densities reach the empty result, the general case and a full
    one, and the length crosses several CUDA scan tiles.
    """
    rng = np.random.default_rng(31)
    flags_np = (rng.random(100_003) < density).astype(np.int32)
    values_np = rng.standard_normal((flags_np.size, 3)).astype(np.float32)
    flags_wp = wp.array(flags_np, dtype=wp.int32, device=device)
    assert np.array_equal(od.array.flatnonzero_in_place(flags_wp).numpy(), np.flatnonzero(flags_np))
    assert np.array_equal(flags_wp.numpy(), np.cumsum(flags_np))
    assert od.array.flatnonzero_in_place(warp_empty(0, wp.int32, device)).size == 0
    flags_wp = wp.array(flags_np, dtype=wp.int32, device=device)
    values_wp = wp.array(values_np, dtype=wp.vec3, device=device)
    compressed_np = np.compress(flags_np.astype(bool), values_np, axis=0)
    assert np.array_equal(od.array.compress_in_place(flags_wp, values_wp).numpy(), compressed_np)
    assert np.array_equal(flags_wp.numpy(), np.cumsum(flags_np))


@pytest.mark.parity("mask_to_compact_ranks", "numpy")
@pytest.mark.parametrize("invert", [False, True])
def test_mask_to_compact_ranks_is_the_exclusive_scan_of_the_mask(device: str, invert: bool) -> None:
    """
    Class A: the map is ``cumsum(mask) - mask`` and the count is the mask's population.

    It is the scatter-side counterpart of
    [`test_flatnonzero_matches_numpy_across_scan_blocks`] -- ``flatnonzero`` says *which* elements
    are selected and this says *where each one lands* -- so the round trip between them is asserted
    too: indexing the map by the selected positions has to give ``0 .. count - 1``.
    """
    mask_np = np.array([True, False, True, True, False, False, True], dtype=bool)
    mask_wp = wp.array(mask_np, dtype=wp.bool, device=device)
    selected_np = ~mask_np if invert else mask_np

    index_map_wp, count = od.array.mask_to_compact_ranks(mask_wp, invert=invert)

    assert count == int(selected_np.sum())
    assert np.array_equal(index_map_wp.numpy(), np.cumsum(selected_np) - selected_np)
    positions_np = np.flatnonzero(selected_np)
    assert np.array_equal(index_map_wp.numpy()[positions_np], np.arange(count, dtype=np.int32))


@pytest.mark.parity("bit_ranks", "numpy")
@pytest.mark.parametrize("n_words", [0, 1, 7, 5000])
def test_bit_ranks_is_the_scan_of_the_word_populations(device: str, n_words: int) -> None:
    """
    Class A against NumPy: each rank is the running count of the words' set bits.

    The bit rank and the ``k``-th set bit the kernels read off the table are pinned too, against
    the flags unpacked by NumPy, at every set bit, so a table one word off fails. ``5000`` words
    take the scan past one block.
    """
    rng = np.random.default_rng(n_words)
    words_np = rng.integers(0, 2**32, n_words, dtype=np.uint64).astype(np.uint32)
    words_np[rng.random(n_words) < 0.3] = 0
    words_wp = wp.array(words_np, dtype=wp.uint32, device=device)

    ranks_wp = od.array.bit_ranks(words_wp)

    flags_np = np.unpackbits(words_np.view(np.uint8), bitorder="little").astype(np.int64)
    populations_np = flags_np.reshape(-1, 32).sum(axis=1) if n_words else np.zeros(0)
    assert np.array_equal(ranks_wp.numpy(), np.cumsum(populations_np).astype(np.int32))
    if n_words:
        assert np.ptp(ranks_wp.numpy()) > 0 or n_words == 1
    # Into a caller's buffer: the same ranks, written in place; a buffer of another size refused.
    out_wp = warp_empty(n_words, wp.int32, device)
    assert od.array.bit_ranks(words_wp, out=out_wp) is out_wp
    assert np.array_equal(out_wp.numpy(), ranks_wp.numpy())
    with pytest.raises(ValueError, match="one per word"):
        od.array.bit_ranks(words_wp, out=warp_empty(n_words + 1, wp.int32, device))


@pytest.mark.parity("counts_to_offsets", "numpy")
@pytest.mark.parametrize("head_only", [False, True], ids=["zeroed", "head-zeroed"])
def test_counts_to_offsets(device: str, head_only: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Class A: the total-terminated exclusive prefix sum is ``numpy.cumsum`` behind a zero.

    Both buffer forms: wholly zeroed, and (forced below its size gates) only its leading slot.
    """
    gate = 0 if head_only else 1 << 62
    monkeypatch.setattr(od.array, "_HEAD_ZERO_FROM_CUDA", gate)
    monkeypatch.setattr(od.array, "_HEAD_ZERO_FROM_CPU", gate)
    rng = np.random.default_rng(41)
    counts_np = rng.integers(0, 7, size=100_003).astype(np.int32)
    counts_wp = wp.array(counts_np, dtype=wp.int32, device=device)
    offsets_wp, total = od.array.counts_to_offsets(counts_wp)

    assert total == int(counts_np.sum())
    assert np.array_equal(
        offsets_wp.numpy(), np.concatenate([[0], np.cumsum(counts_np)]).astype(np.int32)
    )


def test_remap_indices_passes_negative_sentinels_through(device: str) -> None:
    """
    ``-1`` entries survive the remap unchanged; everything else reads the table.

    This is the behavior that separates ``remap_indices`` from a plain ``gather`` — a gather
    would read out of bounds on the sentinel — and what ``repair``'s sentinel-preserving face
    remaps rely on.
    """
    indices_wp = wp.array(
        np.array([2, -1, 0, 1, -1], dtype=np.int32), dtype=wp.int32, device=device
    )
    remap_wp = wp.array(np.array([10, 11, 12], dtype=np.int32), dtype=wp.int32, device=device)
    remapped_wp = od.array.remap_indices(indices_wp, remap_wp)
    assert np.array_equal(remapped_wp.numpy(), np.array([12, -1, 10, 11, -1], dtype=np.int32))


@pytest.mark.parity("gather", "numpy")
@pytest.mark.parametrize("layout", ["1d", "2d_rows", "vec3", "float64", "int8"])
def test_gather(device: str, layout: str) -> None:
    """
    Class A: the same values ``src[indices]`` returns, which is NumPy's whole answer here.

    Scalars, rows of a rank-2 table (the result keeps the trailing dimension), ``wp.vec3``
    elements, two-word ``float64`` scalars and sub-word ``int8`` ones (copied out of the indexed
    view rather than as words), with repeated indices drawn at random.
    """
    rng = np.random.default_rng(5)
    if layout == "1d":
        source_np = rng.integers(0, 1000, size=32, dtype=np.int32)
        source_wp = wp.array(source_np, dtype=wp.int32, device=device)
    elif layout == "2d_rows":
        source_np = rng.integers(0, 1000, size=(20, 2), dtype=np.int32)
        source_wp = wp.array(source_np, dtype=wp.int32, device=device)
    elif layout == "float64":
        source_np = rng.standard_normal(24)
        source_wp = wp.array(source_np, dtype=wp.float64, device=device)
    elif layout == "int8":
        source_np = rng.integers(-100, 100, size=24, dtype=np.int8)
        source_wp = wp.array(source_np, dtype=wp.int8, device=device)
    else:
        source_np = rng.standard_normal((16, 3)).astype(np.float32)
        source_wp = points_to_warp(source_np, device)
    indices_np = rng.integers(0, source_np.shape[0], size=7, dtype=np.int32)
    indices_wp = wp.array(indices_np, dtype=wp.int32, device=device)

    gathered_wp = od.array.gather(source_wp, indices_wp)

    assert gathered_wp.numpy().shape == source_np[indices_np].shape
    assert np.array_equal(gathered_wp.numpy(), source_np[indices_np])


def test_gather_into_out(device: str) -> None:
    """
    Class A: ``out=`` receives ``src[indices]`` and is returned; a misshapen ``out`` raises.

    ``intersection``'s loop points gather into a view of the buffer the host reads back in one copy.
    """
    rng = np.random.default_rng(6)
    source_np = rng.standard_normal((16, 3)).astype(np.float32)
    indices_np = rng.integers(0, 16, size=9, dtype=np.int32)
    source_wp = points_to_warp(source_np, device)
    indices_wp = wp.array(indices_np, dtype=wp.int32, device=device)
    out_wp = wp.zeros(9, dtype=wp.vec3, device=device)
    assert od.array.gather(source_wp, indices_wp, out=out_wp) is out_wp
    assert np.array_equal(out_wp.numpy(), source_np[indices_np])
    with pytest.raises(ValueError, match="out must be"):
        od.array.gather(source_wp, indices_wp, out=wp.zeros(8, dtype=wp.vec3, device=device))


bitcast_test_data = (
    wp.array([-128, -127, -1, 0, 1, 127], dtype=wp.int8),
    wp.array([255, 0, 254, 1], dtype=wp.uint8),
    wp.array([-32768, -32767, 10, 0, -1, 32767, 32765], dtype=wp.int16),
    wp.array([65535, 32, 65534, 0, 1], dtype=wp.uint16),
    wp.array([-2147483648, -2147483647, 10, 0, -1, 2147483647, 2147483645], dtype=wp.int32),
    wp.array([4294967295, 32, 4294967294, 0, 1], dtype=wp.uint32),
    wp.array(
        [
            -9223372036854775808,
            -9223372036854775807,
            10,
            0,
            -1,
            9223372036854775806,
            9223372036854775807,
        ],
        dtype=wp.int64,
    ),
    wp.array([18446744073709551615, 65535, 18446744073709551614, 131070, 1], dtype=wp.uint64),
    wp.array(
        np.asarray(
            [
                0x0000,  # +0
                0x8000,  # -0
                0x7F80,  # +inf
                0xFF80,  # -inf
                0x7FFF,  # quiet NaN (preserved through float32 widen/narrow on CUDA)
                0x7F7F,  # largest finite
                0xFF7F,  # smallest (most negative) finite
                0x0080,  # smallest subnormal
                0x8100,  # negative subnormal
            ],
            dtype=np.uint16,
        ),
        dtype=wp.bfloat16,
    ),
    wp.array(
        [
            np.finfo(np.float16).min,
            np.finfo(np.float16).max,
            -np.finfo(np.float16).max,
            np.finfo(np.float16).smallest_subnormal,
            -np.finfo(np.float16).smallest_subnormal,
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=wp.float16,
    ),
    wp.array(
        [
            np.finfo(np.float32).min,
            np.finfo(np.float32).max,
            -np.finfo(np.float32).max,
            np.finfo(np.float32).smallest_subnormal,
            -np.finfo(np.float32).smallest_subnormal,
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=wp.float32,
    ),
    wp.array(
        [
            np.finfo(np.float64).min,
            np.finfo(np.float64).max,
            -np.finfo(np.float64).max,
            np.finfo(np.float64).smallest_subnormal,
            -np.finfo(np.float64).smallest_subnormal,
            0.0,
            -0.0,
            np.inf,
            -np.inf,
            np.nan,
        ],
        dtype=wp.float64,
    ),
)


@pytest.mark.parity("astype", "numpy")
def test_astype_matches_numpy(device: str) -> None:
    """
    Class A: ``astype`` equals ``numpy.ndarray.astype`` for every conversion the package uses.

    Covers the rank-2 case as well, because the helper allocates from ``values.shape`` rather than
    from ``shape[0]`` -- a rank-1-only implementation would silently truncate a table.
    """
    rng = np.random.default_rng(3)
    values_np = (rng.standard_normal(64) * 100.0).astype(np.float32)
    values_wp = wp.array(values_np, dtype=wp.float32, device=device)
    assert np.array_equal(od.array.astype(values_wp, wp.int32).numpy(), values_np.astype(np.int32))
    assert np.allclose(od.array.astype(values_wp, wp.float64).numpy(), values_np.astype(np.float64))

    flags_np = rng.integers(0, 2, 64).astype(np.int32)
    flags_wp = wp.array(flags_np, dtype=wp.int32, device=device)
    assert np.array_equal(od.array.astype(flags_wp, wp.bool).numpy(), flags_np.astype(bool))
    bool_wp = wp.array(flags_np.astype(bool), dtype=wp.bool, device=device)
    assert np.array_equal(od.array.astype(bool_wp, wp.int32).numpy(), flags_np)

    counts_wp = wp.array(flags_np * 7, dtype=wp.int32, device=device)
    assert np.array_equal(
        od.array.astype(counts_wp, wp.float32).numpy(), (flags_np * 7).astype(np.float32)
    )

    rows_np = rng.integers(0, 50, (16, 3)).astype(np.int32)
    rows_wp = wp.array(rows_np, dtype=wp.int32, device=device)
    rows_out = od.array.astype(rows_wp, wp.float32)
    assert rows_out.shape == (16, 3)
    assert np.allclose(rows_out.numpy(), rows_np.astype(np.float32))


def test_astype_uses_the_input_device(device: str) -> None:
    """
    The output lands on ``values``' device, not Warp's current one.

    Needs two devices to say anything, so it skips without CUDA: the site this replaced in
    ``array.index_sparse`` allocated with no ``device=`` at all and was correct only because the
    current device happened to match.
    """
    if not wp.get_device(device).is_cuda:
        pytest.skip("needs a second device to distinguish 'input' from 'current'")
    values_wp = wp.array(np.arange(8, dtype=np.float32), dtype=wp.float32, device=device)
    with wp.ScopedDevice("cpu"):
        out = od.array.astype(values_wp, wp.int32)
    assert str(out.device) == str(values_wp.device)


# Conversions outside ``kernels/array.ASTYPE``: each is built on demand in a module of its own.
_OFF_TABLE_CASTS = [
    (np.int8, wp.int8, wp.int32),
    (np.uint16, wp.uint16, wp.uint32),
    (np.float16, wp.float16, wp.float32),
    (np.float64, wp.float64, wp.float32),
    (np.float32, wp.float32, wp.int8),
]


@pytest.mark.parity("copyto", "numpy")
@pytest.mark.parametrize(
    ("dtype_np", "source", "target"),
    _OFF_TABLE_CASTS,
    ids=[f"{s.__name__}-{t.__name__}" for _, s, t in _OFF_TABLE_CASTS],
)
def test_copyto_matches_numpy_into_a_slice(
    device: str, dtype_np: type, source: type, target: type, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Class A: ``copyto`` converts as ``numpy.ndarray.astype`` does, writing only the given view.

    The pairs are outside ``ASTYPE``, so each takes ``cast_kernel``'s on-demand path, and
    ``wp.utils.array_cast`` is patched to raise: launching its generic kernel at a new pair is what
    rebuilt Warp's whole utility module, so no conversion may reach it. The kernel's module must be
    its own, not ``kernels/array``, or building it would rebuild that module instead.
    """
    from ordito.kernels import array as kernel_array

    def _forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("copyto reached wp.utils.array_cast")

    monkeypatch.setattr(wp.utils, "array_cast", _forbidden)
    rng = np.random.default_rng(5)
    values_np = (rng.standard_normal(40) * 50.0).astype(dtype_np)
    values_wp = wp.array(values_np, dtype=source, device=device)
    parent_wp = wp.full(48, 7, dtype=target, device=device)

    od.array.copyto(odt.as_dense(parent_wp[4:44]), values_wp)

    expected_np = np.full(48, 7, dtype=wp.dtype_to_numpy(target))
    expected_np[4:44] = values_np.astype(wp.dtype_to_numpy(target))
    assert np.array_equal(parent_wp.numpy(), expected_np)
    assert np.array_equal(
        od.array.astype(values_wp, target).numpy(), values_np.astype(wp.dtype_to_numpy(target))
    )
    module = kernel_array.cast_kernel(source, target).module
    assert module is not kernel_array.ASTYPE[wp.int32, wp.float32].module


def test_copyto_with_a_matching_dtype_is_a_copy(device: str) -> None:
    """Class A: a same-dtype ``copyto`` is ``numpy.copyto``, at rank 1 and rank 2."""
    rng = np.random.default_rng(6)
    table_np = rng.integers(0, 100, (5, 3)).astype(np.int32)
    table_wp = wp.array(table_np, dtype=wp.int32, device=device)
    out_wp = wp.zeros((5, 3), dtype=wp.int32, device=device)
    od.array.copyto(out_wp, table_wp)
    assert np.array_equal(out_wp.numpy(), table_np)
    assert np.allclose(od.array.astype(table_wp, wp.float64).numpy(), table_np.astype(np.float64))


@pytest.mark.parametrize(
    "data", bitcast_test_data, ids=[a.dtype.__name__ for a in bitcast_test_data]
)
def test_bitcast_round_trips_and_honours_an_explicit_zero_count(
    device: str, data: wp.array[wp.Scalar]
):
    """
    Not a library comparison: ``bitcast_from_int`` inverts ``bitcast_to_int``, and ``count=0``.

    The round trip is bit for bit, NaN, infinities, signed zeros and subnormals included. And
    ``count=0`` is a length, not an omitted argument: both functions resolved the argument with
    ``count = count or n``, so a caller asking for an empty result got the whole buffer -- ``n``
    elements of *stale* bits, since the tail past ``copy_count`` is deliberately left uninitialized
    for radix-sort scratch. The signature already spelled the distinction as ``int | None``; only
    the resolution lost it.

    Parametrized over every width, because the two functions branch on the input's width and the
    zero path has to hold on every branch. ``count=1`` is the control: it separates "honours a
    zero" from "returns empty for any small count".
    """
    data_wp = cast("wp.array[wp.Scalar]", data.to(device))
    as_int = od.array.bitcast_to_int(data_wp)
    recovered = od.array.bitcast_from_int(as_int, data.dtype)
    assert np.array_equal(data.numpy(), recovered.numpy(), equal_nan=True)

    assert od.array.bitcast_to_int(data_wp, count=0).shape == (0,)
    assert od.array.bitcast_from_int(as_int, data.dtype, count=0).shape == (0,)
    assert od.array.bitcast_to_int(data_wp, count=1).shape == (1,)
    assert od.array.bitcast_from_int(as_int, data.dtype, count=1).shape == (1,)


def test_trim_to_count_keeps_the_written_prefix_of_every_buffer(device: str) -> None:
    """
    Class A: the atomic-append pattern this finalizes, checked across dtype and rank together.

    Both buffers are indexed by the same counter, so the contract is that they come back the *same*
    length -- trimming them in separate calls is what this function exists to prevent. Trailing
    dimensions are preserved, which is why a ``wp.vec3`` buffer and an ``int32`` table are in the
    call; a strided column view is copied element by element, not as the table's leading bytes.
    """
    n_written = 3
    counter_wp = wp.array([n_written], dtype=wp.int32, device=device)
    scalars_np = np.arange(10, dtype=np.int32)
    vectors_np = np.arange(30, dtype=np.float32).reshape(10, 3)

    rows_np = np.arange(40, dtype=np.int32).reshape(10, 4)
    rows_wp = wp.array(rows_np, dtype=wp.int32, device=device)

    n_out, (scalars_wp, vectors_wp, table_wp, column_wp) = od.array.trim_to_count(
        counter_wp,
        wp.array(scalars_np, dtype=wp.int32, device=device),
        points_to_warp(vectors_np, device),
        rows_wp,
        cast("wp.array[Any]", rows_wp[:, 1]),
    )

    assert n_out == n_written
    assert np.array_equal(scalars_wp.numpy(), scalars_np[:n_written])
    assert np.array_equal(vectors_wp.numpy(), vectors_np[:n_written])
    # A rank-2 table keeps its rows; a strided column view keeps its own elements.
    assert np.array_equal(table_wp.numpy(), rows_np[:n_written])
    assert np.array_equal(column_wp.numpy(), rows_np[:n_written, 1])
    # A fresh allocation, not a view: writing the source tail must not reach the trimmed copy.
    assert scalars_wp.ptr != counter_wp.ptr


def test_isin_max_index_matches_the_inferred_span(device: str) -> None:
    """
    Ordito against ordito: the supplied bound reaches the answer the two reductions infer.

    ``max_index`` skips the ``minmax`` pair that would otherwise select the strategy and anchor the
    table, so the inferred path is the oracle for the supplied one -- and [`numpy.isin`][] is the
    oracle for the inferred path in the tests above it.

    The last case is the one that matters: values **at or above** the bound. They are outside what
    the keyword promises, so the answer is documented as wrong rather than raised -- but the
    element-side lookup range-guards its slot, so it must be wrong by reading ``False`` and not by
    reading past the end of the table. Without the guard this case is an out-of-bounds gather,
    which on the CPU device is host-heap corruption rather than a failure
    anything here could catch.
    """
    rng = np.random.default_rng(11)
    elements_np = rng.integers(0, 64, size=500).astype(np.int32)
    test_np = rng.integers(0, 64, size=40).astype(np.int32)
    elements_wp = wp.array(elements_np, dtype=wp.int32, device=device)
    test_wp = wp.array(test_np, dtype=wp.int32, device=device)

    inferred_np = od.array.isin(elements_wp, test_wp).numpy()
    assert inferred_np.any()
    assert not inferred_np.all()
    assert np.array_equal(od.array.isin(elements_wp, test_wp, max_index=64).numpy(), inferred_np)

    # Rank-2 input, so the reshape path is covered by the supplied branch too.
    rows_wp = wp.array(elements_np.reshape(-1, 5), dtype=wp.int32, device=device)
    assert np.array_equal(
        od.array.isin(rows_wp, test_wp, max_index=64).numpy(), inferred_np.reshape(-1, 5)
    )

    # A bound the values exceed: everything at or above it reads absent, nothing reads out of range.
    truncated_np = od.array.isin(elements_wp, test_wp, max_index=32).numpy()
    assert np.array_equal(truncated_np, inferred_np & (elements_np < 32))
    assert truncated_np.any()

    with pytest.raises(ValueError, match="max_index must be positive"):
        od.array.isin(elements_wp, test_wp, max_index=0)


@pytest.mark.parametrize("wide_side", ["elements", "test_elements"])
def test_isin_max_index_rejects_a_value_that_would_wrap_int32(device: str, wide_side: str) -> None:
    """
    Class A against [`numpy.isin`][]: a 64-bit value far above ``max_index`` reads absent.

    The test above this one bounds ``int32`` values, where the offending value is representable as
    a slot however far outside the table it lies -- so it is the case that *cannot* fail, and it
    was the only one covered. What makes the bound load-bearing is a value whose distance from the
    table anchor does not fit in the ``int32`` slot type: ``2**32 + 5`` is congruent to ``5``, so a
    lookup that narrows before it range-tests places it at slot 5 and reports the membership of a
    value the array does not contain.

    Both sides are parametrized because the shift runs twice with the same helper -- once over
    ``test_elements`` to fill the table and once over ``elements`` to read it -- and each direction
    fabricates a different wrong answer: a wide *element* borrows the flag of its congruent value,
    a wide *test value* plants a flag for a value nobody asked about.

    The inferred path is the control. It never reaches this: it anchors the table at the true
    minimum and only takes the table strategy when the span is small, which is the precondition
    ``max_index`` exists to skip.
    """
    near_np = np.array([5, 7], dtype=np.int64)
    wide_np = np.array([2**32 + 5, 7], dtype=np.int64)
    elements_np, test_np = (wide_np, near_np) if wide_side == "elements" else (near_np, wide_np)
    elements_wp = wp.array(elements_np, dtype=wp.int64, device=device)
    test_wp = wp.array(test_np, dtype=wp.int64, device=device)

    expected_np = np.isin(elements_np, test_np)
    assert not expected_np.all()  # The comparison is not vacuous: exactly one element matches.
    assert np.array_equal(od.array.isin(elements_wp, test_wp, max_index=100).numpy(), expected_np)
    assert np.array_equal(od.array.isin(elements_wp, test_wp).numpy(), expected_np)


@pytest.mark.parity("index_bound", "trimesh")
def test_index_bound_matches_the_index_maximum(
    sphere_irregular: tuple[tm.Trimesh, wp.Mesh],
) -> None:
    """
    Class A: the count inferred from the face buffer, against the numpy formula.

    ``Trimesh`` has no uncached equivalent -- its vertex count comes from the array it was built
    with -- so the benchmark's "trimesh" row is the stand-in formula ``int(faces.max()) + 1``, and
    that is the reference here. The value is checked against the fixture's actual vertex count too,
    which is the part that would catch an off-by-one that the formula shares.
    """
    mesh_tm, mesh_wp = sphere_irregular
    faces_np = mesh_tm.faces

    assert od.array.index_bound(mesh_wp.indices) == int(faces_np.max()) + 1
    assert od.array.index_bound(mesh_wp.indices) == len(mesh_tm.vertices)


def test_index_bound_can_check_non_negativity_in_the_same_reduction(device: str) -> None:
    """
    Ordito against ordito: ``require_non_negative`` adds a guard, not a different bound.

    Not a library comparison: numpy's ``arr.max() + 1`` is the oracle for the bound itself and is
    checked by ``test_index_bound_matches_the_index_maximum``. What this pins is the pairing the
    hashing callers rely on -- taking the bound and the negative check out of one reduction, so
    they can hand ``grouping.hash_indices_rows`` ``validate=False`` without losing the half of its
    check that a bound derived from the same array cannot provide.
    """
    indices_np = np.array([[0, 4], [2, 7], [7, 3]], dtype=np.int32)
    indices_wp = wp.array(indices_np, dtype=wp.int32, device=device)

    assert od.array.index_bound(indices_wp) == 8
    assert od.array.index_bound(indices_wp, require_non_negative=True) == 8

    negative_wp = wp.array(
        np.array([[0, 4], [-2, 7], [7, 3]], dtype=np.int32), dtype=wp.int32, device=device
    )
    # The plain form is a max and cannot see it; the guarded form is the only one that raises.
    assert od.array.index_bound(negative_wp) == 8
    with pytest.raises(ValueError, match="non-negative"):
        _ = od.array.index_bound(negative_wp, require_non_negative=True)
    # Every index negative: the bound is still the maximum plus one, here below zero's.
    all_negative_wp = wp.array(
        np.array([-5, -2, -3], dtype=np.int32), dtype=wp.int32, device=device
    )
    assert od.array.index_bound(all_negative_wp) == -2 + 1

    # An empty buffer has no indices to be out of range, and both forms agree on that.
    empty_wp = warp_empty((0, 2), wp.int32, device)
    assert od.array.index_bound(empty_wp) == 0
    assert od.array.index_bound(empty_wp, require_non_negative=True) == 0


def test_read_scalar_returns_a_detached_row_for_a_vector_dtype(device: str) -> None:
    """
    Ordito against ordito: two reads of one vector array must not alias each other.

    Not a library comparison: ``_common.read_scalar`` is a private readback helper with no
    counterpart in any reference. The invariant is that the value survives the *next* read, which
    is what a shared per-dtype scratch buffer threatens: ``.numpy()`` on a ``wp.array[wp.vec3]``
    yields a view, so without a copy the first read would take the second's value. That defect is
    silent -- every scalar dtype is unaffected, because ``numpy`` hands those back as scalars --
    and it was found by ``creation.sweep_polygon``, which reads a path's two endpoints back to back
    and decided every open path was closed.
    """
    path_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [9.0, 8.0, 7.0]], dtype=np.float32),
        dtype=wp.vec3,
        device=device,
    )

    first = _common.read_scalar(path_wp, 0)
    last = _common.read_scalar(path_wp, 2)

    assert np.array_equal(first, np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert np.array_equal(last, np.array([9.0, 8.0, 7.0], dtype=np.float32))
    # The scalar path is the one that never needed the copy; assert it still reads correctly.
    counts_wp = wp.array(np.array([4, 5, 6], dtype=np.int32), dtype=wp.int32, device=device)
    assert int(_common.read_scalar(counts_wp, 0)) == 4
    assert int(_common.read_scalar(counts_wp)) == 6


def test_search_order_orders_only_scrambled_queries(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: ``_common.search_order`` orders scrambled queries and leaves a walk be.

    Not a library comparison: the order is a private launch schedule with no counterpart in any
    reference (the searches taking it are compared with their references in both orders, in
    ``test_neighbors`` and ``test_proximity``). A helix sampled along its length is the coherent
    input, a permutation of it the scrambled one; the gates are lowered to reach them at this
    size. The scrambled order must come back as a permutation whose consecutive points are near
    neighbours again, the coherent one as ``None``; past the CUDA gate every order is taken, and on
    the CPU none is, whatever the size. ``bounds_and_search_order`` must choose as ``search_order``
    does, order as closely and read the box ``bounds.aabb`` reads, and both must take a caller's
    gates.
    """
    t_np = np.linspace(0.0, 40.0 * np.pi, 4096)
    helix_np = np.stack([np.cos(t_np), np.sin(t_np), 0.05 * t_np], axis=1).astype(np.float32)
    scrambled_np = helix_np[np.random.default_rng(5).permutation(len(helix_np))]

    def mean_step(points_np: np.ndarray) -> float:
        return float(np.linalg.norm(np.diff(points_np, axis=0), axis=1).mean())

    helix_wp = wp.array(helix_np, dtype=wp.vec3, device=device)
    scrambled_wp = wp.array(scrambled_np, dtype=wp.vec3, device=device)
    assert _common.search_order(scrambled_wp) is None  # below the size gate

    monkeypatch.setattr(_common, "SEARCH_ORDER_MIN_QUERIES", 0)
    assert _common.search_order(helix_wp) is None
    order_wp = _common.search_order(scrambled_wp)
    assert order_wp is not None
    order_np = order_wp.numpy()
    assert np.array_equal(np.sort(order_np), np.arange(len(helix_np)))
    assert mean_step(scrambled_np[order_np]) < 0.1 * mean_step(scrambled_np)

    # The fold of the test into a box's readback chooses alike and reads the box ``aabb`` reads.
    for queries_wp, scattered in ((helix_wp, False), (scrambled_wp, True)):
        bounds, folded_wp = _common.bounds_and_search_order(helix_wp, queries_wp)
        assert bounds == od.bounds.aabb(helix_wp)
        assert (folded_wp is not None) == scattered
        if folded_wp is not None:
            # Its curve is placed by the cloud's quantiles, ``search_order``'s by its box.
            folded_np = folded_wp.numpy()
            assert np.array_equal(np.sort(folded_np), np.arange(len(helix_np)))
            assert mean_step(scrambled_np[folded_np]) < 0.1 * mean_step(scrambled_np)
    assert _common.bounds_and_search_order(helix_wp, scrambled_wp, min_queries=1 << 13)[1] is None

    monkeypatch.setattr(_common, "SEARCH_ORDER_ALWAYS_QUERIES_CUDA", 0)
    assert (_common.search_order(helix_wp) is not None) == wp.get_device(device).is_cuda
    assert _common.search_order(helix_wp, always_queries_cuda=1 << 13) is None


def _append_by_blocks(
    counts: wp.array[wp.int32], out_counter: wp.array[wp.int32], out_items: wp.array[wp.int32]
) -> None:
    # Each thread appends its index ``counts[i]`` times.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    slot = kernel_array.append_block_slots(out_counter, 1, counts[i])
    for k in range(counts[i]):  # pyright: ignore[reportArgumentType]
        out_items[slot + k] = i  # pyright: ignore[reportIndexIssue]


@pytest.mark.parametrize("n", [1, 31, 33, 256, 257, 1000, 4096])
@pytest.mark.parametrize("wanted", ["none", "mixed", "all"])
def test_append_block_slots_hands_out_each_slot_once(device: str, n: int, wanted: str) -> None:
    """
    Not a library comparison: a list appended to a block at a time holds every item, once a count.

    The widths leave the launch's last block, and that block's last warp, short, whose missing
    threads must not be waited for nor counted. Mutation probe: summing all eight warps' counts of
    a short block reads those a former block left and skips slots.
    """
    rng = np.random.default_rng(n)
    counts_np = {
        "none": np.zeros(n, np.int32),
        "mixed": rng.integers(0, 4, n, dtype=np.int32),
        "all": np.full(n, 3, np.int32),
    }[wanted]
    total = int(counts_np.sum())
    kernel = wp.kernel(_append_by_blocks, module="unique")
    counter = wp.zeros(2, dtype=wp.int32, device=device)
    items = wp.full(3 * n, -1, dtype=wp.int32, device=device)
    wp.launch(
        kernel,
        dim=n,
        inputs=[wp.array(counts_np, dtype=wp.int32, device=device)],
        outputs=[counter, items],
        device=device,
    )
    assert np.array_equal(counter.numpy(), [0, total])
    items_np = items.numpy()
    assert np.array_equal(np.sort(items_np[:total]), np.repeat(np.arange(n), counts_np))
    assert np.all(items_np[total:] == -1)
    # A thread's slots are consecutive.
    starts = np.flatnonzero(np.diff(items_np[:total], prepend=-1))
    assert len(starts) == np.count_nonzero(counts_np)


def test_cross_device_inputs_are_rejected() -> None:
    """
    Ordito against ordito: a mixed-device sequence or pair must be rejected, not silently migrated.

    Not a library comparison: no reference library shares Warp's device model. The failure this
    prevents is not a crash -- unlike ``combine.concatenate``, which launches a kernel and so
    segfaults on a mismatch, these two only copy, and ``wp.copy`` transfers across devices happily.
    Measured before the guard: ``concatenate([cpu, cuda])`` returned the right *values* on ``cpu``,
    silently choosing the answer's device from whichever segment happened to be first and, with it,
    the device of every launch built on the result downstream.

    Both entry points are covered because the guard lives in the private body they share, so a
    future caller that stopped delegating would keep passing a test that checked only one.
    """
    if not wp.is_cuda_available():
        pytest.skip("needs both devices to construct a mismatch")
    cpu_wp = wp.array(np.arange(3, dtype=np.int32), dtype=wp.int32, device="cpu")
    cuda_wp = wp.array(np.arange(3, dtype=np.int32), dtype=wp.int32, device="cuda:0")
    for pack in (od.array.concatenate, od.array.pack_1d_arrays):
        with pytest.raises(RuntimeError, match=r"'arrays\[0\]' is on .+ while 'arrays\[1\]' is on"):
            pack([cpu_wp, cuda_wp])
        pack([cpu_wp, cpu_wp])  # a same-device sequence still goes through
    # A public two-array function, standing in for every one wired to
    # ``_common.require_same_device`` (the helper itself is pinned below).
    with pytest.raises(RuntimeError, match="one device"):
        od.array.allclose(cpu_wp, cuda_wp)
    # A matrix and its values: ``bsr_with_values`` checks the values against the pattern's device.
    vertices_wp, faces_wp = od.creation.icosphere(subdivisions=1, device="cpu")
    laplacian_wp = od.laplacian.cotmatrix(vertices_wp, faces_wp, dtype=wp.float64)
    values_wp = wp.zeros(laplacian_wp.values.size, dtype=wp.float64, device="cuda:0")
    with pytest.raises(RuntimeError, match="one device"):
        od.array.bsr_with_values(laplacian_wp, values_wp)


def test_require_same_device_flags_a_mismatch_and_ignores_none(device: str) -> None:
    """
    Not a library comparison: ``_common.require_same_device`` has no reference-library equivalent.

    No other library shares Warp's launch-time device hazard, so there is nothing to compare its
    verdict against. Pins its three contracts directly instead: a ``None`` argument is skipped
    rather than compared, a ``list``/``tuple`` argument is unpacked element-wise with an
    ``f"{name}[{i}]"`` label, and same-device arguments are a silent no-op. A sequence of pairs
    (``combine.concatenate``'s meshes) is scanned flattened in one pass, so a mismatch in any
    position of any pair must still raise, and a ``None``, an empty pair or a bare array among
    the pairs must still fall back to the element-wise walk.
    """
    a_wp = wp.zeros(3, dtype=wp.float32, device=device)
    b_wp = wp.zeros(3, dtype=wp.float32, device=device)

    _common.require_same_device(a=a_wp, b=b_wp, unset=None)  # no raise
    _common.require_same_device(loops=[a_wp, b_wp, None])  # no raise
    _common.require_same_device(pairs=[(a_wp, b_wp), (b_wp, None), (), [a_wp]])  # no raise
    _common.require_same_device(pairs=[(None, a_wp), (b_wp, a_wp)])  # no raise
    _common.require_same_device(pairs=[(a_wp, b_wp), a_wp])  # no raise

    if not wp.is_cuda_available():
        pytest.skip("needs both devices to construct a mismatch")
    c_wp = wp.zeros(3, dtype=wp.float32, device="cuda:0" if device == "cpu" else "cpu")
    with pytest.raises(RuntimeError, match=r"'a' is on .+ while 'c' is on"):
        _common.require_same_device(a=a_wp, c=c_wp)
    with pytest.raises(RuntimeError, match=r"'loops\[0\]' is on .+ while 'loops\[1\]' is on"):
        _common.require_same_device(loops=[a_wp, c_wp])
    pair_mismatches = [
        [(a_wp, b_wp), (b_wp, c_wp)],
        [(a_wp, b_wp), (c_wp, b_wp)],
        [(a_wp, None), (b_wp, c_wp)],
        [(), (a_wp, b_wp), (b_wp, c_wp)],
        [(a_wp, b_wp), c_wp],
    ]
    for pairs in pair_mismatches:
        with pytest.raises(RuntimeError, match="one device"):
            _common.require_same_device(pairs=pairs)


_EMPTY_INPUT_CASES = [
    "concatenate",
    "split",
    "allclose",
    "sort_and_argsort",
    "isin_empty_test_set",
    "flatnonzero_no_selection",
    "mask_to_compact_ranks",
    "counts_to_offsets",
    "remap_indices",
    "indices_to_mask",
    "gather",
    "trim_to_count",
    "split_copy_all_empty_segments",
    "empty_square_bsr",
    "csr_from_keys",
    "csr_transpose",
    "flatnonzero_empty",
    "copyto",
]


@pytest.mark.parametrize("case", _EMPTY_INPUT_CASES)
def test_empty_inputs(device: str, case: str) -> None:
    """
    Not a library comparison: each function's answer when there is nothing to process.

    The empty answer is a convention, not a computation, so it is stated per function:
    ``split`` of the offsets ``[0]`` is no segments, ``allclose`` of two empty arrays is ``True``,
    ``counts_to_offsets`` of no counts is the one-element ``[0]`` (the empty terminated form),
    ``indices_to_mask`` of no indices is an all-``False`` mask of the requested length, a gather of
    no rows keeps the trailing dimension, ``isin`` against an empty test set and ``flatnonzero``
    of an all-``False`` mask select nothing, and ``trim_to_count`` at a zero counter returns empty
    buffers rather than a zero-length copy of the whole tail. ``mask_to_compact_ranks`` answers
    without launching a scan. An entry-free matrix transposes to an entry-free one of the
    swapped shape.
    """
    empty_wp = warp_empty(0, wp.int32, device)
    if case == "concatenate":
        assert od.array.concatenate([empty_wp]).shape == (0,)
    elif case == "split":
        assert od.array.split(empty_wp, wp.zeros(1, dtype=wp.int32, device=device)) == []
    elif case == "allclose":
        empty_vec3_wp = warp_empty(0, wp.vec3, device)
        assert od.array.allclose(empty_vec3_wp, empty_vec3_wp) is True
    elif case == "sort_and_argsort":
        sorted_keys_wp, order_wp = od.array.sort_and_argsort(empty_wp)
        assert sorted_keys_wp.shape == (0,)
        assert order_wp.shape == (0,)
    elif case == "isin_empty_test_set":
        elements_wp = wp.array(np.arange(4, dtype=np.int32), dtype=wp.int32, device=device)
        assert np.array_equal(od.array.isin(elements_wp, empty_wp).numpy(), np.zeros(4, dtype=bool))
    elif case == "flatnonzero_no_selection":
        mask_wp = wp.array(np.zeros(8, dtype=bool), dtype=wp.bool, device=device)
        assert od.array.flatnonzero(mask_wp).shape == (0,)
    elif case == "mask_to_compact_ranks":
        index_map_wp, count = od.array.mask_to_compact_ranks(warp_empty(0, wp.bool, device))
        assert count == 0
        assert index_map_wp.shape == (0,)
    elif case == "counts_to_offsets":
        offsets_wp, total = od.array.counts_to_offsets(empty_wp)
        assert total == 0
        assert np.array_equal(offsets_wp.numpy(), np.zeros(1, dtype=np.int32))
    elif case == "remap_indices":
        remap_wp = wp.array(np.array([0, 1], dtype=np.int32), dtype=wp.int32, device=device)
        assert od.array.remap_indices(empty_wp, remap_wp).shape == (0,)
    elif case == "indices_to_mask":
        mask_wp = od.array.indices_to_mask(empty_wp, 5)
        assert np.array_equal(mask_wp.numpy(), np.zeros(5, dtype=bool))
    elif case == "gather":
        rows_wp = wp.array(np.zeros((4, 2), dtype=np.int32), dtype=wp.int32, device=device)
        assert od.array.gather(rows_wp, empty_wp).shape == (0, 2)
    elif case == "split_copy_all_empty_segments":
        segments_wp = od.array.split(
            empty_wp, wp.zeros(41, dtype=wp.int32, device=device), copy=True
        )
        assert [segment.size for segment in segments_wp] == [0] * 40
    elif case == "empty_square_bsr":
        matrix = od.array.empty_square_bsr(5, wp.float64, device)
        assert matrix.shape == (5, 5)
        assert matrix.nnz_sync() == 0
        assert np.array_equal(matrix.offsets.numpy()[:6], np.zeros(6, dtype=np.int32))
    elif case == "csr_from_keys":
        keys_wp, order_wp = od.array.csr_key_buffers(0, device)
        offsets_wp, columns_wp, starts_wp = od.array.csr_from_keys(keys_wp, order_wp, 0, 3, 4)
        assert np.array_equal(offsets_wp.numpy(), np.zeros(4, dtype=np.int32))
        assert columns_wp.shape == (0,)
        assert np.array_equal(starts_wp.numpy(), np.zeros(1, dtype=np.int32))
    elif case == "csr_transpose":
        matrix_wp = od.array.csr_from_triplets(
            3, 5, empty_wp, empty_wp, warp_empty(0, wp.float32, device)
        )
        transposed_wp = od.array.csr_transpose(matrix_wp)
        assert (transposed_wp.nrow, transposed_wp.ncol) == (5, 3)
        assert np.array_equal(transposed_wp.offsets.numpy(), np.zeros(6))
    elif case == "flatnonzero_empty":
        assert od.array.flatnonzero(warp_empty(0, wp.bool, device)).shape == (0,)
    elif case == "copyto":
        dst_wp = warp_empty(0, wp.float32, device)
        od.array.copyto(dst_wp, empty_wp)
        assert dst_wp.shape == (0,)
    else:
        n_out, (trimmed_wp,) = od.array.trim_to_count(
            wp.zeros(1, dtype=wp.int32, device=device),
            wp.array(np.arange(10, dtype=np.int32), dtype=wp.int32, device=device),
        )
        assert n_out == 0
        assert trimmed_wp.shape == (0,)


_INVALID_ARGUMENT_CASES = [
    "arange_zero_step",
    "allclose_mismatched_dtypes",
    "pack_1d_arrays_mismatched_dtypes",
    "isin_mismatched_dtypes",
    "isin_non_integer_dtype",
    "flatnonzero_rank2",
    "copyto_shape_mismatch",
    "copyto_strided_rank2_conversion",
    "arange_repeat_negative_count",
    "arange_repeat_zero_repeats",
    "sort_pair_indices_negative",
    "concatenate_empty",
    "pack_1d_arrays_empty",
    "pack_1d_arrays_rank2",
    "concatenate_single_rank2",
    "split_rank2_array",
    "split_rank2_offsets",
    "allclose_mismatched_lengths",
    "sort_rows_float64",
    "bsr_from_csr_offsets_length",
    "bsr_from_csr_columns_values",
    "block_diag_rectangular",
    "block_diag_empty",
    "scalar_expansion_scalar_blocks",
    "csr_from_triplets_mismatched_lengths",
    "csr_transpose_blocks",
    "index_sparse_data_size",
    "bit_ranks_out_size",
]


@pytest.mark.parametrize("case", _INVALID_ARGUMENT_CASES)
def test_invalid_arguments_raise(device: str, case: str) -> None:
    """
    Not a library comparison: each guard names what it rejects.

    ``isin``'s two arrays must share one integer dtype because its kernels are instantiated per
    dtype; ``flatnonzero`` is defined on rank-1 input only; ``copyto`` writes element for element,
    and converts a rank-2 array through flattened views.
    """
    if case == "arange_zero_step":
        with pytest.raises(ValueError, match="step must be non-zero"):
            od.array.arange(0, 10, 0, device=device)
    elif case == "allclose_mismatched_dtypes":
        a_wp = wp.zeros(3, dtype=wp.float32, device=device)
        b_wp = wp.zeros(3, dtype=wp.float64, device=device)
        with pytest.raises(ValueError, match="matching dtypes"):
            od.array.allclose(a_wp, b_wp)
    elif case == "pack_1d_arrays_mismatched_dtypes":
        parts = [
            wp.array([1], dtype=wp.int32, device=device),
            wp.array([2.0], dtype=wp.float32, device=device),
        ]
        with pytest.raises(ValueError, match="same dtype"):
            od.array.pack_1d_arrays(parts)
    elif case == "isin_mismatched_dtypes":
        elements_wp = wp.array(np.arange(4, dtype=np.int64), dtype=wp.int64, device=device)
        test_wp = wp.array(np.array([1], np.int32), dtype=wp.int32, device=device)
        with pytest.raises(TypeError, match="one dtype"):
            od.array.isin(elements_wp, test_wp)
    elif case == "isin_non_integer_dtype":
        floats_wp = wp.array(np.zeros(3, np.float32), dtype=wp.float32, device=device)
        with pytest.raises(TypeError, match="integer dtype"):
            od.array.isin(floats_wp, floats_wp)
    elif case == "flatnonzero_rank2":
        values_wp = wp.array(np.zeros((3, 4), dtype=np.int32), dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match="1D"):
            od.array.flatnonzero(values_wp)
    elif case == "copyto_shape_mismatch":
        with pytest.raises(ValueError, match="matching shapes"):
            od.array.copyto(
                wp.zeros(4, dtype=wp.float32, device=device),
                wp.zeros(3, dtype=wp.int32, device=device),
            )
    elif case == "arange_repeat_negative_count":
        with pytest.raises(ValueError, match="count must be non-negative"):
            od.array.arange_repeat(-1, 3, device)
    elif case == "arange_repeat_zero_repeats":
        with pytest.raises(ValueError, match="repeats must be positive"):
            od.array.arange_repeat(6, 0, device)
    elif case == "sort_pair_indices_negative":
        with pytest.raises(ValueError, match="n must be non-negative"):
            od.array.sort_pair_indices(-2, -1, device)
    elif case == "concatenate_empty":
        with pytest.raises(ValueError, match="arrays must be non-empty"):
            od.array.concatenate([])
    elif case == "pack_1d_arrays_empty":
        with pytest.raises(ValueError, match="arrays must be non-empty"):
            od.array.pack_1d_arrays([])
    elif case == "pack_1d_arrays_rank2":
        parts = [
            wp.zeros(2, dtype=wp.int32, device=device),
            wp.zeros((2, 2), dtype=wp.int32, device=device),
        ]
        with pytest.raises(ValueError, match="rank-1 arrays, got ndim=2 at index 1"):
            od.array.pack_1d_arrays(parts)
    elif case == "concatenate_single_rank2":
        with pytest.raises(ValueError, match="rank-1 arrays, got ndim=2"):
            od.array.concatenate([wp.zeros((2, 2), dtype=wp.int32, device=device)])
    elif case == "split_rank2_array":
        with pytest.raises(ValueError, match="rank-1 array, got ndim=2"):
            od.array.split(
                wp.zeros((2, 2), dtype=wp.int32, device=device),
                wp.zeros(1, dtype=wp.int32, device=device),
            )
    elif case == "split_rank2_offsets":
        with pytest.raises(ValueError, match="rank-1 offsets, got ndim=2"):
            od.array.split(
                wp.zeros(4, dtype=wp.int32, device=device),
                wp.zeros((2, 2), dtype=wp.int32, device=device),
            )
    elif case == "allclose_mismatched_lengths":
        with pytest.raises(ValueError, match="equal lengths, got 3 and 4"):
            od.array.allclose(
                wp.zeros(3, dtype=wp.float32, device=device),
                wp.zeros(4, dtype=wp.float32, device=device),
            )
    elif case == "sort_rows_float64":
        table_wp = odt.as_array2d(wp.zeros((3, 4), dtype=wp.float64, device=device), wp.float64)
        with pytest.raises(TypeError, match="int32 or float32"):
            od.array.sort_rows(table_wp)  # pyright: ignore[reportArgumentType]
    elif case == "bsr_from_csr_offsets_length":
        with pytest.raises(ValueError, match="n_rows \\+ 1 = 3 entries, got 2"):
            od.array.bsr_from_csr(
                2,
                2,
                wp.zeros(2, dtype=wp.int32, device=device),
                warp_empty(0, wp.int32, device),
                warp_empty(0, wp.float32, device),
            )
    elif case == "bsr_from_csr_columns_values":
        with pytest.raises(ValueError, match="one element per entry"):
            od.array.bsr_from_csr(
                2,
                2,
                wp.zeros(3, dtype=wp.int32, device=device),
                wp.zeros(2, dtype=wp.int32, device=device),
                wp.zeros(3, dtype=wp.float32, device=device),
            )
    elif case in ("block_diag_rectangular", "scalar_expansion_scalar_blocks"):
        # A rectangular block has no place on a diagonal; a scalar operator has no blocks to expand.
        scalar_wp = wps.bsr_zeros(
            3,
            4 if case == "block_diag_rectangular" else 3,
            wp.float64,  # pyright: ignore[reportArgumentType]  # Warp types it a BlockType instance
            device=device,
        )
        assert odt.has_blocks(scalar_wp, wp.float64)
        if case == "block_diag_rectangular":
            with pytest.raises(ValueError, match="square"):
                od.array.block_diag((scalar_wp,))
        else:
            with pytest.raises(ValueError, match="mat22d"):
                od.array.scalar_expansion(scalar_wp)
    elif case == "block_diag_empty":
        with pytest.raises(ValueError, match="at least one"):
            od.array.block_diag(())
    elif case == "csr_from_triplets_mismatched_lengths":
        with pytest.raises(ValueError, match="equal length"):
            od.array.csr_from_triplets(
                2,
                2,
                wp.zeros(3, dtype=wp.int32, device=device),
                wp.zeros(2, dtype=wp.int32, device=device),
                wp.zeros(3, dtype=wp.float32, device=device),
            )
    elif case == "csr_transpose_blocks":
        matrix = od.array.bsr_from_csr(
            2,
            2,
            wp.zeros(3, dtype=wp.int32, device=device),
            warp_empty(0, wp.int32, device),
            warp_empty(0, wp.mat22, device),
        )
        with pytest.raises(ValueError, match="1x1 blocks"):
            od.array.csr_transpose(matrix)
    elif case == "index_sparse_data_size":
        faces_wp = odt.as_array2d(wp.zeros((2, 3), dtype=wp.int32, device=device), wp.int32)
        with pytest.raises(ValueError, match="same size as indices, got 5 and 6"):
            od.array.index_sparse(4, faces_wp, wp.zeros(5, dtype=wp.float32, device=device))
    elif case == "bit_ranks_out_size":
        with pytest.raises(ValueError, match="out must hold 3 ranks, one per word, got 2"):
            od.array.bit_ranks(
                wp.zeros(3, dtype=wp.uint32, device=device),
                out=wp.zeros(2, dtype=wp.int32, device=device),
            )
    else:
        table_wp = wp.zeros((3, 4), dtype=wp.int32, device=device)
        with pytest.raises(ValueError, match="contiguous"):
            od.array.copyto(
                wp.zeros((3, 2), dtype=wp.float32, device=device), odt.as_dense(table_wp[:, ::2])
            )
