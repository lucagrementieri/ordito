"""
Tests for ``ordito._launch``: the cached launcher, stamped allocation and native utility paths.

Not a library comparison: every fast path here reimplements a Warp call, so Warp's own call is the
oracle and each test is ordito against Warp on the same inputs, byte for byte. The CPU device
exercises the fallbacks, which must be Warp itself.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
import pytest
import warp as wp

import ordito as od
import ordito.config as od_config
from ordito import _launch
from tests.conversions import warp_empty


class _CopyKwargs(TypedDict, total=False):
    """The optional ``wp.copy`` keywords the copy test varies."""

    dest_offset: int
    src_offset: int
    count: int


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _mixed_arguments(
    a: wp.array[wp.float32],
    grid: wp.array2d[wp.float32],
    vectors: wp.array[wp.vec3],
    scale: wp.float32,
    shift: wp.int32,
    big: wp.uint64,
    offset: wp.vec3,
    frame: wp.mat33,
    flag: wp.bool,
    out: wp.array[wp.float32],
    out_vectors: wp.array[wp.vec3],
) -> None:
    # Kernel scope: Warp's stubs type tid() and element access for Python scope.
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    value = a[i] * scale + wp.float32(shift) + grid[i, 1] + wp.float32(big % wp.uint64(7))  # pyright: ignore[reportArgumentType, reportIndexIssue]
    if flag:
        value += 1.0
    out[i] = value  # pyright: ignore[reportIndexIssue]
    out_vectors[i] = frame * (vectors[i] + offset)  # pyright: ignore[reportIndexIssue]


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _tile_index(out: wp.array2d[wp.int32]) -> None:
    i, j = wp.tid()  # pyright: ignore[reportAssignmentType, reportGeneralTypeIssues]  # Warp's stub types tid() loosely
    out[i, j] = i * 100 + j  # pyright: ignore[reportIndexIssue]


@wp.func
def _scaled_point(point: wp.vec3, matrix: wp.mat44) -> wp.vec3:
    return wp.transform_point(matrix, point)  # pyright: ignore[reportCallIssue, reportArgumentType]


def _inputs(device: str, n: int = 257) -> dict[str, wp.array[object]]:
    rng = np.random.default_rng(3)
    return {
        "a": wp.array(rng.random(n, dtype=np.float32), device=device),
        "grid": wp.array(rng.random((n, 3), dtype=np.float32), device=device),
        "vectors": wp.array(rng.random((n, 3), dtype=np.float32), dtype=wp.vec3, device=device),
    }


def _launch_both(
    kernel_launch: Callable[..., object], device: str, args: Sequence[object], n: int
) -> tuple[np.ndarray, np.ndarray]:
    out = wp.zeros(n, dtype=wp.float32, device=device)
    out_vectors = wp.zeros(n, dtype=wp.vec3, device=device)
    kernel_launch(_mixed_arguments, dim=n, inputs=[*args, out, out_vectors], device=device)
    return out.numpy(), out_vectors.numpy()


_IDENTITY = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
_PERMUTATION = wp.mat33(0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 2.0)


@pytest.mark.parametrize(
    ("n", "scalars"),
    [
        pytest.param(257, [1.5, 3, 2**40 + 5, wp.vec3(1, 2, 3), _PERMUTATION, True], id="packable"),
        pytest.param(
            64, [wp.float32(0.5), 7, 11, (0.5, 0.0, 1.0), _IDENTITY, False], id="fallback"
        ),
    ],
)
def test_launch_matches_wp_launch_on_every_argument_kind(
    device: str, n: int, scalars: list[object]
) -> None:
    """
    Arrays of rank 1 and 2, vector arrays, scalars, a 64-bit id, a vector, a matrix, a bool.

    ``packable`` takes the packed block from the second call on; ``fallback`` passes a Warp scalar,
    a tuple for a vector and an out-of-range int, which all reach Warp's marshalling.
    """
    data = _inputs(device, n)
    args = [data["a"], data["grid"], data["vectors"], *scalars]
    expected = _launch_both(wp.launch, device, args, n)
    for _ in range(3):  # first call fills the cache, later ones take the packed block
        got = _launch_both(_launch.launch, device, args, n)
        assert np.array_equal(got[0], expected[0])
        assert np.array_equal(got[1], expected[1])


@wp.struct
class _Bundle:
    """A struct argument: an array, a scalar of each width and a vector."""

    values: wp.array[wp.float32]
    count: wp.int32
    scale: wp.float64
    offset: wp.vec3


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _struct_argument(
    bundle: _Bundle,  # pyright: ignore[reportGeneralTypeIssues]  # ``@wp.struct`` binds a value
    shift: wp.int32,
    out: wp.array[wp.float32],
) -> None:
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    value = bundle.values[i % bundle.count] * wp.float32(bundle.scale) + bundle.offset[i % 3]
    out[i] = value + wp.float32(shift)  # pyright: ignore[reportIndexIssue, reportArgumentType]


@wp.struct
class _Narrow:
    """A struct whose alignment is under the 8 bytes a CUDA parameter starts at."""

    flag: wp.int8
    weight: wp.float32


@wp.kernel  # pyright: ignore[reportUntypedFunctionDecorator]  # wp.kernel has no return annotation
def _narrow_arguments(
    first: wp.int8,
    second: wp.int16,
    third: wp.int8,
    pair: wp.vec2,
    narrow: _Narrow,  # pyright: ignore[reportGeneralTypeIssues]  # ``@wp.struct`` binds a value
    fourth: wp.uint8,
    wide: wp.float64,
    last: wp.bool,
    out: wp.array[wp.float64],
) -> None:
    i = wp.int32(wp.tid())  # pyright: ignore[reportArgumentType]
    # Warp's own constructors are annotated for Python numbers only.
    total = wp.float64(first) + wp.float64(second) * wp.float64(3.0)  # pyright: ignore[reportArgumentType]
    total += wp.float64(third) + wp.float64(pair[1])  # pyright: ignore[reportArgumentType]
    total += wp.float64(narrow.flag) + wp.float64(narrow.weight)
    total += wp.float64(fourth) + wide  # pyright: ignore[reportArgumentType]
    total += wp.where(last, wp.float64(0.5), wp.float64(0.0))
    out[i] = total + wp.float64(i)  # pyright: ignore[reportIndexIssue, reportArgumentType]


def test_launch_lays_out_arguments_narrower_than_a_pointer(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Arguments of 1, 2 and 4 bytes side by side, which a CPU kernel's argument struct packs tightly.

    A CUDA parameter starts at 8 bytes whatever its size and a CPU one at its own alignment, so a
    block laid out by the other rule reads neighbours' bytes here.
    """
    narrow = _Narrow()
    narrow.flag = -3
    narrow.weight = 0.25
    args = [-5, 300, 7, wp.vec2(9.0, 0.125), narrow, 200, 1.0 / 3.0, True]
    expected = wp.zeros(5, dtype=wp.float64, device=device)
    # The first cached-path launch goes through ``wp.launch`` and makes the entry the rest take.
    _launch.launch(_narrow_arguments, dim=5, inputs=[*args, expected], device=device)
    wp.launch(_narrow_arguments, dim=5, inputs=[*args, expected], device=device)

    def refused(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a packable launch went to wp.launch")

    monkeypatch.setattr(wp, "launch", refused)
    for _ in range(3):
        got = wp.zeros(5, dtype=wp.float64, device=device)
        _launch.launch(_narrow_arguments, dim=5, inputs=[*args, got], device=device)
        assert np.array_equal(got.numpy(), expected.numpy())


def test_launch_packs_a_struct_argument(device: str) -> None:
    """
    A ``@wp.struct`` argument takes the packed block and matches ``wp.launch``, field by field.

    The fields change between launches of the same instance (as a group sum's ``phase`` does), so
    a block that kept a stale image of the struct would fail on the second set.
    """
    on_cpu = wp.get_device(device).is_cpu
    assert _launch._Block.build(_struct_argument, 1, on_cpu=on_cpu) is not None  # pyright: ignore[reportPrivateUsage]
    n = 97
    bundle = _Bundle()
    bundle.values = wp.array(np.arange(5, dtype=np.float32), device=device)
    for count, scale, shift in [(5, 1.5, 2), (3, -0.25, -7), (1, 2.0**-30, 0)]:
        bundle.count = count
        bundle.scale = scale
        bundle.offset = wp.vec3(float(count), 0.5, -1.0)
        expected = wp.zeros(n, dtype=wp.float32, device=device)
        wp.launch(_struct_argument, dim=n, inputs=[bundle, shift, expected], device=device)
        for _ in range(3):
            got = wp.zeros(n, dtype=wp.float32, device=device)
            _launch.launch(_struct_argument, dim=n, inputs=[bundle, shift, got], device=device)
            assert np.array_equal(got.numpy(), expected.numpy())


@pytest.mark.parametrize("dim", [(5, 7), (5,), (2, 3, 4)])
def test_launch_extent_matches_wp_launch(device: str, dim: tuple[int, ...]) -> None:
    """A shorter ``dim`` pads with 1, a longer one folds into the kernel's last index, like Warp."""
    rows = int(np.prod(dim[:1]))
    cols = int(np.prod(dim[1:])) if len(dim) > 1 else 1
    expected = wp.full((rows, cols), -1, dtype=wp.int32, device=device)
    got = wp.full((rows, cols), -1, dtype=wp.int32, device=device)
    wp.launch(_tile_index, dim=dim, inputs=[expected], device=device)
    for _ in range(2):
        _launch.launch(_tile_index, dim=dim, inputs=[got], device=device)
    assert np.array_equal(got.numpy(), expected.numpy())


def test_map_with_a_matrix_input_keeps_the_cached_path(device: str) -> None:
    """``wp.map``'s kernel carries its own ``vec_t`` / ``mat_t`` classes; they must still match."""
    points = _inputs(device)["vectors"]
    matrix = wp.mat44(*[float(k % 5) for k in range(16)])
    expected = wp.zeros_like(points)
    wp.map(_scaled_point, points, matrix, out=expected)
    got = wp.zeros_like(points)
    for _ in range(3):
        _launch.map(_scaled_point, points, matrix, out=got)
    assert np.array_equal(got.numpy(), expected.numpy())


def test_launch_inside_a_graph_capture_replays(device: str) -> None:
    """A launch recorded into a CUDA graph through the cached path replays like ``wp.launch``'s."""
    if not wp.get_device(device).is_cuda:
        pytest.skip("graph capture is CUDA-only")
    n = 128
    data = _inputs(device, n)
    frame = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    args = [data["a"], data["grid"], data["vectors"], 2.0, 1, 3, wp.vec3(0, 0, 1), frame, False]
    expected = _launch_both(wp.launch, device, args, n)
    _launch_both(_launch.launch, device, args, n)  # cache the entry outside the capture
    out = wp.zeros(n, dtype=wp.float32, device=device)
    out_vectors = wp.zeros(n, dtype=wp.vec3, device=device)
    with wp.ScopedCapture(device=device) as capture:
        _launch.launch(_mixed_arguments, dim=n, inputs=[*args, out, out_vectors], device=device)
    out.zero_()
    assert capture.graph is not None
    wp.capture_launch(capture.graph)
    assert np.array_equal(out.numpy(), expected[0])
    assert np.array_equal(out_vectors.numpy(), expected[1])


@pytest.mark.parametrize("shape", [7, (4, 3), (2, 3, 5), 0])
@pytest.mark.parametrize("dtype", [wp.float32, wp.int64, wp.vec3, wp.mat22d])
def test_allocations_match_warp(device: str, shape: int | tuple[int, ...], dtype: type) -> None:
    """Stamped arrays carry Warp's shape, strides, size, capacity and element type."""
    reference = wp.zeros(shape, dtype=dtype, device=device)
    for allocate in (_launch.empty, _launch.zeros):
        arr = allocate(shape, dtype=dtype, device=device)
        assert arr.shape == reference.shape
        assert arr.strides == reference.strides
        assert arr.size == reference.size
        assert arr.capacity == reference.capacity
        assert arr.dtype is reference.dtype
        assert arr.device == reference.device
    assert np.array_equal(_launch.zeros(shape, dtype=dtype, device=device).numpy(),
                          reference.numpy())  # fmt: skip
    filled = _launch.full(shape, 3, dtype=wp.int32, device=device)
    assert np.array_equal(filled.numpy(), np.full(reference.shape, 3, dtype=np.int32))


def test_stamped_arrays_free_and_reuse_memory(device: str) -> None:
    """Allocating and dropping many stamped arrays neither leaks nor corrupts the pool."""
    total = 0
    for k in range(200):
        arr = _launch.full(1000 + k, float(k), dtype=wp.float32, device=device)
        total += int(arr.numpy()[-1])
        del arr
    assert total == sum(range(200))


def test_clone_and_likes_match_warp(device: str) -> None:
    """``clone`` / ``empty_like`` / ``zeros_like`` keep the source's layout."""
    src = _inputs(device)["grid"]
    clone = _launch.clone(src)
    assert np.array_equal(clone.numpy(), src.numpy())
    assert clone.ptr != src.ptr
    assert _launch.empty_like(src).shape == src.shape
    assert not _launch.zeros_like(src).numpy().any()


@pytest.mark.parametrize("limit", [1 << 20, 64])
def test_carve_splits_tables_past_the_largest_array(
    device: str, monkeypatch: pytest.MonkeyPatch, limit: int
) -> None:
    """
    ``carve`` shares one buffer below Warp's array limit and allocates each table above it.

    The limit is lowered so the split branch runs on a small input (lucy's ball-pivoting tables
    summed past ``2**31`` elements, which only the CPU's ``wp.empty`` refused). Both branches
    return zeroed tables of the requested sizes; only the shared one has a common base pointer.
    """
    monkeypatch.setattr(_launch, "_CARVE_MAX_ELEMENTS", limit)
    sizes = [40, 0, 7]
    tables = _launch.carve(wp.int32, sizes, device, zeroed=True)
    assert [table.size for table in tables] == sizes
    assert all(not table.numpy().any() for table in tables)
    # Ownership, not addresses: two separate CPU allocations can land 256 bytes apart by chance.
    first, last = tables[0]._ref, tables[2]._ref  # pyright: ignore[reportPrivateUsage]
    shared = first is not None and first is last
    assert shared == (limit > 64)
    if shared:
        assert tables[2].ptr == tables[0].ptr + 64 * 4  # pyright: ignore[reportOptionalOperand]


def test_alias_reads_the_source_bytes(device: str) -> None:
    """``alias`` reads a view's bytes as another dtype, and writes through."""
    buffer = wp.zeros(8, dtype=wp.float64, device=device)
    word = _launch.view(buffer, 2, 3)
    flag = _launch.alias(word, wp.int32, 0, 2)
    assert flag.size == 2
    assert flag.ptr == word.ptr
    assert not flag.numpy().any()
    flag.fill_(-1)
    assert np.array_equal(buffer.numpy().view(np.int32)[4:6], [-1, -1])
    assert not buffer.numpy()[[0, 1, 3]].any()


def test_component_view_strides_a_vector_array(device: str) -> None:
    """``component_view`` is one component of each entry, read and written in place."""
    rows_np = np.arange(12, dtype=np.int32).reshape(4, 3)
    rows = wp.array(rows_np, dtype=wp.vec3i, device=device)
    column = _launch.component_view(rows, 1)
    assert column.size == 4
    assert not column.is_contiguous
    assert np.array_equal(column.numpy(), rows_np[:, 1])
    wp.copy(column, wp.array([-1, -2, -3, -4], dtype=wp.int32, device=device))
    rows_np[:, 1] = [-1, -2, -3, -4]
    assert np.array_equal(rows.numpy(), rows_np)


@pytest.mark.parametrize("inclusive", [True, False])
@pytest.mark.parametrize("dtype", [np.int32, np.float64])
def test_array_scan_matches_warp(device: str, inclusive: bool, dtype: type) -> None:
    """The native scan call gives Warp's scan, inclusive and exclusive."""
    values = wp.array(np.random.default_rng(1).integers(0, 9, 1000).astype(dtype), device=device)
    expected = wp.empty_like(values)
    wp.utils.array_scan(values, expected, inclusive=inclusive)
    got = wp.empty_like(values)
    _launch.array_scan(values, got, inclusive=inclusive)
    assert np.array_equal(got.numpy(), expected.numpy())


@pytest.mark.parametrize("deterministic", [True, False], indirect=True)
@pytest.mark.parametrize("n", [1, 2047, 2048, 2049, 5 * 2048 + 3, 100_000])
def test_float_scan_matches_a_float64_cumsum(device: str, n: int, deterministic: bool) -> None:
    """
    Not a library comparison: the float32 inclusive scan against NumPy's float64 cumulative sum.

    Both of ``array_scan``'s float32 routes on CUDA (the fixed-order tile scan, and CUB's with
    determinism off), and the sequential CPU scan, must agree with the exact prefix sums to
    float32 rounding, in place as well as out of place (bit for bit, for the fixed-order scan).
    The sizes straddle the tile scan's chunk
    (one chunk, its boundary, a ragged last chunk, many chunks). The positive inputs keep every
    prefix sum away from zero, so a relative tolerance applies.
    """
    values_np = np.random.default_rng(3).random(n).astype(np.float32) + 0.5
    values = wp.array(values_np, dtype=wp.float32, device=device)
    out = wp.empty_like(values)
    _launch.array_scan(values, out, inclusive=True)
    assert np.allclose(out.numpy(), np.cumsum(values_np, dtype=np.float64), rtol=1e-5, atol=0.0)
    _launch.array_scan(values, values, inclusive=True)
    # CUB's in-place scan need not reproduce its out-of-place bits; the fixed-order one must.
    if deterministic:
        assert np.array_equal(values.numpy(), out.numpy())
    else:
        assert np.allclose(values.numpy(), out.numpy(), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("n", [82_000, 1_300_000])
def test_deterministic_float_scan_repeats_bit_for_bit(device: str, n: int) -> None:
    """
    Ordito against ordito: repeated deterministic float32 scans of one buffer are identical.

    CUB's decoupled look-back adds its predecessors' partials in arrival order, which on CUDA
    changed the last bits of a 1.3M-element float32 scan on every call (and of an 82k one in a few
    percent of calls); the fixed-order tile scan must return the same bits every time. The CPU
    scan is sequential and must hold this trivially.
    """
    values = wp.array(
        np.random.default_rng(4).random(n).astype(np.float32), dtype=wp.float32, device=device
    )
    out = wp.empty_like(values)
    _launch.array_scan(values, out, inclusive=True)
    first_np = out.numpy().copy()
    for _ in range(20):
        _launch.array_scan(values, out, inclusive=True)
        assert np.array_equal(out.numpy(), first_np)


@pytest.mark.parametrize("enabled", [True, False])
def test_float_scan_route_follows_the_setting(
    device: str, enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    Ordito against ordito: the fixed-order float32 scan runs exactly when determinism is on.

    Read at the call, so the same buffer takes the tile scan inside ``deterministic(True)`` and
    CUB's inside ``deterministic(False)`` on CUDA. The CPU scan is sequential and takes neither.
    """
    calls: list[int] = []
    fixed_order = _launch._float_scan_fixed_order  # pyright: ignore[reportPrivateUsage]

    def counting(
        in_array: wp.array[wp.float32], out_array: wp.array[wp.float32], size: int
    ) -> None:
        calls.append(size)
        fixed_order(in_array, out_array, size)

    monkeypatch.setattr(_launch, "_float_scan_fixed_order", counting)
    values = wp.array(np.ones(5000, dtype=np.float32), dtype=wp.float32, device=device)
    out = wp.empty_like(values)
    with od_config.deterministic(enabled):
        _launch.array_scan(values, out, inclusive=True)
    assert np.array_equal(out.numpy(), np.arange(1, 5001, dtype=np.float32))
    assert calls == ([5000] if enabled and wp.get_device(device).is_cuda else [])


@pytest.mark.parametrize("enabled", [True, False])
def test_block_partials_follow_the_setting(device: str, enabled: bool) -> None:
    """
    Ordito against ordito: a block commit's buffer holds fold rows exactly when determinism is on.

    On, the buffer is the result slots, the ticket and one row per block, which selects the
    fixed-order fold in ``kernels/reduce.store_block_*``; off, the result slots alone, which select
    the atomic commit.
    """
    with od_config.deterministic(enabled):
        buffer, stride = _launch.block_partials(7, 3, wp.float32, device)
    assert stride == 3
    assert buffer.size == ((7 + 1) * 3 + 1 if enabled else 3)
    assert not buffer.numpy().any()


@pytest.mark.parametrize("end_bit", [None, 12])
def test_radix_sort_pairs_matches_warp(device: str, end_bit: int | None) -> None:
    """The native sort call gives Warp's stable sort, over the full key or a bit prefix."""
    n = 1000
    keys_np = np.random.default_rng(2).integers(0, 4096, n).astype(np.int32)
    results = []
    for sort in (wp.utils.radix_sort_pairs, _launch.radix_sort_pairs):
        keys = wp.array(np.concatenate([keys_np, keys_np]), device=device)
        values = wp.array(np.arange(2 * n, dtype=np.int32), device=device)
        sort(keys, values, n, end_bit=end_bit)
        results.append((keys.numpy()[:n], values.numpy()[:n]))
    assert np.array_equal(results[0][0], results[1][0])
    assert np.array_equal(results[0][1], results[1][1])


def test_copy_matches_warp(device: str) -> None:
    """Whole, offset and counted copies; ``count=0`` copies everything, as in Warp."""
    src = wp.array(np.arange(100, dtype=np.int32), device=device)
    cases: tuple[_CopyKwargs, ...] = (
        {},
        {"dest_offset": 3, "src_offset": 10, "count": 20},
        {"count": 0},
    )
    for kwargs in cases:
        expected = wp.full(120, -1, dtype=wp.int32, device=device)
        got = wp.full(120, -1, dtype=wp.int32, device=device)
        wp.copy(expected, src, **kwargs)
        _launch.copy(got, src, **kwargs)
        assert np.array_equal(got.numpy(), expected.numpy())


def test_copy_out_of_bounds_raises_like_warp(device: str) -> None:
    """A copy past the destination's end is Warp's error, not a silent overrun."""
    src = wp.zeros(10, dtype=wp.int32, device=device)
    dest = wp.zeros(5, dtype=wp.int32, device=device)
    with pytest.raises(RuntimeError):
        _launch.copy(dest, src)


@pytest.mark.parametrize("value", [0, 2.5, -0.0, 7])
def test_fill_and_zero_match_warp(device: str, value: float) -> None:
    """``fill_`` / ``zero_`` write Warp's bytes, ``-0.0`` included (it is not a zero memset)."""
    expected = warp_empty(50, wp.float32, device)
    got = warp_empty(50, wp.float32, device)
    expected.fill_(value)
    _launch.fill_(got, value)
    assert np.array_equal(got.numpy().view(np.uint32), expected.numpy().view(np.uint32))
    _launch.zero_(got)
    assert not got.numpy().any()
    view = wp.array(np.arange(20, dtype=np.int32), device=device)[::2]
    _launch.fill_(view, 5)  # non-contiguous: Warp's generic fill
    assert (view.numpy() == 5).all()


@pytest.mark.parametrize(
    ("data", "dtype"),
    [
        pytest.param(np.arange(24, dtype=np.int32), wp.int32, id="int32"),
        pytest.param(np.arange(18, dtype=np.float64).reshape(6, 3), wp.vec3, id="float64-to-vec3"),
        pytest.param(np.arange(1000), wp.int32, id="int64-to-int32"),
        pytest.param(np.arange(12, dtype=np.int32).reshape(4, 3), wp.int32, id="rank-2"),
        pytest.param([1, 1, 0], wp.int32, id="int-list"),
        pytest.param([wp.vec3(1.0, 2.0, 3.0)], wp.vec3, id="vec3-list"),
        pytest.param([wp.mat44(*range(16))], wp.mat44, id="mat44-list"),
        pytest.param(np.arange(12, dtype=np.float32), wp.vec3, id="flat-to-vec3"),
        pytest.param(np.arange(20, dtype=np.int32)[::2], wp.int32, id="strided"),
        pytest.param(np.zeros(0, dtype=np.int32), wp.int32, id="empty"),
    ],
)
def test_array_upload_matches_wp_array(
    device: str, data: list[object] | np.ndarray, dtype: type
) -> None:
    """Shape, strides, dtype and contents equal ``wp.array``'s, the reshape-lenient cases too."""
    expected = wp.array(data, dtype=dtype, device=device)
    got = _launch.array(data, dtype=dtype, device=device)
    assert got.shape == expected.shape
    assert got.strides == expected.strides
    assert got.dtype is expected.dtype
    assert np.array_equal(got.numpy(), expected.numpy())


def test_array_upload_rejects_a_scalar_like_wp_array(device: str) -> None:
    """A scalar is not array data; the error is Warp's."""
    with pytest.raises(RuntimeError):
        wp.array(3, dtype=wp.int32, device=device)  # pyright: ignore[reportArgumentType]  # deliberately a scalar
    with pytest.raises(RuntimeError):
        _launch.array(3, dtype=wp.int32, device=device)


_SIDE_STREAM_FREE_SCRIPT = """
import threading, time
import torch, warp as wp
from ordito import _launch

wp.config.quiet = True
wp.init()
wp.set_mempool_release_threshold("cuda:0", 0)  # Warp's default: freed blocks go back at every sync


@wp.kernel
def slow_read(src: wp.array(dtype=wp.float32), out: wp.array(dtype=wp.float32), rounds: int):
    i = wp.tid()
    acc = float(0.0)
    for r in range(rounds):
        acc += src[(i * 7919 + r * 104729) % src.shape[0]]
    out[i] = acc


stop = threading.Event()


def synchronize_legacy_stream():
    while not stop.is_set():
        torch.cuda.default_stream().synchronize()
        time.sleep(0.0002)


side = torch.cuda.Stream()
out = wp.zeros(1 << 16, dtype=wp.float32, device="cuda:0")
threading.Thread(target=synchronize_legacy_stream, daemon=True).start()
try:
    for _ in range(30):
        with torch.cuda.stream(side), wp.ScopedStream(wp.stream_from_torch(side)):
            src = _launch.full(64 << 20, 1.0, dtype=wp.float32, device="cuda:0")
            wp.launch(slow_read, dim=out.shape[0], inputs=[src, out, 10000], device="cuda:0")
            del src  # freed while slow_read still reads it on the side stream
        side.synchronize()
    print("clean", flush=True)
except Exception as error:
    print(f"fault: {error}", flush=True)
stop.set()
time.sleep(0.05)
"""


def test_a_block_freed_under_a_side_stream_kernel_stays_mapped(tmp_path: Path) -> None:
    """
    A stamped array dropped on a torch side stream outlives the kernels queued there before it.

    Warp frees on the legacy stream, and with the pool's release threshold at 0 a legacy
    synchronization in another thread would return the block to the driver under the running
    kernel, an illegal memory access. Run in a subprocess, since that fault breaks the context.
    """
    if not wp.is_cuda_available():
        pytest.skip("needs CUDA")
    script = tmp_path / "side_stream_free.py"
    script.write_text(_SIDE_STREAM_FREE_SCRIPT)
    completed = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=600, check=False
    )
    assert "clean" in completed.stdout, completed.stdout + completed.stderr[-2000:]


@pytest.mark.parametrize("threads", [_launch.WALK_THREADS, _launch.WALK_THREADS_WIDE_ROW])
def test_walk_lanes_stay_within_the_budget(device: str, threads: int) -> None:
    """
    Not a library comparison: the budget is ordito's own.

    Excludes a launch grown past ``threads``, a lane count that is no power of two (the kernels
    divide by it) and more than one lane on the CPU, where idle threads are pure cost.
    """
    lanes = [_launch.walk_lanes(m, device, threads) for m in (1, 100, threads // 8, threads)]
    if wp.get_device(device).is_cpu:
        assert lanes == [1, 1, 1, 1]
        return
    assert lanes == [32, 32, 8, 1]
    assert _launch.walk_lanes(threads // 8 + 1, device, threads) == 4


@pytest.mark.parametrize("k", [1, 8, 24, 64, 80])
def test_a_spread_query_launch_answers_as_a_packed_one(device: str, k: int) -> None:
    """
    Ordito against ordito: queries launched few (a warp each) and many (a thread each) agree.

    Excludes a lane mapping that skips, repeats or misplaces an item: the 40 queries are answered
    alone and as the head of a batch past every budget, and the answers are compared bit for bit.
    """
    rng = np.random.default_rng(5)
    points = wp.array(rng.random((500, 3)), dtype=wp.vec3, device=device)
    queries_np = rng.random((40, 3)).astype(np.float32)
    few = wp.array(queries_np, dtype=wp.vec3, device=device)
    n_copies = 2 if wp.get_device(device).is_cpu else _launch.WALK_THREADS // 40 + 1
    many = wp.array(np.tile(queries_np, (n_copies, 1)), dtype=wp.vec3, device=device)
    for backend in ("hashgrid", "bvh"):
        spread = od.neighbors.query_nearest(points, few, k=k, backend=backend)
        packed = od.neighbors.query_nearest(points, many, k=k, backend=backend)
        for few_wp, many_wp in zip(spread, packed, strict=True):
            assert np.array_equal(few_wp.numpy(), many_wp.numpy()[:40])
        assert np.unique(spread[0].numpy()).shape[0] > 1
