"""
Private helpers shared across wrapper modules.

What several wrappers need and no one public module owns: the argument guards
([`require_same_device`][ordito._common.require_same_device], which every public function
taking two or more device-bearing arguments calls first, and the mesh and index checks), host
readbacks ([`read_scalar`][ordito._common.read_scalar],
[`read_values`][ordito._common.read_values]), the index-buffer extrema behind the index checks,
scan counts and offset buffers, device loops, and per-device tuning choices. Kernel launching
lives in ``_launch``.
"""

from __future__ import annotations

import ctypes
import functools
import itertools
import math
import sys
import threading
import weakref
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, cast

import numpy as np
import warp as wp

import ordito as od
import ordito.typing as odt
from ordito import _launch
from ordito.config import is_deterministic
from ordito.constants import INT32_MAX, ITEMS_PER_SLICE_CPU, ITEMS_PER_SLICE_CUDA, TILE_1D
from ordito.kernels import array as kernel_array
from ordito.kernels import grouping as kernel_grouping
from ordito.kernels import reduce as kernel_reduce
from ordito.kernels import selection as kernel_selection
from ordito.kernels.algorithms import box_runs as kernel_box_runs
from ordito.kernels.algorithms import connected_components as kernel_connected_components
from ordito.kernels.algorithms import packed_tree as kernel_packed_tree
from ordito.kernels.algorithms import wide_tree as kernel_wide_tree

if TYPE_CHECKING:
    from ordito.kernels.algorithms.row_products import RowProductKernels

T = TypeVar("T")


def prefers_tiled_reduction(device: wp.DeviceLike) -> bool:
    """
    Whether ``device`` should run the ``wp.tile``-based variant of a global reduction.

    Reductions that land in a single accumulator have two implementations in this package, and the
    choice is forced rather than stylistic. ``wp.launch_tiled`` runs exactly **one** lane per block
    on the Warp CPU device -- ``wp.tid()``'s lane index is always 0 -- so a tile built out of
    *per-lane* values, ``wp.tile(x)``, holds a single element there and any reduction over it
    silently returns one element's worth of answer.

    The distinction matters, because it is *only* the lane-constructed tile that breaks.
    ``wp.tile_load`` reads its whole tile out of an array and is lane-independent, so it totals the
    same value on both devices -- which is why every factory in ``kernels/reduce.py`` may be tiled
    unconditionally while ``kernels/measures.py`` and ``kernels/metrics.py``, which build their
    tiles from a per-thread contribution, must branch here.

    **This is a known platform limitation, not a bug awaiting a report.** ``wp.launch`` documents
    ``block_dim`` as "always 1 for cpu devices" and ``launch_tiled`` forces it, so ``wp.tile(x)``
    correctly forms a one-element tile there. Upstream tracks closing the gap in NVIDIA/warp#1480
    (*CPU/GPU parity for all tile code*, which names ``wp.tile(lane_value)`` followed by reductions
    or scans as an affected pattern) and NVIDIA/warp#1638 (*Add efficient CPU block execution with
    fibers*). Warp 1.18 shipped the latter as the experimental, off-by-default
    ``wp.config.enable_cpu_blocks``, under which a CPU block runs every lane; this function then
    answers ``True`` on the CPU too, so the tiled variant runs there. That is correct but costs a
    fixed price per block far above the sliced variant's, so it is what the test suite's
    ``--cpu-blocks`` pass uses to run the CUDA code path on the deterministic CPU device, not a
    production setting. The branch becomes removable only once CPU blocks are cheap by default.

    The portable form instead gives each thread a strided slice and one atomic, which is correct on
    both devices but gives up the block shuffle-reduce, costing real CUDA time once the input
    exceeds the launch overhead. Below roughly 100k elements both forms sit at the launch floor.

    So: tiles on CUDA, slices on CPU. Reductions with *many* accumulators do not need this -- one
    per query already fills the device, and there the portable form is the faster one on CUDA too,
    so those have a single implementation.

    Parameters
    ----------
    device
        Warp device (or device string) the reduction will run on.

    Returns
    -------
    bool
        ``True`` for a CUDA device, ``False`` for CPU unless ``wp.config.enable_cpu_blocks`` is set.

    See Also
    --------
    [`items_per_slice`][ordito._common.items_per_slice]
    """
    return wp.get_device(device).is_cuda or wp.config.enable_cpu_blocks


def ball_grid_cell_width(
    radius: float, n_queries: int, device: wp.DeviceLike, wide_below_cuda: int, wide_below_cpu: int
) -> float:
    """
    Cell width for a hash grid that ball queries of ``radius`` walk: the radius or twice it.

    At twice the radius a query's box is one cell wide and meets 8 cells rather than up to 27,
    which shortens the walk when queries are few, while larger cells hold more candidates to reject
    when queries are many. Twice the radius below ``wide_below_cuda`` queries on a CUDA device and
    below ``wide_below_cpu`` on the CPU; each caller passes the thresholds measured for its own
    walk. The answer of a ball query does not depend on the cell width, only its cost and the
    order in which a walk meets the points.
    """
    wide_below = wide_below_cpu if wp.get_device(device).is_cpu else wide_below_cuda
    return 2.0 * radius if n_queries < wide_below else radius


def tiled_ball_walk(
    grid: object, n_queries: int, device: wp.DeviceLike, max_queries: int
) -> tuple[float, float, int] | None:
    """
    Return the cell geometry for a ball walk a block a query over ``grid``, or ``None``.

    ``None`` means the one-thread walk. A few-query walk on a CUDA device gives each lane of a
    block a share of the query's hash-grid cells (``kernels/neighbors.ball_cell_box``). It needs
    the grid's cell width and resolution, which
    [`hashgrid_from_points`][ordito.neighbors.hashgrid_from_points] records on the grids it
    builds; a grid built otherwise takes the one-thread walk. Returns ``(cell_width,
    cell_width_inv, resolution)``, ``cell_width_inv`` rounded as Warp rounds it, so the lanes'
    cells are exactly the grid query's.
    """
    if n_queries >= max_queries or wp.get_device(device).is_cpu:
        return None
    cell_width = getattr(grid, "cell_width", None)
    resolution = getattr(grid, "resolution", None)
    if cell_width is None or resolution is None or not cell_width > 0.0:
        return None
    width = np.float32(cell_width)
    return float(width), float(np.float32(1.0) / width), int(resolution)


def ball_walk_grid(
    points: wp.array[wp.vec3], radius: float, n_queries: int, max_tiled_queries: int
) -> wp.HashGrid:
    """
    Build the hash grid over ``points`` for ``n_queries`` balls of ``radius`` folded as walked.

    Few queries on CUDA walk a block a query over cells of the radius
    ([`tiled_ball_walk`][ordito._common.tiled_ball_walk], up to ``max_tiled_queries``); otherwise
    the cells are sized for the count
    ([`ball_grid_cell_width`][ordito._common.ball_grid_cell_width]).
    """
    from ordito.kernels import neighbors as kernel_neighbors

    device = points.device
    cell = float(radius)
    if wp.get_device(device).is_cpu or n_queries >= max_tiled_queries:
        cell = ball_grid_cell_width(
            cell,
            n_queries,
            device,
            kernel_neighbors.BALL_GRID_WIDE_CELL_QUERIES_CUDA,
            kernel_neighbors.BALL_GRID_WIDE_CELL_QUERIES_CPU,
        )
    return od.neighbors.hashgrid_from_points(points, cell)


def launch_ball_walk(
    queries: wp.array[wp.vec3],
    grid: wp.HashGrid | wp.Bvh,
    inputs: list[object],
    out: wp.array[Any],
    *,
    tiled: odt.Kernel | None,
    together: odt.Kernel,
    max_tiled_queries: int | None = None,
) -> bool:
    """
    Fold each query's ball with the kernel whose lanes cooperate, if one is due.

    Two forms of one fold, CUDA only: ``tiled`` a block a query, for few queries
    ([`tiled_ball_walk`][ordito._common.tiled_ball_walk], ``None`` where the fold has no such
    form), and ``together`` a warp's balls at once, for many
    ([`warp_ball_order`][ordito._common.warp_ball_order]). Both take ``inputs``, then the grid's
    cell geometry or the order, then ``out``. ``False``, with nothing launched, leaves the fold to
    the caller's kernel of one thread a query.
    """
    from ordito.kernels import neighbors as kernel_neighbors

    n = queries.size
    device = queries.device
    if tiled is not None:
        limit = max_tiled_queries
        if limit is None:
            limit = kernel_neighbors.TILED_BALL_WALK_MAX_QUERIES
        walk = tiled_ball_walk(grid, n, device, limit)
        if walk is not None:
            _launch.launch_tiled(
                tiled,
                dim=[n],
                inputs=[*inputs, *walk],
                outputs=[out],
                device=device,
                block_dim=kernel_neighbors.TILED_BALL_WALK_BLOCK_DIM,
            )
            return True
    order = warp_ball_order(queries)
    if order is None:
        return False
    _launch.launch(
        together,
        dim=_launch.whole_blocks(n, kernel_neighbors.WARP_BALL_BLOCK_DIM),
        inputs=[*inputs, order],
        outputs=[out],
        device=device,
        block_dim=kernel_neighbors.WARP_BALL_BLOCK_DIM,
    )
    return True


def run_device_loop(
    device: wp.DeviceLike, condition: wp.array[wp.int32, Any], body: Callable[[], None]
) -> None:
    """
    Run ``body`` until the device-side ``condition`` word reads zero, without a host readback.

    A loop whose body writes its own continuation flag runs on CUDA as one captured conditional
    graph, so the per-round readback it would otherwise take -- which drains the pipeline that
    round's launches just filled -- disappears entirely. Graph capture needs a CUDA stream, so the
    CPU device falls back to ``wp.capture_while``'s direct execution, which is the same loop with
    one four-byte read per round.

    ``wp.capture_while`` evaluates ``condition`` **before** each round, including the first, so it
    must be seeded non-zero or the loop runs zero rounds. The shared slot table and the
    [`loop_advance`][ordito.kernels.array.loop_advance] kernel that writes it are in
    ``ordito/kernels/array.py``.

    Parameters
    ----------
    device
        Warp device (or device string) the loop's launches run on.
    condition
        Length-1 ``wp.int32`` view of the state word's condition slot, on ``device``.
    body
        Issues one round's launches. It is *recorded once* on CUDA and replayed, so it must not
        rebind buffers between rounds -- a Python-level ping-pong has no effect on the replayed
        loop, and a body whose result depends on running as an indivisible unit is not portable
        (see [`shortest_path_envelope`][ordito.graph.shortest_path_envelope]).

    See Also
    --------
    [`prefers_tiled_reduction`][ordito._common.prefers_tiled_reduction]
    """
    record_device_loop(device, condition, body)()


def record_device_loop(
    device: wp.DeviceLike, condition: wp.array[wp.int32, Any], body: Callable[[], None]
) -> Callable[[], None]:
    """
    Record [`run_device_loop`][ordito._common.run_device_loop]'s loop now; return what runs it.

    The same two branches, split between recording and launching, so a caller can record while
    the device is still busy with work already issued, then read that work's outcome and skip the
    launch. Both ICP loops do this with their first round: recording first overlaps it, so the read
    that decides whether the loop runs at all waits on nothing, where reading first leaves the
    device idle for the recording (2-8 % on every gated call), and not reading at all records and
    launches a loop of zero rounds after a weightless first round. On a device that cannot record,
    the returned call is ``wp.capture_while``'s direct execution.
    """
    resolved = wp.get_device(device)
    # ``wp.is_conditional_graph_supported`` is a *machine* query, so it answers ``True`` on a box
    # with a GPU even when this loop's arrays are on the CPU device; the ``is_cuda`` test is what
    # actually decides. A caller already inside a capture must not call this at all -- it nests by
    # calling ``wp.capture_while`` directly, as ``remesh._quadric_collapse_rounds`` does.
    if resolved.is_cuda and wp.is_conditional_graph_supported():
        with scoped_capture(resolved) as capture:
            wp.capture_while(cast("wp.array[int]", condition), body)
        graph = capture.graph
        assert graph is not None
        return lambda: wp.capture_launch(graph)
    return lambda: wp.capture_while(cast("wp.array[int]", condition), body)


@contextmanager
def scoped_capture(  # cuda only
    device: wp.DeviceLike, *, force_module_load: bool | None = None
) -> Generator[wp.ScopedCapture]:
    """
    ``wp.ScopedCapture`` of the enclosed launches that records under any current stream.

    Every graph ordito records goes through here, never through ``wp.ScopedCapture`` directly.
    Recording issues no work, so the caller replays the graph with ``wp.capture_launch`` on its
    own stream once the block exits: a graph is not tied to the stream that recorded it, its
    allocations included. That leaves the recording free to happen anywhere, and it happens on a
    private *non-blocking* stream of this thread's whenever the current stream is blocking (the
    legacy default stream, on which CUDA cannot record at all, or one Warp created). While a
    blocking stream records, CUDA refuses work on the legacy default stream from every thread
    (``cudaErrorStreamCaptureImplicit``) and invalidates the recording, so torch on its default
    stream in another thread would break both; a non-blocking stream has no implicit dependency
    on the legacy one. A current stream that is already non-blocking records in place.
    """
    resolved = wp.get_device(device)
    # A blocking stream waits on the legacy default stream; the legacy stream itself included.
    if resolved.is_cuda and (not resolved.stream.cuda_stream or resolved.stream.is_blocking):
        with (
            wp.ScopedStream(_recording_stream(resolved, blocking=False), sync_enter=False),
            wp.ScopedCapture(resolved, force_module_load=force_module_load) as capture,
        ):
            yield capture
        return
    with wp.ScopedCapture(resolved, force_module_load=force_module_load) as capture:
        yield capture


@contextmanager
def recordable_stream(device: wp.DeviceLike) -> Generator[None]:
    """
    Make Warp's current stream on ``device`` one CUDA can record a graph on, for the block.

    CUDA cannot record on the legacy default stream, and Warp does not register it, so a capture
    on it fails with ``Warp error: unknown stream``. It is the stream a caller hands Warp with
    ``wp.ScopedStream(wp.stream_from_torch())`` while torch runs on its default stream. There the
    block runs on a private stream of this thread's instead. Warp creates its streams blocking,
    so work issued on that stream starts after the legacy stream's earlier work and the legacy
    stream's later work waits for it: the block is ordered exactly as on the caller's stream, with
    no event. Any other current stream is kept. A call into ``warp.optim.linear``, whose solvers
    run *and* record their loop on the current stream, runs under it; ordito's own recordings,
    which issue no work, take [`scoped_capture`][ordito._common.scoped_capture]'s non-blocking
    stream instead. The solvers cannot: their work runs on the stream, and Warp frees an array
    on the legacy stream, which would not wait for a non-blocking one.
    """
    resolved = wp.get_device(device)
    if resolved.is_cuda and not resolved.stream.cuda_stream:
        with wp.ScopedStream(_recording_stream(resolved, blocking=True), sync_enter=False):
            yield
        return
    yield


def _recording_stream(device: wp.Device, *, blocking: bool) -> wp.Stream:  # cuda only
    """
    Return this thread's recording stream for ``device``, blocking or not, created on first use.

    One per thread, since two threads recording on one stream would collide (``Graph capture
    already in progress on this stream``).
    """
    streams: dict[tuple[str, bool], wp.Stream] | None = getattr(_RECORDING_STREAMS, "streams", None)
    if streams is None:
        streams = _RECORDING_STREAMS.streams = {}
    key = (device.alias, blocking)
    stream = streams.get(key)
    if stream is None:
        stream = streams[key] = wp.Stream(device) if blocking else _non_blocking_stream(device)
    return stream


def _non_blocking_stream(device: wp.Device) -> wp.Stream:  # cuda only
    """
    Return a new Warp stream on ``device`` created with ``CU_STREAM_NON_BLOCKING``.

    Warp creates its own streams blocking and takes no flag, so the stream comes from the CUDA
    driver and Warp wraps the handle; a finalizer destroys it once Warp has dropped the wrapper.
    """
    driver = _cuda_driver()
    handle = ctypes.c_void_p()
    _push_context(driver, device)
    try:
        _check_driver(
            driver.cuStreamCreate(ctypes.byref(handle), _CU_STREAM_NON_BLOCKING), "cuStreamCreate"
        )
    finally:
        _pop_context(driver)
    # A successful ``cuStreamCreate`` never returns the null (legacy) handle.
    assert handle.value is not None
    stream = wp.Stream(device, cuda_stream=handle.value)
    # Runs after the wrapper's own ``__del__`` has unregistered the handle from Warp. Not at
    # interpreter exit, where Warp may already have torn its runtime down; the process frees it.
    weakref.finalize(stream, _destroy_stream, device, handle.value).atexit = False
    return stream


def _destroy_stream(device: wp.Device, handle: int) -> None:  # cuda only
    """Destroy a stream ``_non_blocking_stream`` created."""
    driver = _cuda_driver()
    _push_context(driver, device)
    try:
        driver.cuStreamDestroy_v2(ctypes.c_void_p(handle))
    finally:
        _pop_context(driver)


def _push_context(driver: ctypes.CDLL, device: wp.Device) -> None:
    """Make ``device``'s CUDA context current on this thread, for a driver call."""
    _check_driver(driver.cuCtxPushCurrent_v2(ctypes.c_void_p(device.context)), "cuCtxPushCurrent")


def _pop_context(driver: ctypes.CDLL) -> None:
    """Restore the CUDA context current before ``_push_context``."""
    popped = ctypes.c_void_p()
    _check_driver(driver.cuCtxPopCurrent_v2(ctypes.byref(popped)), "cuCtxPopCurrent")


def _check_driver(status: int, call: str) -> None:
    """Raise on a CUDA driver call that did not return ``CUDA_SUCCESS``."""
    if status != 0:
        raise RuntimeError(f"{call} failed with CUDA driver error {status}")


@functools.cache
def _cuda_driver() -> ctypes.CDLL:
    """Return the CUDA driver library Warp itself loaded, for the calls Warp does not expose."""
    return ctypes.CDLL("nvcuda.dll" if sys.platform == "win32" else "libcuda.so.1")


_CU_STREAM_NON_BLOCKING = 0x1
"""``CU_STREAM_NON_BLOCKING``: a stream with no implicit synchronization with the legacy stream."""

_RECORDING_STREAMS = threading.local()


def items_per_slice(device: wp.DeviceLike) -> int:
    """
    Elements per thread for the lane-free strided-slice reductions on ``device``.

    The optimum splits by device by more than a tolerance in both directions, so the value is
    chosen here rather than read from a single module constant -- see the measurements next to
    [`ITEMS_PER_SLICE_CUDA`][ordito.constants.ITEMS_PER_SLICE_CUDA].

    Parameters
    ----------
    device
        Warp device (or device string) the reduction will run on.

    Returns
    -------
    int
        Slice length: ``ITEMS_PER_SLICE_CUDA`` on CUDA, ``ITEMS_PER_SLICE_CPU`` on CPU.

    See Also
    --------
    [`prefers_tiled_reduction`][ordito._common.prefers_tiled_reduction]
    """
    return ITEMS_PER_SLICE_CUDA if wp.get_device(device).is_cuda else ITEMS_PER_SLICE_CPU


def slice_count(count: int, device: wp.DeviceLike) -> int:
    """
    Thread count for a lane-free strided-slice reduction over ``count`` elements.

    The launch dimension that goes with [`items_per_slice`][ordito._common.items_per_slice]: one
    thread per strided slice, and at least one thread so an empty input still launches a well-formed
    grid. Callers should not divide by ``items_per_slice`` themselves -- that spelling is what this
    exists to hold in one place.

    Parameters
    ----------
    count
        Number of elements to reduce.
    device
        Warp device (or device string) the reduction will run on.

    Returns
    -------
    int
        ``ceil(count / items_per_slice(device))``, floored at 1.

    See Also
    --------
    [`items_per_slice`][ordito._common.items_per_slice]
    """
    per_slice = items_per_slice(device)
    return max(1, (count + per_slice - 1) // per_slice)


def require_nonempty_mesh(faces: wp.array[wp.int32], name: str) -> None:
    """
    Raise before constructing a ``warp.Mesh`` with zero triangles.

    A ``warp.Mesh`` built with an empty ``indices`` array does not raise, but silently
    corrupts CUDA driver/allocator state: the constructor itself "succeeds", but a later, unrelated
    CUDA allocation anywhere else in the process then fails and cascades into "illegal memory
    access" errors. Every ``wp.Mesh(...)`` call site in this package must call this first instead
    of letting the native constructor run on an empty face buffer.

    Parameters
    ----------
    faces
        Flat ``wp.int32`` triangle index buffer about to be passed to ``warp.Mesh``.
    name
        Name of the calling function, used in the error message.

    Raises
    ------
    ValueError
        If ``faces`` is empty (zero triangles).
    """
    if faces.size == 0:
        raise ValueError(
            f"{name} cannot build a warp.Mesh with zero triangles: this silently corrupts CUDA "
            "state through Warp 1.20 (see the Warp issue tracker for wp.Mesh + empty BVH)."
        )


def require_valid_faces(faces: wp.array[wp.int32], n_vertices: int, name: str) -> None:
    """
    Raise if any index in ``faces`` falls outside ``[0, n_vertices)``.

    An out-of-range face index is not a wrong-answer bug; it is an out-of-bounds read at every
    downstream kernel that indexes ``vertices[faces[...]]`` -- silent glibc heap corruption on the
    CPU device, and a silently wrong or crashing answer on CUDA, with no Python exception either way
    (the same memory-safety class as an unvalidated device mismatch, which is why
    [`require_same_device`][ordito._common.require_same_device] exists). Nothing downstream of a
    well-formed mesh checks this -- several reference libraries this package tests against don't
    either -- so it is a precondition, not a runtime-checked invariant.

    Unlike [`require_nonempty_mesh`][ordito._common.require_nonempty_mesh], this is **not** free:
    it costs a device reduction and a host readback, because it has to read the actual index
    values, not just a shape. That is deliberate: it is meant for the small number of public entry
    points that are the real trust boundary for a mesh's connectivity -- a
    freshly loaded file ([`io.load_mesh`][ordito.io.load_mesh],
    [`io.mesh_from_numpy`][ordito.io.mesh_from_numpy]) or a freshly repaired one
    ([`repair.make_solid`][ordito.repair.make_solid]) -- not every downstream helper, which is
    expected to trust the connectivity it was handed the same way every other per-face kernel
    wrapper in this package already does.

    Parameters
    ----------
    faces
        Flat ``wp.int32`` triangle (or other) index buffer to check.
    n_vertices
        Exclusive upper bound every index in ``faces`` must stay under.
    name
        Name of the calling function, used in the error message.

    Raises
    ------
    ValueError
        If ``faces`` is non-empty and any of its indices is negative or ``>= n_vertices``.
    """
    if faces.size == 0:
        return
    require_indices_below(faces, n_vertices, f"{name}: faces must reference vertex indices in")


def require_same_device(**named: object) -> None:
    """
    Raise if two or more of the given device-bearing arguments disagree on device.

    Warp does not catch this for you. Since Warp 1.14, ``wp.launch`` accepts a cross-device
    argument list without complaint -- the default ``wp.config.launch_array_access_mode`` is
    ``RELAXED``, which passes pointers straight through -- and the two ways such a call then fails
    are both invisible to a Python ``except`` clause: a CUDA launch reading CPU arrays computes the
    *right* answer and corrupts the host heap later, once those arrays are freed while the kernel
    is still running asynchronously; a CPU launch reading CUDA arrays segfaults immediately, with no
    Python exception at all. Neither is something a caller can catch or debug from the traceback it
    gets, so every public function that accepts more than one device-bearing argument calls this
    first, before any of them reaches a kernel.

    Every argument may be ``None`` -- a caller should pass every device-bearing parameter it
    received unconditionally, including an ``X | None = None`` precomputed-cache argument, rather
    than filtering beforehand. A ``list`` or ``tuple`` argument (a sequence of loops, rings, ...) is
    unpacked element-wise, each labelled ``f"{name}[{i}]"`` in the message, rather than compared as
    one opaque object.

    Parameters
    ----------
    **named
        Every device-bearing argument the caller received (arrays, meshes, BVHs, hash grids,
        volumes, or a list/tuple of any of those), keyed by its own parameter name.

    Raises
    ------
    RuntimeError
        If two of the given arguments report a different ``.device``.
    """
    # Scan unlabelled first: the labels are only needed for the message, and building one per
    # element of a long list of loops or rings costs more than the comparison itself.
    first: list[object] = []
    for value in named.values():
        if _first_device_mismatch(value, first):
            _raise_device_mismatch(named)


def _first_device_mismatch(value: object, first: list[object]) -> bool:
    """Whether ``value`` (or an element of it) disagrees with ``first[0]``, seeding it if empty."""
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        if not value:
            return False
        items: Iterable[Any] = value
        head: Any = value[0]
        if all(map(isinstance, value, itertools.repeat((list, tuple)))):
            # A sequence of pairs (``combine.concatenate``'s meshes) flattens one level into the
            # same single pass: a call per pair cost 3x the whole comparison at 4 096 pairs.
            items = itertools.chain.from_iterable(value)
            head = head[0] if head else None
        try:
            # The common case, a flat sequence of arrays, compares without a call per element;
            # ``None`` or a deeper nesting has no ``.device`` and takes the element-wise walk.
            device = head.device
            if not first:
                first.append(device)
            reference = first[0]
            return any(item.device is not reference and item.device != reference for item in items)
        except AttributeError:
            return any(_first_device_mismatch(item, first) for item in value)
    device = getattr(value, "device", None)
    if device is None:
        return False
    if not first:
        first.append(device)
        return False
    return device is not first[0] and device != first[0]


def _raise_device_mismatch(named: dict[str, object]) -> None:
    """Raise naming the first mismatched pair, if the labelled walk confirms the fast scan's."""
    seen: list[tuple[str, object]] = []
    for name, value in named.items():
        seen.extend(_named_devices(name, value))
    if not seen:
        return
    first_name, first_device = seen[0]
    for name, device in seen[1:]:
        if device != first_device:
            raise RuntimeError(
                f"ordito requires every argument to run on one device, but '{first_name}' is on "
                f"{first_device} while '{name}' is on {device}. Move one onto the other's device "
                "(e.g. wp.clone(array, device=...) for a wp.array) before calling this function."
            )


def _named_devices(name: str, value: object) -> list[tuple[str, object]]:
    """Flatten ``value`` into ``(label, device)`` pairs, descending into a list/tuple."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        found: list[tuple[str, object]] = []
        for i, item in enumerate(value):
            found.extend(_named_devices(f"{name}[{i}]", item))
        return found
    device = getattr(value, "device", None)
    return [(name, device)] if device is not None else []


# One scratch buffer per dtype for ``read_scalar`` below, allocated on first use and reused for the
# life of the process, with the NumPy view of it the reads index (built once: a ``.numpy()`` per
# read is a fifth of the read). A single element each, so the whole table is a few dozen bytes.
_SCALAR_SCRATCH: dict[type, tuple[wp.array[Any], np.ndarray[Any, Any]]] = {}


def read_scalar(arr: odt.ArrayNd, index: int = -1) -> Any:
    """
    One element of ``arr``, read back to the host as a Python scalar.

    The spelling matters more than it looks. ``int(arr[n - 1 :].numpy()[0])`` -- a natural first
    attempt -- builds a one-element Warp view, then a *fresh* host array for it, then synchronizes.
    Copying into a scratch buffer allocated once avoids that intermediate array; on a host array,
    where ``.numpy()`` is already a zero-copy view of the whole buffer, indexing that view directly
    is cheaper than slicing first. So the device branch is not a portability concession: each
    side's fast path is the other's slow one.

    !!! warning "The scratch must not be pinned"
        A pinned host destination makes ``cudaMemcpyAsync`` genuinely asynchronous, and Warp issues
        the copy without an event or a synchronization, so the read can race the producing kernel
        and silently return the *previous* round's value instead. Pageable memory is documented to
        return only once a device-to-host copy has completed.

    Parameters
    ----------
    arr
        Warp array to read from. Any scalar dtype; one scratch buffer per dtype is cached.
    index
        Element to read, negative from the end as in Python. Defaults to the last element, which
        is what an inclusive scan's total lives in.

    Returns
    -------
    Any
        The element, as the value ``numpy`` gives for that dtype: a Python scalar for the scalar
        dtypes (``int`` for the integer ones, ``float`` for the floating ones), and a **copy** of
        the row for a vector or matrix dtype. Callers wrap it in ``int(...)`` / ``float(...)``
        where a definite type is wanted.

    Notes
    -----
    Not reentrant: the scratch is shared, so two concurrent readbacks of the same dtype from
    different threads would clobber each other. Nothing in this package reads back off-thread.

    **The copy is load-bearing for the non-scalar dtypes, and its absence is silent.** Indexing a
    ``wp.array[wp.vec3]``'s ``.numpy()`` yields a *view*, so without it two sequential reads of the
    same dtype would both alias the one cached scratch row and the first would take the second's
    value -- ``creation.sweep_polygon`` reads a path's two endpoints back to back and would decide
    every open path was closed. On the host branch the view is onto the caller's own buffer, where
    a caller writing through it would corrupt the array. Scalar dtypes are unaffected (``numpy``
    hands back a scalar, which is already a copy), which is exactly why this hides.
    """
    n = int(arr.shape[0])
    slot = index if index >= 0 else n + index
    device = arr.device
    if device is None or not device.is_cuda:
        return _detached(arr.numpy()[slot])
    cached = _SCALAR_SCRATCH.get(arr.dtype)
    if cached is None:
        buffer = _launch.empty(1, dtype=arr.dtype, device="cpu")
        cached = _SCALAR_SCRATCH[arr.dtype] = (buffer, buffer.numpy())
    scratch, scratch_np = cached
    # An offset copy rather than a copy of ``arr[slot : slot + 1]``: the one-element slice is a
    # whole ``wp.array`` construction to name four bytes ``wp.copy`` can address directly. The
    # offset path needs a contiguous source -- a strided one would be staged whole across devices
    # -- so a strided view keeps the slice, which is contiguous by construction.
    if arr.ndim == 1 and arr.is_contiguous:
        _launch.copy_to_host(scratch, arr, slot, 1)
    else:
        _launch.copy(scratch, arr[slot : slot + 1])
    return _detached(scratch_np[0])


def read_values(arr: wp.array[Any], start: int, count: int) -> list[Any]:
    """
    ``count`` consecutive elements of ``arr`` from ``start``, read back in one copy.

    The several-value counterpart of [`read_scalar`][ordito._common.read_scalar], for a function
    that writes a few small device values side by side and reads them once: a cached pageable
    scratch per ``(dtype, count)`` and an offset copy, rather than a slice view plus ``.numpy()``'s
    fresh host array, which costs over twice as much. Same pageable-scratch rule and the same
    non-reentrancy as ``read_scalar``. ``count`` must be positive -- ``wp.copy`` reads
    ``count=0`` as "the whole source".

    Parameters
    ----------
    arr
        Contiguous rank-1 Warp array of a scalar or vector dtype; a vector element is read
        back as a list.
    start
        First element to read.
    count
        Number of elements to read.

    Returns
    -------
    list[Any]
        The elements as Python scalars.
    """
    if count <= 0:
        return []
    device = arr.device
    if device is None or not device.is_cuda:
        return arr.numpy()[start : start + count].tolist()
    key = (arr.dtype, count)
    cached = _VALUES_SCRATCH.get(key)
    if cached is None:
        buffer = _launch.empty(count, dtype=arr.dtype, device="cpu")
        cached = _VALUES_SCRATCH[key] = (buffer, buffer.numpy())
    scratch, scratch_np = cached
    _launch.copy_to_host(scratch, arr, start, count)
    return scratch_np.tolist()


def read_array(arr: odt.ArrayNd | wp.indexedarray[Any, Any]) -> np.ndarray:
    """
    ``arr.numpy()``, read back through a fresh pageable host buffer.

    A CUDA array's ``.numpy()`` allocates its host array and copies through ``wp.copy``'s checks;
    ``_launch.empty`` and ``_launch.copy_to_host`` do the same work for a contiguous rank-1 array
    in about 7 us less (14 against 21 us at 513 ``int32``, 44 against 55 at 100 k). Above a
    handful of values it is also the cheaper of this and
    [`read_values`][ordito._common.read_values], whose list costs a microsecond per few dozen
    elements. Anything else, and a host array (where ``.numpy()`` is a view), takes ``.numpy()``.

    Parameters
    ----------
    arr
        Warp array, of any rank, or indexed array to read back.

    Returns
    -------
    np.ndarray
        What ``arr.numpy()`` returns: a fresh host copy for a CUDA array, of ``arr``'s shape (a
        vector dtype adds its trailing axis).
    """
    if type(arr) is not wp.array:
        return arr.numpy()
    device = arr.device
    if device is None or not device.is_cuda or arr.ndim != 1 or not arr.is_contiguous:
        return arr.numpy()
    host = _launch.empty(arr.size, dtype=arr.dtype, device="cpu")
    if arr.size > 0:
        _launch.copy_to_host(host, arr, 0, arr.size)
    return host.numpy()


# ``read_values``' scratch per ``(dtype, count)`` and its NumPy view, as ``_SCALAR_SCRATCH``.
_VALUES_SCRATCH: dict[tuple[type, int], tuple[wp.array[Any], np.ndarray[Any, Any]]] = {}


def index_extrema(indices: odt.ArrayNdInt) -> tuple[int, int]:
    """
    ``(min(0, minimum), max(0, maximum))`` of a non-empty index buffer, in one readback.

    Exact wherever an index check acts -- a negative minimum, a non-negative maximum -- so a caller
    testing ``low < 0`` and ``high >= bound``, or taking ``high + 1`` as a bound once a negative
    is rejected, reads it as it would ``reduce.minmax``'s pair; a message quoting the range
    re-measures with ``reduce.minmax`` on its error path. A contiguous ``wp.int32`` CUDA buffer of
    any rank takes one launch of ``kernels/reduce.index_extrema`` into a zeroed two-slot buffer,
    with neither ``minmax``'s seeded buffer and fill nor its dispatch; any other dtype or a strided
    view takes ``reduce.minmax``, clamped the same way. A host buffer is reduced where it lies, by
    NumPy: 0.05-0.16x the kernel on 15 k to 2.6 M indices.

    Parameters
    ----------
    indices
        Non-empty index buffer of any rank.

    Returns
    -------
    tuple[int, int]
        ``(min(0, minimum), max(0, maximum))``.
    """
    if not wp.get_device(indices.device).is_cuda:
        values = read_array(indices)  # a view, no copy
        return min(int(values.min()), 0), max(int(values.max()), 0)
    if indices.dtype is not wp.int32 or not indices.is_contiguous:
        low, high = od.reduce.minmax(cast(odt.ScalarArray, indices))
        return min(int(low), 0), max(int(high), 0)
    flat = indices if indices.ndim == 1 else indices.flatten()
    device = flat.device
    out = _launch.zeros(2, dtype=wp.int32, device=device)
    _launch.launch_tiled(
        kernel_reduce.index_extrema,
        dim=[kernel_reduce.blocks_1d(flat.size)],
        inputs=[flat, out],
        block_dim=TILE_1D,
        device=device,
    )
    # The pair is the answer.
    low, high = read_values(out, 0, 2)
    return int(low), int(high)


def nonnegative_index_bound(faces: wp.array[wp.int32]) -> int | None:
    """
    One past the largest index of a non-empty ``faces``, or ``None`` if any is negative.

    The vertex count a pairing of the halfedges goes by where the caller gave none: every
    counting sort by vertex needs one, and a negative index has no bucket.
    """
    # Readback: the bound sizes the buckets.
    low, high = index_extrema(faces)
    return high + 1 if low >= 0 else None


# Faces from which an edge-key set given no vertex count reads one back to home its keys by vertex
# (``edge_key_vertex_bound``), per device. Below it the hashed homes' table stays in cache and the
# read is the larger cost; above it the read pays. CUDA, ``unique_edge_count``: 39 against 59 us on
# 5 k faces, 64 against 76 on 328 k; 92 against 115 us on 871 k, 4.1 against 10.3 ms on lucy's
# 28 M. The CPU's cache is outgrown sooner: 176 against 182 us on 5 k faces, 3.16 against 2.90 ms
# on 70 k.
EDGE_KEY_BOUND_READ_FACES_CUDA = 1 << 19
EDGE_KEY_BOUND_READ_FACES_CPU = 1 << 14


def edge_key_vertex_bound(
    faces: wp.array[wp.int32], n_faces: int, n_vertices: int | None
) -> int | None:
    """
    Vertex count an edge-key set (``kernels/grouping.edge_key_slot``) homes its keys by.

    ``n_vertices`` when the caller gave one; else, from ``EDGE_KEY_BOUND_READ_FACES_CUDA`` /
    ``_CPU`` faces, one past the largest index, read back; else ``None``, every key starting at a
    hashed home. Only a bound for homing: a negative index still reaches the set's own range check.
    """
    cuda = wp.get_device(faces.device).is_cuda
    gate = EDGE_KEY_BOUND_READ_FACES_CUDA if cuda else EDGE_KEY_BOUND_READ_FACES_CPU
    if n_vertices is not None or n_faces < gate:
        return n_vertices
    # Read back: past the cache a key homed by its hash is a random DRAM atomic, and the bound
    # that homes it by vertex sizes the table on the host.
    return index_extrema(faces)[1] + 1


# Face count from which a CUDA device's edge-key set takes its grouped form
# (``kernels/grouping.grouped_edge_arrival``) for a mesh of no more vertices than faces.
_EDGE_KEY_GROUPS_FROM_FACES = 1 << 21


def edge_set_pass(
    kernel: odt.Kernel,
    faces: wp.array[wp.int32],
    n_vertices: int | None,
    inputs: Sequence[object],
    n_tail: int,
    outputs: Callable[[wp.array[wp.uint64]], list[wp.array[Any]]],
) -> list[wp.array[Any]]:
    """
    Run ``kernel`` over ``faces`` with an empty edge-key set, and return its output arrays.

    The set (``kernels/grouping.edge_arrival``) meets every undirected edge with no sort, each
    homed by its ends given a vertex count (``edge_key_vertex_bound``). ``kernel`` is launched over
    ``reduce.spanned_blocks_1d`` blocks and takes the faces, the set's radix, slots a vertex and
    global mask, the faces a block owns, ``inputs``, the set and the arrays ``outputs`` makes of
    ``n_tail`` zeroed 8-byte slots, which share the set's allocation.
    """
    device = faces.device
    n_faces = faces.size // 3
    base = kernel_grouping.EDGE_KEY_RADIX_UNBOUNDED if n_vertices is None else n_vertices
    grouped = (
        n_vertices is not None
        and n_faces >= _EDGE_KEY_GROUPS_FROM_FACES
        and n_vertices <= min(n_faces, (1 << 30) - 2)
        and wp.get_device(device).is_cuda
    )
    width, blocks = kernel_reduce.spanned_blocks_1d(n_faces, device)
    while True:
        if grouped:
            assert n_vertices is not None
            per, capacity, mask = kernel_grouping.edge_key_group_shape(n_faces, n_vertices)
        else:
            per, capacity, mask = kernel_grouping.edge_key_table_shape(n_faces, n_vertices)
        buffer = _launch.zeros(capacity + n_tail, dtype=wp.uint64, device=device)
        table = _launch.view(buffer, 0, capacity)
        results = outputs(_launch.view(buffer, capacity, capacity + n_tail))
        _launch.launch_tiled(
            kernel,
            dim=[blocks],
            inputs=[faces, wp.uint64(base), per, mask, width, *inputs, table, *results],
            block_dim=TILE_1D,
            device=device,
        )
        # Readback: whether some edge had no room, as where a few vertices own most of the edges.
        if not grouped or not read_scalar(table):
            return results
        grouped = False
        del buffer, table, results


# Groups of lower vertices ``winding_verdict`` keeps a balance each of, which the L2 cache holds: a
# group is one vertex on a smaller mesh.
_EDGE_BALANCE_GROUPS = 1 << 20
# Halfedges ``winding_verdict`` lists before it leaves the mesh to its caller.
_UNBALANCED_EDGES_MAX = 1 << 17
# Faces from which ``winding_verdict`` lists the edges of a mesh that does not balance on a CUDA
# device: below, pairing every halfedge costs no more than the list (bunny 0.10 ms either way,
# dragon 0.145 against 0.185). The CPU, which sorts to pair, always lists (0.16-0.65x).
_UNBALANCED_EDGES_FROM_FACES_CUDA = 1 << 21


def winding_verdict(faces: wp.array[wp.int32], *, orienting: bool = False) -> bool | None:
    """
    Whether every edge of two faces is run both ways, read with no halfedge paired.

    The sum of a signed hash an edge is zero on a closed, consistently wound mesh, in one pass. Any
    other mesh sums them by a group of lower vertices, and pairs only the halfedges of the groups
    that do not cancel. ``None``, which costs the one pass, where pairing them all is no dearer: a
    small open mesh on a CUDA device, one with many faces wound the wrong way, or one where a face
    repeats a vertex. ``orienting`` is for a caller that pairs them all unless this is ``True``: on
    a CUDA device it gets the one pass at any size.
    """
    from ordito.kernels import validation as kernel_validation

    device = faces.device
    n_faces = faces.size // 3
    balance = _launch.zeros(4, dtype=wp.int64, device=device)
    _launch.launch_tiled(
        kernel_validation.directed_edge_balance,
        dim=[kernel_reduce.blocks_1d(n_faces)],
        inputs=[faces, balance],
        block_dim=TILE_1D,
        device=device,
    )
    # Readback: the sum is the verdict of a closed mesh, and the index sizes the groups' table.
    total, highest, alike, repeats = read_values(balance, 0, 4)
    if total == 0 and not repeats:
        return True
    few = orienting or n_faces < _UNBALANCED_EDGES_FROM_FACES_CUDA
    if alike or repeats or (few and wp.get_device(device).is_cuda):
        return None
    bound = int(highest) + 1
    shift = max(0, (bound - 1).bit_length() - _EDGE_BALANCE_GROUPS.bit_length() + 1)
    capacity = min(3 * n_faces, _UNBALANCED_EDGES_MAX)
    balances, counts = _launch.carve_typed(
        ((wp.int64, ((bound - 1) >> shift) + 1), (wp.int32, 2)), device, zeroed=True
    )
    keys, order = _launch.sort_buffers(capacity, wp.uint64, device)
    _launch.launch(
        kernel_validation.edge_group_balances,
        dim=n_faces,
        inputs=[faces, shift, balances],
        device=device,
    )
    _launch.launch(
        kernel_validation.list_unbalanced_edges,
        dim=n_faces,
        inputs=[faces, shift, balances, counts, _launch.view(keys, 0, capacity)],
        device=device,
    )
    # Readback: the count sizes the sort.
    count = int(read_scalar(counts, 0))
    if count > capacity:
        return None
    _launch.radix_sort_pairs(keys, order, count, end_bit=33 + (bound - 1).bit_length())
    violation = _launch.view(counts, 1, 2)
    _launch.launch(
        kernel_validation.listed_pair_winding_violation,
        dim=count,
        inputs=[keys, count, violation],
        device=device,
    )
    # Readback: the verdict.
    return int(read_scalar(violation)) == 0


def sum_unique_edge_lengths(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], target: float | None = None
) -> tuple[float, float, int]:
    """
    ``(sum, count, code)`` of the distinct edges' lengths in one pass, summed in arrival order.

    With a ``target`` the sum is of the lengths' squared differences from it. ``code`` is the worst
    ``kernels/edges.face_index_range_code``, whose faces are left out.
    """
    from ordito.kernels import edges as kernel_edges

    (totals,) = edge_set_pass(
        kernel_edges.unique_edge_length_sum,
        faces,
        vertices.size,
        [vertices, target is not None, target or 0.0],
        3,
        lambda tail: [_launch.view_as(tail, wp.float64)],
    )
    # Readback: the totals are the callers' host answer.
    total, count, code = read_values(totals, 0, 3)
    return total, count, int(code)


def checked_index_bound(
    low: int, high: int, name: str, bound: int | None = None, bound_name: str = ""
) -> int:
    """
    Return the exclusive bound of an index buffer from its extrema, raising if one is out of range.

    The decision every inferred radix or bound check shares, from the pair
    [`index_extrema`][ordito._common.index_extrema] returns (or one a caller reduced into its own
    buffer): a negative ``low`` raises, then a given ``bound`` is checked against ``high`` and
    returned; without one the bound is ``high + 1``.

    Parameters
    ----------
    low
        The buffer's minimum, or ``min(0, minimum)``.
    high
        The buffer's maximum, or ``max(0, maximum)``.
    name
        What the indices are, as the error message names them (``"faces"``).
    bound
        Exclusive bound every index must stay under, or ``None`` to infer it.
    bound_name
        What ``bound`` is, as the error message names it (``"n_vertices"``).

    Returns
    -------
    int
        ``bound`` when given, else ``high + 1``.

    Raises
    ------
    ValueError
        If ``low`` is negative, or ``bound`` is given and ``high`` reaches it.
    """
    if low < 0:
        raise ValueError(f"{name} must be non-negative, got a minimum of {low}")
    if bound is None:
        return high + 1
    if high >= bound:
        raise ValueError(f"{name} must be less than {bound_name} {bound}, got a maximum of {high}")
    return bound


def raise_twin_defects(defect_counts: Sequence[int]) -> None:
    """
    Raise ``halfedge.halfedge_twins``' two rejections from its read-back defect counts.

    Shared by the pairing's own read and by every caller that took the counts through its
    ``defect_counts`` keyword and read them with its own values.
    """
    n_nonmanifold, n_misoriented = (int(count) for count in defect_counts[:2])
    if n_nonmanifold > 0:
        raise ValueError(
            f"halfedge_twins requires an edge-manifold mesh: {n_nonmanifold} edge(s) are shared by "
            f"three or more faces."
        )
    if n_misoriented > 0:
        raise ValueError(
            f"halfedge_twins requires a consistently wound mesh: {n_misoriented} edge(s) are "
            f"traversed in the same direction by both of their halfedges, so those two halfedges "
            f"are not opposites of each other. Run make_winding_consistent first; a non-orientable "
            f"surface has no consistent winding and no halfedge twin table at all."
        )


def require_indices_below(
    indices: odt.ArrayNdInt, bound: int, prefix: str, suffix: str = ""
) -> None:
    """
    Raise if any entry of the non-empty ``indices`` falls outside ``[0, bound)``.

    One [`index_extrema`][ordito._common.index_extrema] on the path that does not raise; the
    message quotes the exact range, so the error path re-measures it with ``reduce.minmax``:
    ``f"{prefix} [0, {bound}){suffix}, got a range of [{low}, {high}]"``.

    Parameters
    ----------
    indices
        Non-empty index buffer of any rank.
    bound
        Exclusive upper bound every entry must stay under.
    prefix
        Message text before the interval.
    suffix
        Message text after the interval.

    Raises
    ------
    ValueError
        If any entry is negative or ``>= bound``.
    """
    low, high = index_extrema(indices)
    if low < 0 or high >= bound:
        # The range the message quotes.
        low, high = od.reduce.minmax(cast(odt.ScalarArray, indices))
        raise ValueError(f"{prefix} [0, {bound}){suffix}, got a range of [{low}, {high}]")


def _detached(value: T) -> T:
    """Copy ``value`` when it is a view, so a vector or matrix element outlives the next read."""
    return value.copy() if isinstance(value, np.ndarray) else value


def scan_count(flags: wp.array[Any]) -> int:
    """
    Scan integer ``flags`` inclusively in place and return their total: one tail readback.

    An inclusive scan of ``0`` / ``1`` flags (or counts) ends at their sum, so the one 4-byte read
    of [`read_scalar`][ordito._common.read_scalar] sizes the outputs where a reduction would read
    the whole array. Applied to the ``tail`` of [`offsets_buffer`][ordito._common.offsets_buffer]
    it turns the counts written there into total-terminated offsets and returns the total. An empty
    array totals 0.
    """
    if flags.size == 0:
        return 0
    _launch.array_scan(flags, out_array=flags, inclusive=True)
    return int(read_scalar(flags))


def count_rows_scanned(rows: wp.array[wp.int32], counts: wp.array[wp.int32]) -> None:
    """
    Count how often ``rows`` names each row into the zeroed ``counts``, and scan them in place.

    The inclusive scan leaves each row's end. Over the entries from 2 on of a zeroed buffer it
    makes the starts ``kernels/array.claim_row_slot`` advances to the offsets; the total is
    ``rows.size``, known on the host, so nothing is read back.
    """
    # Lazy: a module most of what loads this one never reaches.
    from ordito.kernels import scatter as kernel_scatter

    _launch.launch(
        kernel_scatter.count_occurrences, dim=rows.size, inputs=[rows, counts], device=rows.device
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)


# Halfedges from which a CUDA mesh's edge keys are sorted by buckets, not by radix.
EDGE_BUCKETS_FROM_HALFEDGES = 1 << 19

# Halfedges past which the buckets leave the L2 cache, so that a mesh in no index order scatters
# them slower than the radix sort streams its digits.
_EDGE_BUCKETS_ORDERED_FROM_HALFEDGES = 1 << 23


def bucket_sorted_edge_keys(
    faces: wp.array[wp.int32],
    n_vertices: int | None,
    keys: wp.array[wp.uint64],
    order: wp.array[wp.int32],
    radix: int | None = None,
) -> bool:
    """
    Write the sorted edge keys of ``faces`` and their halfedges, or return ``False`` untouched.

    What ``kernels/adjacency.face_edge_keys_and_order`` and a radix sort leave in the leading halves
    of ``sort_buffers``' pair, from a counting sort by the edges' higher ends and a rank within
    each, on a large CUDA mesh. ``False`` where that would not pay or an index is not in
    ``[0, n_vertices)``; the upper halves are scratch either way. A missing ``n_vertices`` is read
    off ``faces``. The keys pack against ``radix``, ``n_vertices`` unless given.
    """
    n = faces.size // 3 * 3
    if n < EDGE_BUCKETS_FROM_HALFEDGES or not wp.get_device(faces.device).is_cuda:
        return False
    if n_vertices is None:
        n_vertices = nonnegative_index_bound(faces)
    if n_vertices is None or not 0 < n_vertices <= n - 3:
        return False
    # Imported on first use, so importing ``_common`` builds no adjacency kernels.
    from ordito.kernels import adjacency as kernel_adjacency

    device = faces.device
    counters = _launch.view(order, n, n + n_vertices + 3)
    counters.zero_()
    ends = _launch.view(counters, 0, n_vertices + 1)
    findings = _launch.view(counters, n_vertices + 1, n_vertices + 3)
    buckets = _launch.alias(keys, wp.vec2i, 8 * n, n)
    if not _fill_edge_buckets(faces, n_vertices, ends, findings, buckets, check_first=True):
        return False
    _launch.launch(
        kernel_adjacency.bucketed_edge_ranks,
        dim=n,
        inputs=[faces, ends, buckets, wp.uint64(radix or n_vertices)],
        outputs=[keys, order],
        device=device,
    )
    return True


def _fill_edge_buckets(
    faces: wp.array[wp.int32],
    n_vertices: int,
    ends: wp.array[wp.int32],
    findings: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    *,
    check_first: bool,
) -> bool:
    """
    Gather every halfedge of ``faces`` into its edge's higher end's bucket, for a CUDA mesh.

    ``buckets`` takes ``(lower end, halfedge)`` rows and the zeroed ``(n_vertices + 1,)`` ``ends``
    the buckets' ends. ``findings[0]``, zeroed too, is raised by a bucket over
    ``kernels/adjacency.EDGE_BUCKET_LIMIT`` or an index out of range, and the buckets are then left
    unwritten. It is read here with ``check_first`` or on a mesh past the cache, returning ``False``
    where it is raised or where such a mesh is in no index order.
    """
    from ordito.kernels import adjacency as kernel_adjacency

    device = faces.device
    n = faces.size // 3 * 3
    _launch.launch(
        kernel_adjacency.count_edge_buckets_by_end,
        dim=n // 3,
        inputs=[faces, n_vertices, ends, findings],
        device=device,
    )
    past_cache = n > _EDGE_BUCKETS_ORDERED_FROM_HALFEDGES
    if check_first or past_cache:
        # Readback: whether every bucket is short and every index in range, and, on a mesh past the
        # cache, whether its faces follow its vertices' order.
        unfit, far = read_values(findings, 0, 2)
        sampled = n // 3 // int(kernel_adjacency.EDGE_ORDER_STRIDE)
        if unfit or (past_cache and 4 * far > sampled):
            return False
    starts = _launch.view(ends, 1, n_vertices + 1)
    _launch.array_scan(starts, out_array=starts, inclusive=True)
    _launch.launch(
        kernel_adjacency.scatter_edges_by_end,
        dim=n,
        inputs=[faces, findings, ends],
        outputs=[buckets],
        device=device,
    )
    return True


class EdgeBuckets(NamedTuple):
    """A mesh's distinct edges in the buckets of their higher ends (``bucket_unique_edges``)."""

    ends: wp.array[wp.int32]
    """``(n_vertices + 1,)`` end of every vertex's bucket."""
    buckets: wp.array[wp.vec2i]
    """``(3 * n_faces,)`` rows ``(lower end, halfedge)``, one of every edge marked."""
    edges: wp.array[wp.int32]
    """``(n_vertices + 1,)`` first edge of every bucket, in ascending key order."""
    n_edges: int
    """The number of marked edges."""


def face_neighbor_lists(
    faces: wp.array[wp.int32], n_vertices: int
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Return ``(neighbors, offsets)``: every vertex's neighbours along the faces' edges, ascending.

    To the bit ``edges.edges_unique`` and ``graph.edges_to_neighbor_lists(sort_rows=True)`` over it,
    with the indices trusted as at ``validate=False``. On CUDA no edge is numbered: each vertex's
    corners name its neighbours, which it sorts in registers. The CPU, and a mesh with a hub, take
    those two functions.
    """
    if faces.size > 0 and n_vertices > 0 and wp.get_device(faces.device).is_cuda:
        lists = _corner_neighbor_lists(faces, n_vertices)
        if lists is not None:
            return lists
    edges, _ = od.edges.edges_unique(faces, n_vertices=n_vertices, validate=False)
    return od.graph.edges_to_neighbor_lists(n_vertices, edges, validate=False, sort_rows=True)


def _corner_neighbor_lists(  # cuda only
    faces: wp.array[wp.int32], n_vertices: int
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]] | None:
    """``face_neighbor_lists`` from each vertex's corners; ``None`` for one of too many."""
    # Lazy: a module most of what loads this one never reaches.
    from ordito.kernels.algorithms import corner_rings as kernel_corner_rings

    device = faces.device
    # ``kernels/array.claim_row_slot``'s offsets of the corners, the rows' own, and the flag beside
    # their total.
    buffer = _launch.zeros(2 * n_vertices + 4, dtype=wp.int32, device=device)
    claims = _launch.view(buffer, 0, n_vertices + 2)
    corner_counts = _launch.view(buffer, 2, n_vertices + 2)
    offsets = _launch.view(buffer, n_vertices + 2, 2 * n_vertices + 3)
    counts = _launch.view(buffer, n_vertices + 3, 2 * n_vertices + 3)
    count_rows_scanned(faces, corner_counts)
    links = _launch.empty(faces.size, dtype=wp.vec2i, device=device)
    _launch.launch(
        kernel_corner_rings.scatter_corner_links,
        dim=faces.size,
        inputs=[faces, claims, links],
        device=device,
    )
    ends = _launch.view_as(links, wp.int32)
    _launch.launch(
        kernel_corner_rings.order_corner_links,
        dim=n_vertices,
        inputs=[claims, ends],
        outputs=[counts, _launch.view(buffer, 2 * n_vertices + 3, 2 * n_vertices + 4)],
        device=device,
    )
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    # Host readback: the total sizes the lists, and whether a vertex had too many corners rides
    # along.
    total, too_long = read_values(buffer, 2 * n_vertices + 2, 2)
    if too_long:
        return None
    neighbors = _launch.empty(int(total), dtype=wp.int32, device=device)
    _launch.launch(
        kernel_corner_rings.emit_neighbor_rows,
        dim=n_vertices,
        inputs=[claims, ends, offsets],
        outputs=[neighbors],
        device=device,
    )
    return neighbors, offsets


def bucket_unique_edges(
    faces: wp.array[wp.int32], n_vertices: int | None, exact: int = 0
) -> EdgeBuckets | None:
    """
    Return the distinct edges of ``faces`` numbered by ascending key without a sort, or ``None``.

    The numbering is a sort of the packed edge keys': by higher end, then lower. With ``exact`` only
    the edges of that many halfedges are marked and numbered. ``None`` on the CPU, for no vertex
    count or one past the halfedges', a vertex on too many edges, an index out of range, and a
    large mesh in no index order: those are the radix sort's.
    """
    n = faces.size // 3 * 3
    if n_vertices is None or not 0 < n_vertices <= n or not wp.get_device(faces.device).is_cuda:
        return None
    device = faces.device
    # The edges' scan ends beside the findings, for one read of both.
    buffer = _launch.zeros(2 * n_vertices + 4, dtype=wp.int32, device=device)
    edges = _launch.view(buffer, 0, n_vertices + 1)
    findings = _launch.view(buffer, n_vertices + 1, n_vertices + 3)
    ends = _launch.view(buffer, n_vertices + 3, 2 * n_vertices + 4)
    buckets = _launch.empty(n, dtype=wp.vec2i, device=device)
    if not mark_edge_buckets(faces, n_vertices, ends, findings, buckets, edges, exact):
        return None
    # Host readback: the count sizes the caller's tables, and whether the buckets do rides along.
    count, unfit = read_values(buffer, n_vertices, 2)
    return None if unfit else EdgeBuckets(ends, buckets, edges, int(count))


def mark_edge_buckets(
    faces: wp.array[wp.int32],
    n_vertices: int,
    ends: wp.array[wp.int32],
    findings: wp.array[wp.int32],
    buckets: wp.array[wp.vec2i],
    edges: wp.array[wp.int32],
    exact: int = 0,
    *,
    check_first: bool = False,
) -> bool:
    """
    Write ``EdgeBuckets``' tables for a CUDA mesh, over zeroed ``ends``, ``findings`` and ``edges``.

    ``edges`` ends in the edge count. ``findings[0]`` is left raised, and nothing marked, where the
    buckets will not do; ``False`` is returned where that is known without a readback of its own, or
    with ``check_first`` wherever it is so, by one (``_fill_edge_buckets``), and the edges are then
    the radix sort's.
    """
    if not _fill_edge_buckets(faces, n_vertices, ends, findings, buckets, check_first=check_first):
        return False
    from ordito.kernels import adjacency as kernel_adjacency

    _launch.launch(
        kernel_adjacency.mark_bucketed_edges,
        dim=faces.size // 3 * 3,
        inputs=[faces, ends, findings, exact, buckets, edges],
        device=faces.device,
    )
    counted = _launch.view(edges, 1, n_vertices + 1)
    _launch.array_scan(counted, out_array=counted, inclusive=True)
    return True


def sort_row_keys(
    keys: wp.array[wp.uint64], order: wp.array[wp.int32], count: int, n_rows: int, n_cols: int
) -> None:
    """
    Sort ``count`` ``kernels/array.csr_key``s with their payload, as a radix sort does.

    ``keys`` and ``order`` are ``sort_buffers``' pair. Many keys on a CUDA device, few to a row and
    their payload ascending, take a counting sort by row and a rank within each.
    """
    if _rank_row_keys(keys, order, count, n_rows, n_cols):
        return
    _launch.radix_sort_pairs(
        keys, order, count=count, end_bit=_launch.key_bits(n_rows * n_cols + 1)
    )


def _rank_row_keys(
    keys: wp.array[wp.uint64], order: wp.array[wp.int32], count: int, n_rows: int, n_cols: int
) -> bool:
    """
    ``sort_row_keys``' counting sort; ``False``, the keys untouched, where it does not pay.

    A row past ``SORT_NETWORK_WIDTH`` keys is ranked each against all, so rows longer than that on
    average keep the radix sort: over 65 536 to 1 M rows of 4-16 keys this one took 0.57-0.91x of
    it, of 24 keys 1.27-1.75x and of 49 keys 2.3-4.6x.
    """
    device = keys.device
    if (
        count < EDGE_BUCKETS_FROM_HALFEDGES
        or count > int(kernel_array.SORT_NETWORK_WIDTH) * n_rows
        or not 0 < n_rows <= count - 4
        or not wp.get_device(device).is_cuda
    ):
        return False
    counters = _launch.view(order, count, count + n_rows + 4)
    counters.zero_()
    findings = _launch.view(counters, n_rows + 2, n_rows + 4)
    _launch.launch(
        kernel_array.count_keys_by_row,
        dim=count,
        inputs=[keys, order, count, n_rows, wp.uint64(n_cols), counters, findings],
        device=device,
    )
    # Readback: the sentinels, whose order is arrival's, whether the rows and the payload will do,
    # and, past the cache, whether the keys come in their rows' order.
    sentinels, unfit, far = read_values(counters, n_rows + 1, 3)
    if (
        unfit
        or (sentinels and is_deterministic())
        or (
            count > _EDGE_BUCKETS_ORDERED_FROM_HALFEDGES
            and 4 * far > count // int(kernel_array.KEY_ROW_STRIDE)
        )
    ):
        return False
    starts = _launch.view(counters, 1, n_rows + 2)
    _launch.array_scan(starts, out_array=starts, inclusive=True)
    entries = _launch.alias(keys, wp.vec2i, 8 * count, count)
    _launch.launch(
        kernel_array.scatter_keys_by_row,
        dim=count,
        inputs=[keys, order, n_rows, wp.uint64(n_cols), counters],
        outputs=[entries],
        device=device,
    )
    _launch.launch(
        kernel_array.sort_rows_of_keys,
        dim=count,
        inputs=[counters, entries, n_rows, wp.uint64(n_cols)],
        outputs=[keys, order],
        device=device,
    )
    return True


# Entries from which a CUDA device builds a CSR row by row (``csr_by_rows``), and the most of them a
# row may hold on average, since each row's entries are ordered in place. New/old of
# ``edges_to_csr`` / ``index_sparse`` / ``csr_transpose`` / ``csr_from_triplets``: 0.74 / 0.74 / - /
# 0.77 at 0.7 M entries, 0.57 / 0.73 / 0.74 / 0.50 on ``dragon``, 0.23 / 0.34 / 0.38 / 0.28 on
# ``lucy``; 0.85-0.98 below the gate, which is not worth the readbacks there. A scrambled mesh gains
# less, and one of eight million faces or more pays 1.06-1.16x: the counting pass that finds it so.
_CSR_BY_ROWS_FROM_ENTRIES = 1 << 19
_CSR_BY_ROWS_MEAN_ROW = 8


# When a product's rows too wide for one thread are walked a warp each (``_wide_rows_pay``): none of
# them longer than this many contributions, or than this share of the product's, and from this many
# contributions in all wherever they are not a few among many.
_WIDE_ROW_TERMS = 1 << 14
_WIDE_ROW_SHARE = 1000
_WIDE_ROWS_FROM_TERMS = 12_000_000


def summed_rows(
    kernels: RowProductKernels,
    slots: int,
    terms: object,
    n_rows: int,
    n_cols: int,
    pool_slots: int,
    budget: int,
    device: wp.DeviceLike,
    dtype: Any = None,
) -> odt.BsrMatrix[Any] | None:
    """
    Sum each row of a sparse product in the thread that walks it.

    ``kernels`` are the product's of ``kernels/algorithms/row_products``, ``slots`` the columns a
    thread holds, ``terms`` the struct they walk, and ``pool_slots`` a guess at the entries of the
    result: a product of more is formed twice. The entries are stored as ``dtype`` where that is not
    the type they are summed in. They are the keyed assembly's bit for bit, its
    arrays exactly sized. ``None`` where the listed rows are the keys': one is too wide for their
    pass, the contributions number more than ``budget``, or ``_wide_rows_pay`` says so.
    """
    from ordito.kernels.algorithms import row_products as kernel_row_products

    if n_rows * slots > INT32_MAX:
        # The pool's cursor could wrap; the listed rows' share is under ``budget``.
        return None
    pool_slots = min(pool_slots, n_rows * slots)
    lanes = kernel_row_products.WIDE_LANES if wp.get_device(device).is_cuda else 1
    counts, listed, starts = _launch.carve(wp.int32, (n_rows, n_rows, n_rows), device)
    while True:
        # The row bounds, then the tally.
        offsets = _launch.zeros(
            n_rows + 1 + kernel_row_products.TALLY_SIZE, dtype=wp.int32, device=device
        )
        bounds = _launch.view(offsets, 1, n_rows + 1)
        tally = _launch.view(offsets, n_rows + 1, n_rows + 1 + kernel_row_products.TALLY_SIZE)
        pool_columns, pool_values = _launch.carve_typed(
            ((wp.int32, pool_slots), (kernels.dtype, pool_slots)), device
        )
        _launch.launch(
            kernels.rows[slots],
            dim=_launch.whole_blocks(n_rows, 32),
            inputs=[terms, wp.int32(n_rows), tally],
            outputs=[counts, starts, listed, pool_columns, pool_values],
            device=device,
        )
        _launch.array_scan(counts, out_array=bounds, inclusive=True)
        # Readback: the count sizes the matrix, and the list's length the listed rows' launch.
        nnz, n_listed, _, _ = read_values(offsets, n_rows, 1 + kernel_row_products.TALLY_SIZE)
        if n_listed:
            counted = _launch.zeros(kernel_row_products.TERMS_SIZE, dtype=wp.int64, device=device)
            _launch.launch(
                kernels.row_terms,
                dim=n_rows,
                inputs=[terms, starts],
                outputs=[counted],
                device=device,
            )
            # Readback: whether the listed rows are walked or left to the keys.
            total, total_listed, longest = read_values(counted, 0, kernel_row_products.TERMS_SIZE)
            if total > budget or (lanes > 1 and not _wide_rows_pay(total, total_listed, longest)):
                return None
            _launch.launch(
                kernels.wide_rows[lanes],
                dim=n_listed * lanes,
                inputs=[terms, listed, tally],
                outputs=[counts, starts, pool_columns, pool_values],
                device=device,
            )
            _launch.array_scan(counts, out_array=bounds, inclusive=True)
            # Readback: the count with the listed rows' entries, and whether one is the keys'.
            nnz, _, _, too_wide = read_values(offsets, n_rows, 1 + kernel_row_products.TALLY_SIZE)
            if too_wide:
                return None
        if nnz <= pool_slots:
            break
        pool_slots = nnz
    if dtype is None:
        dtype = kernels.dtype
    columns, values = _launch.carve_typed(((wp.int32, nnz), (dtype, nnz)), device)
    row_offsets = _launch.view(offsets, 0, n_rows + 1)
    _launch.launch(
        kernel_row_products.GATHER_ROWS[kernels.dtype, dtype],
        dim=_launch.whole_blocks(n_rows, lanes),
        inputs=[row_offsets, starts, pool_columns, pool_values, wp.int32(n_rows), wp.int32(lanes)],
        outputs=[columns, values],
        device=device,
    )
    return od.array.bsr_from_csr(n_rows, n_cols, row_offsets, columns, values, nnz=nnz)


def _wide_rows_pay(total: int, listed: int, longest: int) -> bool:
    """
    Whether a product's listed rows are walked by a warp each, or the whole of it sorted by key.

    A warp takes about 0.3 us a contribution, so its longest row bounds the launch, and a sort about
    0.3 ns, or 0.2 ns while the keys stay in cache, where the walks only pay as a few rows' among
    many. Over the products of 5 hierarchies (dragon, lucy; whole, and with 50 % and 1 % of the
    vertices pinned at random) the choice is within 0.4 ms of the faster, or 0.1x.
    """
    if longest > min(total // _WIDE_ROW_SHARE, _WIDE_ROW_TERMS):
        return False
    return total >= _WIDE_ROWS_FROM_TERMS or 8 * listed <= total


def csr_by_rows(
    n_rows: int,
    count: int,
    dtype: type,
    device: wp.DeviceLike,
    launch_count: Callable[[wp.array[wp.int32], wp.array[wp.int32]], None],
    launch_scatter: Callable[[wp.array[wp.int32], wp.array[wp.int32], wp.array[Any]], None],
    sum_repeats: bool = True,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[Any]] | None:
    """
    Return the CSR arrays of ``count`` entries with no sort of keys, or ``None`` where one is due.

    ``launch_count(offsets, findings)`` and ``launch_scatter(offsets, columns, values)`` launch the
    producer's two passes (``kernels/array.count_csr_entries`` and ``scatter_csr_entries``, whose
    outputs these are); then each row is ordered in place by column and value, and entries sharing
    a row and a column are summed, unless ``sum_repeats`` is off. ``None`` on the CPU, for few
    entries, blocks, long rows, and a large table whose entries come in no row order: those are the
    radix sort's.
    """
    if not _csr_goes_by_rows(n_rows, count, dtype, device):
        return None
    # ``kernels/array.claim_row_slot``'s offsets, and the findings after them.
    buffer = _launch.zeros(n_rows + 4, dtype=wp.int32, device=device)
    claims = _launch.view(buffer, 0, n_rows + 2)
    findings = _launch.view(buffer, n_rows + 2, n_rows + 4)
    launch_count(claims, findings)
    # Readback: whether the rows are short and, past the cache, the entries in their order.
    unfit, far = read_values(findings, 0, 2)
    if unfit or (
        count > _EDGE_BUCKETS_ORDERED_FROM_HALFEDGES
        and 4 * far > count // int(kernel_array.KEY_ROW_STRIDE)
    ):
        return None
    _launch.array_scan(claims, out_array=claims, inclusive=True)
    columns = _launch.empty(count, dtype=wp.int32, device=device)
    values = _launch.empty(count, dtype=dtype, device=device)
    launch_scatter(claims, columns, values)
    offsets = _launch.view(buffer, 0, n_rows + 1)
    _launch.launch(
        kernel_array.SORT_CSR_ROWS[dtype],
        dim=n_rows,
        inputs=[offsets, columns, values, findings],
        device=device,
    )
    # Readback: whether any row repeats a column, which takes a second pair of tables to sum.
    if not sum_repeats or not read_scalar(findings, 0):
        return offsets, columns, values
    merged_offsets = _launch.zeros(n_rows + 1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_array.count_distinct_columns,
        dim=n_rows,
        inputs=[offsets, columns, merged_offsets],
        device=device,
    )
    n_entries = scan_count(merged_offsets)
    merged_columns = _launch.empty(n_entries, dtype=wp.int32, device=device)
    merged_values = _launch.empty(n_entries, dtype=dtype, device=device)
    _launch.launch(
        kernel_array.MERGE_CSR_ROWS[dtype],
        dim=n_rows,
        inputs=[offsets, columns, values, merged_offsets, merged_columns, merged_values],
        device=device,
    )
    return merged_offsets, merged_columns, merged_values


def _csr_goes_by_rows(n_rows: int, count: int, dtype: type, device: wp.DeviceLike) -> bool:
    """Whether ``csr_by_rows`` takes a table of ``count`` entries at all."""
    return (
        _CSR_BY_ROWS_FROM_ENTRIES <= count <= _CSR_BY_ROWS_MEAN_ROW * n_rows
        and wp.get_device(device).is_cuda
        and dtype in kernel_array.CSR_SCALAR_DTYPES
    )


def csr_table_by_rows(
    n_rows: int,
    n_cols: int,
    layout: int,
    table: odt.ArrayNdInt32,
    cols: odt.ArrayNdInt32 | None,
    width: int,
    values: wp.array[Any] | None,
    dtype: type,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32], wp.array[Any]] | None:
    """
    Return ``csr_by_rows`` of a table of entries in one of ``kernels/array.csr_entry``'s layouts.

    ``table`` is its rows, index rows or edges, ``cols`` the first's columns. With no ``values``
    every entry is one.
    """
    device = table.device
    if not _csr_goes_by_rows(n_rows, table.size, dtype, device):
        return None
    rows = table.flatten()
    entries = [layout, rows, None if cols is None else cols.flatten(), width, n_rows, n_cols]

    def count(offsets: wp.array[wp.int32], findings: wp.array[wp.int32]) -> None:
        _launch.launch(
            kernel_array.count_csr_entries,
            dim=rows.size,
            inputs=[*entries, offsets, findings],
            device=device,
        )

    def scatter(
        offsets: wp.array[wp.int32], columns: wp.array[wp.int32], out_values: wp.array[Any]
    ) -> None:
        _launch.launch(
            kernel_array.SCATTER_CSR_ENTRIES[dtype],
            dim=rows.size,
            inputs=[*entries, values, dtype(1), offsets, columns, out_values],
            device=device,
        )

    return csr_by_rows(n_rows, rows.size, dtype, device, count, scatter)


def scan_count_checked(offsets: wp.array[wp.int32], what: str) -> int:
    """
    Scan the counts in ``offsets[1:-1]`` in place and return their total, refusing a wrapped scan.

    ``offsets`` is ``(n + 2,)`` and zeroed but for the counts: a leading zero, the ``n`` counts,
    and a trailing slot that ``kernels/array.flag_wrapped_scan`` sets when the ``int32`` scan
    wrapped, read back with the total in one copy. A total past ``2**32`` wraps all the way round
    to a small positive count, so its sign alone does not tell. ``offsets[: n + 1]`` are then the
    total-terminated offsets. Use it, not [`scan_count`][ordito._common.scan_count], wherever the
    counts are per-row products that can pass ``2**31`` and the total sizes a buffer.

    Raises
    ------
    ValueError
        If the counts sum past ``2**31 - 1``; the message names ``what``.
    """
    n = offsets.size - 2
    counts = _launch.view(offsets, 1, n + 1)
    _launch.array_scan(counts, out_array=counts, inclusive=True)
    _launch.launch(
        kernel_array.flag_wrapped_scan,
        dim=n,
        inputs=[counts, _launch.view(offsets, n + 1, n + 2)],
        device=offsets.device,
    )
    # Host readback: only the device knows the scan total, and the caller sizes buffers from it.
    total, wrapped = read_values(offsets, n, 2)
    if wrapped:
        raise ValueError(
            f"{what} has more entries than int32 indices address; process a coarser mesh or "
            "smaller pieces"
        )
    return int(total)


def offsets_buffer(n: int, device: wp.DeviceLike) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Allocate zeroed ``(n + 1,)`` offsets and return them with their tail view ``offsets[1:]``.

    A producer writes its ``n`` counts into the tail; scanning the tail in place
    ([`scan_count`][ordito._common.scan_count]) then leaves the total-terminated offsets, the
    leading zero being the first one, with no separate count buffer. ``n`` must be positive.
    """
    # Declined (2026-11-13): zeroing only the leading slot, as ``array.counts_to_offsets`` does on
    # long buffers. The whole memset is ~34 us at 28 M entries on CUDA and 0.2 ms on the CPU over
    # dragon's 437 k points, where its ``query_ball`` takes 2.4 s (0.01 %): the per-query count
    # passes filling these tails dwarf it.
    offsets = _launch.zeros(n + 1, dtype=wp.int32, device=device)
    return offsets, _launch.view(offsets, 1, n + 1)


def staging_pool(
    n_walks: int, points_per_walk: int, device: wp.DeviceLike
) -> tuple[wp.array[wp.vec3], wp.array[wp.int32]]:
    """
    Allocate the pool a serial walk's counting pass stages its points in, and its chunk links.

    The walk-once form of a counting pass and a writing pass over the same serial walks: the
    counting pass stages each walk's points (``kernels/array.stage_point``) and the writing pass
    copies them (``copy_staged``), walking again only a walk the pool ran out on. The walks share
    the pool, so ``points_per_walk`` sizes the total (``n_walks`` times it, at most
    ``STAGED_POINTS``), in one allocation; the links' last slot, the chunk counter, starts past the
    walks' own first chunks. Returns ``(staged_points, staged_next)`` as the kernels take them.
    """
    chunk = int(kernel_array.STAGED_CHUNK)
    n_chunks = min(n_walks * -(-points_per_walk // chunk), STAGED_POINTS // chunk)
    staged_next, points = _launch.carve_typed(
        ((wp.int32, n_chunks + 1), (wp.vec3, n_chunks * chunk)), device
    )
    _launch.fill_(_launch.view(staged_next, n_chunks, n_chunks + 1), min(n_walks, n_chunks))
    return points, staged_next


# The most points one call stages (12 MiB), however many walks: what it does not hold is walked
# twice, as every walk was before the pool. Its own size is the peak memory it adds
# (``geodesic_walk.descend_field``: 4 096 paths on a sphere of 82 k faces, 12.7 -> 25 MiB).
STAGED_POINTS = 1 << 20


def space_filling_order(
    points: wp.array[wp.vec3], curve: int = int(kernel_array.CURVE_HILBERT)
) -> wp.array[wp.int32]:
    """
    Return ``(n,)`` the points' indices in order along ``curve`` over their bounding box.

    The core of [`points.space_filling_order`][ordito.points.space_filling_order], with ``curve``
    already resolved and ``points`` non-empty, for the callers below ``points``
    ([`search_order`][ordito._common.search_order], ``geodesic_walk``, ``visibility``'s
    point-major occlusion): one implementation, the public function only validating.
    ``curve`` is ``kernels/array.CURVE_HILBERT`` or ``CURVE_MORTON``. A launch over the points in
    Hilbert order puts a compact patch in each block: a block-local iteration then carries a value
    across the patch (``geodesic_walk``'s shortest-edge tree). One box reduction, one key pass and
    a 30-bit radix sort, with no readback.
    """
    device = points.device
    n = points.size
    corners = _launch.full(6, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_chunked,
        dim=kernel_reduce.chunks_1d(n),
        inputs=[points, corners],
        device=device,
    )
    keys, order = _launch.carve(wp.int32, (2 * n, 2 * n), device)
    _launch.launch(
        kernel_array.point_curve_keys,
        dim=n,
        inputs=[points, corners, curve, keys, order],
        device=device,
    )
    _launch.radix_sort_pairs(keys, order, count=n, end_bit=30)
    return _launch.view(order, 0, n)


def robust_curve_order(points: wp.array[wp.vec3], *, even: bool = False) -> wp.array[wp.int32]:
    """
    Return ``(n,)`` the points' indices along a Hilbert curve, however unevenly they are spread.

    [`space_filling_order`][ordito._common.space_filling_order] over a lattice placed by quantiles
    of the points' coordinates (``kernels/array.CURVE_QUANTILES``) rather than by their box, so
    that outliers do not leave most of the points in a few cells of it, in no order. It needs no
    box, and no readback.

    By default the planes stand evenly over the bulk of the points, and what lies past it is
    squashed into the outer layers: the order for work shared by a block of neighbours, whose
    common box should be a cube. With ``even`` they stand at the quantiles themselves, so that a
    clump is ordered as finely as the rest: the order for runs of points, whose boxes may be long.
    """
    return _launch.view(_robust_curve_keys(points, even)[1], 0, points.size)


def _robust_curve_keys(
    points: wp.array[wp.vec3], even: bool
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """[`robust_curve_order`][ordito._common.robust_curve_order]'s sort, ``(2 * n,)`` buffers."""
    n = points.size
    device = points.device
    keys, order = _launch.sort_buffers(n, wp.int32, device)
    _launch.launch(
        kernel_array.point_quantile_curve_keys,
        dim=n,
        inputs=[points, axis_quantiles(points), wp.int32(even)],
        outputs=[keys, order],
        device=device,
    )
    _launch.radix_sort_pairs(keys, order, count=n, end_bit=30)
    return keys, order


def axis_quantiles(points: wp.array[wp.vec3]) -> odt.Array2dFloat32:
    """
    Return ``(3, CURVE_QUANTILES)`` ascending samples of each coordinate, left on the device.

    What ``kernels/array.trimmed_curve_code`` places a lattice by. ``points`` must be non-empty.
    """
    device = points.device
    quantiles = odt.empty_2d((3, kernel_array.CURVE_QUANTILES), wp.float32, device=device)
    _launch.launch(
        kernel_array.axis_quantiles,
        dim=(3, kernel_array.CURVE_QUANTILES),
        inputs=[points],
        outputs=[quantiles],
        device=device,
    )
    return quantiles


# ``search_order``'s gates (CUDA calls of ``query_nearest(k=1)`` and ``closest_point_on_mesh``,
# build included, new/old). Below ``SEARCH_ORDER_MIN_QUERIES`` a search launch is too short for an
# order to repay its test and sort (a scrambled 164 k-point cloud 1.00x, a coherent one 1.08-1.19x).
# From ``SEARCH_ORDER_ALWAYS_QUERIES_CUDA`` on CUDA the trees outgrow L2 and the order pays on a
# scan's own order too (lucy prefixes of 1 M and 4 M points: 0.63-0.88x; scrambled 0.34-0.67x).
# Between them it pays only on a scrambled order (dragon, happy_buddha: 0.63-0.86x), which
# ``count_long_steps`` detects from ``SEARCH_ORDER_SAMPLES`` samples (a scan or a mesh's vertices
# count 0.03-0.41 of them long, a scrambled order 0.82-0.99); a coherent order there pays the test
# alone, 1.03-1.05x. The CPU takes the test at every size from the floor (scrambled 0.48-0.78x,
# coherent at par up to the 1 M points measured), and never orders a coherent one unasked.
# ``query_nearest``'s cell walks and ball searches pass gates of their own
# (``neighbors._KNN_ORDER_MIN_QUERIES``).
SEARCH_ORDER_MIN_QUERIES = 1 << 18
SEARCH_ORDER_ALWAYS_QUERIES_CUDA = 1 << 20
SEARCH_ORDER_SAMPLES = 2048
SEARCH_ORDER_LONG_FRACTION = 0.6

# ``search_order``'s answer before any test: no order, the sampled test, or an order whatever the
# test would say.
_ORDER_NONE, _ORDER_TEST, _ORDER_ALWAYS = 0, 1, 2


def search_order(
    queries: wp.array[wp.vec3],
    min_queries: int | None = None,
    always_queries_cuda: int | None = None,
    *,
    sampled_on_cuda: bool = True,
) -> wp.array[wp.int32] | None:
    """
    Return the order a tree search should take ``queries`` in, or ``None`` for index order.

    A search launch over queries whose consecutive threads lie far apart walks a different part of
    the tree in every lane of a warp. [`space_filling_order`][ordito._common.space_filling_order]
    makes each warp a compact patch; the kernels taking the result read it through
    ``kernels/array.ordered_item``, so their answers do not depend on it. See
    ``SEARCH_ORDER_MIN_QUERIES`` for when it is chosen; between the two gates the choice costs one
    small launch and a readback. ``min_queries`` and ``always_queries_cuda`` replace the two gates
    for a search whose launch repays an order at other sizes (``None`` keeps the module's).
    ``sampled_on_cuda=False`` is for a search the sampled test's order does not repay on CUDA: there
    it takes an order only from the always-gate, and never pays for the test.
    """
    if not sampled_on_cuda and wp.get_device(queries.device).is_cuda:
        min_queries = (
            SEARCH_ORDER_ALWAYS_QUERIES_CUDA if always_queries_cuda is None else always_queries_cuda
        )
    mode = _search_order_mode(queries, min_queries, always_queries_cuda)
    # The order's choice: a sort of every query is the cost the test's read decides against.
    if mode == _ORDER_NONE or (mode == _ORDER_TEST and not is_scattered(queries)):
        return None
    return space_filling_order(queries)


# Queries from which a ball walk of a hash grid takes a warp's balls together
# (``kernels/neighbors.warp_ball_box``) on CUDA, whose Hilbert order costs 0.12 ms of device time
# and a sort's launches however few there are.
WARP_BALL_MIN_QUERIES = 1 << 16


def warp_ball_order(queries: wp.array[wp.vec3]) -> wp.array[wp.int32] | None:
    """
    Return the order in which a warp's balls are walked together, or ``None`` for a walk a query.

    For the kernels built on ``kernels/neighbors.warp_ball_box``, CUDA only, launched over
    ``_launch.whole_blocks`` of ``WARP_BALL_BLOCK_DIM``. They need neighbouring queries in a warp:
    in a cloud's own order they gain nothing.
    """
    if queries.size < WARP_BALL_MIN_QUERIES or not wp.get_device(queries.device).is_cuda:
        return None
    return robust_curve_order(queries)


def ball_graph_forest(
    rows: odt.Array2dFloat,
    positions: wp.array[wp.vec3],
    grid_id: int,
    grid_radius: float,
    radius: float,
    exact_rows: int,
    core: wp.array[wp.bool] | None,
    order: wp.array[wp.int32] | None,
) -> wp.array[wp.int32]:
    """
    Return the ``(n,)`` union-find parents of the graph joining rows within ``radius``.

    Hooked in the walk that finds the edges, none stored. ``positions`` holds the rows' first three
    coordinates, which the grid and ``grid_radius`` search; ``exact_rows`` tests the rows
    themselves (``kernels/clustering.ball_neighbor``). With ``core`` only its points link.
    ``order`` is [`warp_ball_order`][ordito._common.warp_ball_order]'s over ``positions``.
    """
    from ordito.kernels import clustering as kernel_clustering
    from ordito.kernels.neighbors import WARP_BALL_BLOCK_DIM

    n, device = positions.size, positions.device
    test = [grid_radius, radius, exact_rows]
    if order is None:
        parents = od.array.arange(n, device=device)
        _launch.launch(
            kernel_clustering.BALL_GRAPH_HOOK[rows.dtype],
            dim=n,
            inputs=[rows, positions, grid_id, *test, core, parents],
            device=device,
        )
        return parents
    parents = _launch.empty(n, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_clustering.CURVE_BALL_LINKS[rows.dtype],
        dim=n,
        inputs=[rows, positions, *test, core, order],
        outputs=[parents],
        device=device,
    )
    _launch.launch(
        kernel_clustering.BALL_GRAPH_HOOK_TOGETHER[rows.dtype],
        dim=_launch.whole_blocks(n, WARP_BALL_BLOCK_DIM),
        inputs=[rows, positions, grid_id, *test, core, order, parents],
        device=device,
        block_dim=WARP_BALL_BLOCK_DIM,
    )
    return parents


def search_order_and_spread(
    queries: wp.array[wp.vec3], tree_items: int, *, sampled_on_cuda: bool = True
) -> tuple[wp.array[wp.int32] | None, int]:
    """
    Return [`search_order`][ordito._common.search_order]'s order and ``tree_items`` or 0.

    For a nearest search of a tree over ``tree_items`` items. Scattered queries of a large tree
    repay an order from fewer queries than elsewhere, and more lanes a walk with it: the second
    value is the ``tree_items`` to hand ``_launch.walk_lanes``, 0 where the queries are few, the
    tree small or the queries in a scan's own order, whose neighbours do well sharing a warp.
    """
    if (
        tree_items < _launch.LARGE_TREE_ITEMS
        or queries.size < _launch.LARGE_TREE_MIN_WALKS
        or not wp.get_device(queries.device).is_cuda
    ):
        return search_order(queries, sampled_on_cuda=sampled_on_cuda), 0
    if is_scattered(queries):
        return space_filling_order(queries), tree_items
    if queries.size >= SEARCH_ORDER_ALWAYS_QUERIES_CUDA:
        return space_filling_order(queries), 0
    return None, 0


# Largest share of the faces that ``crop_to_overlap`` crops to.
CROP_SHARE = 0.75

# The cells of ``crop_to_overlap``'s lattice, a byte a mesh each: below, and from, so many faces in
# the two meshes. ``mesh_with_mesh`` on CUDA by the cells, 2026-12-28, a mesh and its copy 5 % of
# the diagonal off: ``lucy`` 12.8 ms at 2**19, 8.9 at 2**23, 8.2 at 2**25 and 8.7 at 2**27 (54 with
# no lattice), ``dragon`` 1.25, 1.18, 1.41 and 2.38 (1.98), ``happy_buddha`` the same shape.
_OVERLAP_CELLS = 1 << 23
_OVERLAP_CELLS_MANY = 1 << 25
_OVERLAP_CELLS_MANY_FACES_FROM = 1 << 24

# A lattice is worth its two passes where the boxes alone would keep this many faces, each mesh has
# this many (a few large triangles cover too many cells), and it is no coarser than this for a wide
# margin.
_OVERLAP_CELLS_FROM_FACES = 1 << 19
_OVERLAP_CELLS_FROM_FACES_EACH = 1 << 12
_OVERLAP_CELLS_MIN = 1 << 12


def crop_to_overlap(
    query_vertices: wp.array[wp.vec3],
    query_faces: wp.array[wp.int32],
    target_vertices: wp.array[wp.vec3],
    target_faces: wp.array[wp.int32],
    *,
    margin: float = 0.0,
    target_share: float = CROP_SHARE,
    lattice: bool = True,
) -> (
    tuple[
        tuple[wp.array[wp.int32], wp.array[wp.int32] | None],
        tuple[wp.array[wp.int32], wp.array[wp.int32] | None],
    ]
    | None
):
    """
    Return each mesh's faces near the other's, or ``None`` if one has none.

    Every pair of faces whose boxes come within ``margin`` of each other along each axis is kept.
    A face is near when its box meets the other mesh's and, with ``lattice``, covers a cell of a
    lattice over the overlap of the two boxes that a face of the other mesh covers too.
    Each mesh comes back as ``(faces, face_index)``: the kept faces over the same vertices, in
    index order, and the input face each one is. A mesh that keeps more than its share
    (``CROP_SHARE``, ``target_share`` for the target) is returned whole, its index ``None``; a
    caller holding the target's tree passes the share below which a tree over the kept faces is the
    better one, 0 to leave the target alone.
    """
    # Only a call on two large meshes comes here, so the module is not every importer's.
    from ordito.kernels import triangles as kernel_triangles

    device = query_vertices.device
    n_query = query_faces.size // 3
    corners = _launch.full(12, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_pair_chunked,
        dim=kernel_reduce.chunks_1d(query_vertices.size)
        + kernel_reduce.chunks_1d(target_vertices.size),
        inputs=[query_vertices, target_vertices, 1],
        outputs=[corners],
        device=device,
    )
    # Host readback: the boxes, which say whether a pass over the faces can drop any. The upper
    # corners are stored negated.
    boxes = np.array(read_values(corners, 0, 12), dtype=np.float64).reshape(2, 2, 3)
    lower, upper = boxes[:, 0], -boxes[:, 1]
    # The other mesh's box, grown, the margin rounded outwards to ``float32``.
    test_lower, test_upper = lower[::-1], upper[::-1]
    if margin > 0.0:
        test_lower = np.nextafter((test_lower - margin).astype(np.float32), -np.inf)
        test_upper = np.nextafter((test_upper + margin).astype(np.float32), np.inf)
    overlap = np.minimum(upper, test_upper) - np.maximum(lower, test_lower)
    if (overlap < 0.0).any():
        return None
    crop_target = target_share > 0.0
    n_target = target_faces.size // 3
    # The faces the boxes would keep, spread evenly over them.
    extents = upper - lower
    shares = np.divide(overlap, extents, out=np.ones((2, 3)), where=extents > 0.0).prod(axis=1)
    n_kept = shares[0] * n_query + (shares[1] * n_target if crop_target else 0.0)
    pair = kernel_triangles.OverlapCells()
    n_cells = 0
    if (
        lattice
        and n_kept >= _OVERLAP_CELLS_FROM_FACES
        and min(n_query, n_target) >= _OVERLAP_CELLS_FROM_FACES_EACH
    ):
        region = np.array([lower.max(axis=0) - margin, upper.min(axis=0) + margin])
        n_cells = _set_overlap_lattice(pair, region, margin, n_query + n_target)
    if n_cells < _OVERLAP_CELLS_MIN:
        # Not worth a pass over the faces where the boxes would keep most.
        if n_kept > CROP_SHARE * (n_query + (n_target if crop_target else 0)):
            return (query_faces, None), (target_faces, None)
        n_cells = 0
    pair.vertices_a, pair.faces_a = query_vertices, query_faces
    pair.vertices_b, pair.faces_b = target_vertices, target_faces
    pair.lower_a, pair.lower_b = (wp.vec3(*corner) for corner in test_lower.tolist())
    pair.upper_a, pair.upper_b = (wp.vec3(*corner) for corner in test_upper.tolist())
    flags = _launch.empty(n_query + (n_target if crop_target else 0), dtype=wp.int32, device=device)
    if n_cells == 0:
        _launch.launch(
            kernel_triangles.flag_faces_near_box,
            dim=flags.size,
            inputs=[pair],
            outputs=[flags],
            device=device,
        )
    else:
        cells = _launch.zeros((2, n_cells), dtype=wp.uint8, device=device)
        oversized = _launch.zeros(1, dtype=wp.int32, device=device)
        # A target returned whole asks nothing of the query mesh's cells.
        first = 0 if crop_target else n_query
        _launch.launch(
            kernel_triangles.mark_face_cells,
            dim=n_query + n_target - first,
            inputs=[pair, first, cells, oversized],
            device=device,
        )
        _launch.launch(
            kernel_triangles.flag_faces_near_cells,
            dim=flags.size,
            inputs=[pair, cells, oversized],
            outputs=[flags],
            device=device,
        )
        del cells
    # Host readbacks: the kept counts, which size the cropped face lists.
    n_kept = scan_count(flags)
    n_kept_query = int(read_scalar(flags, index=n_query - 1)) if crop_target else n_kept
    if n_kept_query == 0 or (crop_target and n_kept == n_kept_query):
        return None

    def cropped(
        faces: wp.array[wp.int32], first: int, kept: int, share: float
    ) -> tuple[wp.array[wp.int32], wp.array[wp.int32] | None]:
        if kept > share * (faces.size // 3):
            return faces, None
        kept_faces = _launch.empty(3 * kept, dtype=wp.int32, device=device)
        face_index = _launch.empty(kept, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_triangles.compact_flagged_faces,
            dim=faces.size // 3,
            inputs=[faces, flags, first],
            outputs=[kept_faces, face_index],
            device=device,
        )
        return kept_faces, face_index

    query = cropped(query_faces, 0, n_kept_query, CROP_SHARE)
    if not crop_target:
        return query, (target_faces, None)
    return query, cropped(target_faces, n_query, n_kept - n_kept_query, target_share)


# Pairs ``crossing_pairs``' list has room for beyond one a face, and the most it grows to hold
# before the faces are taken in parts.
_SPARE_PAIRS = 1 << 16
_MOST_PAIRS = 1 << 27


def crossing_pairs(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    target: tuple[wp.array[wp.vec3], wp.array[wp.int32]] | None = None,
    mesh: wp.Mesh | Callable[[], wp.Mesh] | None = None,
    *,
    faces_a_list: int | None = None,
) -> Generator[wp.array[wp.vec2i]]:
    """
    Yield lists of the pairs of faces ``float32`` cannot tell apart (``kernels/face_crossing``).

    The pairs of a face and one of the ``target`` mesh's with no corner in common, or without
    ``target`` those of the mesh's own faces with one corner in common or none, each once. They come
    in no order on CUDA, by the first face on the CPU, and in one list unless they are very many; a
    list is to be used before the next is asked for. ``mesh`` is a ``wp.Mesh`` over the target, or
    over the mesh itself, or returns one: the CPU walks it, and CUDA a copy of it for two meshes.
    ``faces_a_list`` walks that many faces for each list, for a caller that may stop at an early
    one. Neither mesh may be empty.
    """
    # Only the triangle-pair tests come here, so the module is not every importer's.
    from ordito.kernels.algorithms import face_crossing as kernel_face_crossing

    device = wp.get_device(faces.device)
    n_faces = faces.size // 3
    target_vertices, target_faces = (vertices, faces) if target is None else target
    kernel, block = kernel_face_crossing.crossing_candidates_serial, 1
    inputs: list[object]
    if device.is_cuda:
        block = kernel_face_crossing.CANDIDATES_BLOCK_DIM
        n_target = wp.int32(target_faces.size // 3)
        if target is None:
            kernel = kernel_face_crossing.self_crossing_candidates
            inputs = [linear_tree(vertices, faces), n_target]
        else:
            kernel = kernel_face_crossing.mesh_crossing_candidates
            if isinstance(mesh, wp.Mesh):
                tree = pack_tree(mesh, padded=False)
            else:
                tree = linear_tree(target_vertices, target_faces)
            inputs = [tree, n_target, vertices, faces]
    else:
        if mesh is None:
            mesh = wp.Mesh(points=target_vertices, indices=target_faces)
        elif not isinstance(mesh, wp.Mesh):
            mesh = mesh()
        inputs = [mesh.id, target_vertices, target_faces, vertices, faces, target is None]
    pairs = _launch.empty(n_faces + _SPARE_PAIRS, dtype=wp.vec2i, device=device)
    step = n_faces if faces_a_list is None else faces_a_list
    # The last one is taken first.
    parts = [(start, min(start + step, n_faces)) for start in range(0, n_faces, step)][::-1]
    while parts:
        start, stop = parts.pop()
        count = _launch.zeros(1, dtype=wp.int64, device=device)
        _launch.launch(
            kernel,
            dim=_launch.whole_blocks(stop - start, block),
            inputs=[*inputs, start, stop] if device.is_cuda else [*inputs, start],
            outputs=[pairs, count],
            device=device,
        )
        # Host readback: the pairs size what decides them; most meshes have none and take nothing.
        n_pairs = int(read_scalar(count))
        if n_pairs > pairs.size:
            if n_pairs > _MOST_PAIRS and stop - start > 1:
                half = (start + stop) // 2
                parts += [(half, stop), (start, half)]
            else:
                pairs = _launch.empty(n_pairs, dtype=wp.vec2i, device=device)
                parts.append((start, stop))
        elif n_pairs > 0:
            yield _launch.view(pairs, 0, n_pairs)


def _set_overlap_lattice(pair: Any, region: np.ndarray, margin: float, n_faces: int) -> int:
    """
    Set the lattice of a ``kernels/triangles.OverlapCells`` over ``region``; return its cell count.

    Cubic cells, an axis thinner than one taking a single layer, and none finer than ``margin``, so
    a box grown by it covers few.
    """
    extents = np.maximum(region[1] - region[0], 0.0)
    counts = np.ones(3, dtype=np.int64)
    n_cells = _OVERLAP_CELLS if n_faces < _OVERLAP_CELLS_MANY_FACES_FROM else _OVERLAP_CELLS_MANY
    axes = extents > 0.0
    while axes.any():
        size = max((extents[axes].prod() / n_cells) ** (1.0 / axes.sum()), margin)
        if (extents[axes] >= size).all():
            counts[axes] = np.ceil(extents[axes] / size)
            break
        axes &= extents >= size
    inverse_size = np.divide(counts, extents, out=np.zeros(3), where=extents > 0.0)
    pair.origin = wp.vec3(*region[0].tolist())
    pair.inverse_size = wp.vec3(*inverse_size.tolist())
    pair.shape = wp.vec3i(*counts.tolist())
    # Rounded up past the rounding of a box corner grown by it.
    if margin > 0.0:
        pair.margin = margin * (1.0 + 1e-6) + 5e-7 * float(np.abs(region).max())
    return int(counts.prod())


# Queries from which a closest-face launch on CUDA is worth seeding (``closest_face_seeds``); the
# ratios are at ``kernels/proximity.CLOSEST_FACE_SEED_STRIDE``. Never on the CPU, where it is at
# par.
CLOSEST_FACE_SEED_MIN_QUERIES_CUDA = 1 << 22


# One mesh searched: it and its ``point_tree`` (``searched_mesh``), the queries and their
# ``search_order``.
SearchSide = tuple[
    wp.Mesh | None, wp.array[wp.vec4] | None, wp.array[wp.vec3], wp.array[wp.int32] | None
]


def closest_face_seeds(
    first: SearchSide, second: SearchSide | None = None, max_dist: float = math.inf
) -> wp.array[wp.int32] | None:
    """
    Return the closest faces a large closest-face launch bounds its queries by, or ``None``.

    Each side is ``(mesh, tree, queries, order)``, the first two from
    [`searched_mesh`][ordito._common.searched_mesh] and ``order`` from
    [`search_order`][ordito._common.search_order]. Consecutive queries in that order are close, so
    the closest face of one is a tight bound on the distance of the others, which the search then
    prunes with from its first node. The kernels taking the result
    (``kernels/proximity.closest_point_on_mesh``, ``closest_faces_both_ways``) answer the same
    without it. ``None`` below the gate, where the searches are too short to repay a launch.
    """
    mesh, tree, points, order = first
    device = points.device
    second_mesh, second_tree, second_points, second_order = first if second is None else second
    n_second = 0 if second is None else second_points.size
    if (
        not wp.get_device(device).is_cuda
        or points.size + n_second < CLOSEST_FACE_SEED_MIN_QUERIES_CUDA
    ):
        return None
    # Imported on first use, so importing ``_common`` builds no proximity kernels.
    from ordito.kernels import proximity as kernel_proximity

    stride = kernel_proximity.CLOSEST_FACE_SEED_STRIDE
    n_seeds = -(-points.size // stride) - (-n_second // stride)
    seeds = _launch.empty(n_seeds, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_proximity.closest_face_seeds,
        dim=n_seeds,
        inputs=[
            mesh_id(mesh),
            tree,
            points,
            mesh_id(second_mesh),
            second_tree,
            second_points,
            order,
            second_order,
            wp.float32(max_dist),
        ],
        outputs=[seeds],
        device=device,
    )
    return seeds


# The most queries of a mesh with no tree yet that search ``kernels/proximity.face_run_boxes``' tree
# on CUDA rather than build one, by the sign they take: a count, or one query to so many faces up to
# a second count.
#
# With no sign, against ``linear_tree`` (2026-12-29, RTX 5090, ``closest_point_on_mesh``, runs /
# tree at 500, 2 000, 8 000 and 32 000 queries a tenth of the diagonal off the surface): 5 k faces
# 0.95, 0.97, 0.93, 0.95x, 82 k 1.04, 1.06, 1.11, 0.86x, ``dragon`` 0.93, 0.73, 0.72, 0.72x (0.83x
# at 64 000, 1.21x at 128 000), ``lucy`` 0.85, 0.81, 0.79, 0.72x (2.0x at 500 000). Queries 1e-3 of
# the diagonal off, whose walks are short in either tree: 0.97, 0.99, 1.08, 1.47x, 1.00, 1.03, 1.12,
# 1.45x, 0.58, 0.60, 0.60, 0.75x (1.03x, 1.49x) and 0.66, 0.66, 0.67, 0.70x (1.13x).
#
# With parity's rays, three or more a query, whose walks a packed tree's launch puts 32 to a warp:
# far queries, as above, 0.81, 0.96, 1.52, 3.1x, 0.80, 1.07, 1.56, 2.3x, 0.64, 0.63, 0.94, 1.8x and
# 0.84, 0.77, 0.78, 0.75x.
#
# A pseudonormal adds its feature's faces, gathered in either tree: near and far queries as above at
# 1 000, 8 000, 32 000 and 128 000 (2027-01-01, ``signed_distance_on_mesh``, at Warp's default pool
# threshold), 5 k faces 0.90, 1.26, 2.6x and 0.82, 0.96, 1.7x, ``dragon`` 0.42, 0.52, 0.90, 2.3x and
# 0.53, 0.55, 0.66, 1.3x, ``lucy`` 0.39, 0.40, 0.43, 0.56x and 0.46, 0.45, 0.46, 0.55x.
#
# The last counts are ``lucy``'s, at that threshold too: 250 000 queries 0.61 near and 1.22x far
# with no sign, 0.64 and 1.17x with a pseudonormal, 500 000 0.81 and 1.48x; with parity 64 000 1.07
# and 0.51x, 100 000 1.44 and 0.60x, 250 000 2.65 and 1.32x.
#
# Points inside a sphere, about as far from every face, prefer the runs at any count: 10 000 on 5 k
# faces 0.59x. They are the one place the pseudonormal's row loses to its older gate.
_FACE_RUNS_GATES: dict[str | None, tuple[int, int, int]] = {
    None: (1 << 12, 16, 1 << 18),
    "parity": (1 << 11, 128, 100_000),
    "pseudonormal": (1 << 12, 24, 1 << 18),
}


# Rays from which a CUDA call lays the mesh's tree out for them (``ray_tree``): these, and one to so
# many faces, since the build costs by the face.
#
# 2027-01-01, RTX 5090, at Warp's default pool threshold, with the layout / without, rays cast in
# from the surface, out from it and from random points of the box: ``dragon`` at 200 k rays 0.76,
# 1.13 and 1.25x, at 450 k 0.57, 0.81 and 0.97x; ``lucy`` at 4 M 0.64, 0.88 and 1.58x, at 7 M 0.52
# (70 -> 36 ms), 0.66 and 1.07x, at 14 M 0.41, 0.49 and 0.78x.
_RAY_TREE_MIN_RAYS = 1 << 16
_RAY_TREE_FACES_PER_RAY = 4
# Rays from which the layout with eight children a node pays for its build (``widen_tree``): a
# bundle's, these or so many to a face, and single casts', these and so many to a face.
#
# 2026-12-29, RTX 5090, the wide layout, its build included / the packed one. Bundles of 16 to 1 024
# rays from every vertex: ``bunny`` at 9, 18 and 37 M rays 1.03-1.11, 0.90-0.96 and 0.81-0.90x,
# ``dragon`` at 7, 14 and 28 M 0.82-0.96, 0.71-0.92 and 0.68-0.88x, ``lucy`` at 56, 112 and 224 M
# 0.78-0.89, 0.62-0.82 and 0.53-0.77x. Casts: from the surface 0.72-0.88x at 32 to 64 M, ``lucy``
# 1.06x at 64 M and 0.77x at 128 M; from random points of the box, whose rays mostly miss, 1.0-1.1x
# at 32 M, 0.97-0.99x at 64 M, ``lucy`` 2.1-2.5x at 32 M.
_WIDE_TREE_MIN_BUNDLED_RAYS = 10_000_000
_WIDE_TREE_BUNDLED_RAYS_PER_FACE = 2
_WIDE_TREE_MIN_RAYS = 32_000_000
_WIDE_TREE_RAYS_PER_FACE = 3
# ``point_tree``'s own two, in queries: a closest-point search is longer than a ray's, and the lanes
# of a warp share its walk (``kernels/algorithms/packed_tree.packed_tree_closest`` has the prices).
# The second is what the square of the face count is divided by: past a few million faces the copy
# falls out of the cache and the pool gives its memory back to the system at every call, so it costs
# 45 times more on ``lucy`` than on ``dragon``, with 32 times the faces. 2026-12-28, the pool held:
# a lattice of 24**3 to 160**3 nodes 0.2-0.66x, ``max_tangent_sphere`` at every vertex 0.52-0.58x,
# ten ICP rounds from 2 000 points 0.45-0.95x, two meshes against each other 0.55-0.75x.
_POINT_TREE_MIN_QUERIES = 1 << 8
_POINT_TREE_SQUARED_FACES_PER_QUERY = 1 << 35
# The same where a kernel walks Warp's tree as the shared walk does, with no layout
# (``packed_tree.mesh_tree_closest``): the layout then saves only the loads a node and a face take.
# It pays from a few hundred queries while it fits the cache, and from a query to so many faces past
# that.
#
# 2027-01-01, RTX 5090, at Warp's default pool threshold, with the layout / without, queries 1e-3 of
# the diagonal off the surface and then uniform in the box: meshes to 328 k faces at 1 000 1.3-2.5x
# and 0.61-0.75x, at 10 000 0.9-1.5x and under 0.7x, at 64 000 0.7-0.9x; ``dragon`` at 10 000 2.1
# and 0.99x, at 64 000 1.23 and 0.67x, at 300 000 0.86x; ``lucy`` at 64 000 4.3 and 0.98x, at 300
# 000 2.4 and 0.90x, at 1 M 1.5 and 0.61x, at 4 M 0.98 and 0.58x.
_IN_PLACE_BELOW_QUERIES = 1 << 9
_IN_PLACE_FACES_PER_QUERY = 32
_IN_PLACE_CACHED_FACES = 1 << 19
# A search that then signs its distance by a second walk, a ray's or a box's, which the layout
# serves too: from fewer queries. On it / in place, the same day, parity and then pseudonormal
# signs: meshes to 328 k faces at 300 uniform queries 0.8-0.95 and 0.8-1.15x; ``dragon`` at
# 24 000 near ones 1.7 and 2.2x, uniform 1.0 and 0.86x; ``lucy`` at 24 000 near 3.1 and 12x, uniform
# 1.8 and 1.6x, at 100 000 2.7 and 3.7x against 0.81 and 0.64x, at 800 000 1.5 and 1.4x against 0.66
# and 0.55x, which is 50 ms.
_IN_PLACE_SIGNED_BELOW_QUERIES = 1 << 8
_IN_PLACE_SIGNED_MOST_QUERIES = 1 << 16
# ``vote_tree``'s, in points that cast their parity rays and search nothing.
#
# 2026-12-28, RTX 5090, ``ray.contains_points`` with the layout / without, at 500, 2 000, 20 000,
# 100 000 and 1 M points in the box: ``sphere_small`` 0.82, 0.80, 0.58, 0.49, 0.36x, ``bunny`` 0.70,
# 0.57, 0.59, 0.56, 0.43x, ``dragon`` 0.78, 0.69, 0.75, 0.66, 0.53x, ``lucy`` 3.66, 3.21, 2.57,
# 1.70, 0.69x, whose layout takes 3.5 ms; near the surface as much or less.
_VOTE_TREE_MIN_POINTS = 1 << 8
_VOTE_TREE_FACES_PER_POINT = 128


def ray_tree(
    mesh: wp.Mesh, n_rays: int, *, bundled: bool = False
) -> tuple[wp.array[wp.vec4] | None, int]:
    """
    Lay ``mesh``'s BVH out for ``n_rays`` rays: ``(tree, layout)``.

    ``layout`` picks the kernel among the three ``kernels/ray.by_tree`` builds: 0 with no tree,
    where none pays and for the CPU, which walks Warp's own as fast; 1 for
    [`pack_tree`][ordito._common.pack_tree]'s; 2 for [`widen_tree`][ordito._common.widen_tree]'s,
    from so many rays that they pay for its build, fewer when ``bundled``: many from each origin.
    """
    n_faces = mesh.indices.size // 3
    few = max(_RAY_TREE_MIN_RAYS, n_faces // _RAY_TREE_FACES_PER_RAY)
    if n_rays < few or not wp.get_device(mesh.device).is_cuda:
        return None, 0
    if bundled:
        many = max(_WIDE_TREE_MIN_BUNDLED_RAYS, _WIDE_TREE_BUNDLED_RAYS_PER_FACE * n_faces)
    else:
        many = _WIDE_TREE_MIN_RAYS + _WIDE_TREE_RAYS_PER_FACE * n_faces
    if n_rays >= many:
        tree = widen_tree(mesh)
        if tree is not None:
            return tree, 2
    return pack_tree(mesh, padded=True), 1


def point_tree(
    mesh: wp.Mesh,
    n_queries: int,
    repeats: int = 1,
    *,
    in_place: Literal["closest", "signed"] | None = None,
) -> wp.array[wp.vec4] | None:
    """
    [`pack_tree`][ordito._common.pack_tree] for ``repeats`` launches of ``n_queries`` searches.

    Each is a closest-point search, whose long walks the lanes of a warp share. ``in_place`` where
    the caller has a kernel that shares them over ``mesh``'s own tree too, for a ``None`` on CUDA:
    one that searches alone, or one that then signs the distance by another walk.

    The answers are those of ``wp.mesh_query_point_no_sign``, the face named among equally near ones
    included.
    """
    n_faces = mesh.indices.size // 3
    if in_place is not None:
        signed = in_place == "signed"
        few = _IN_PLACE_SIGNED_BELOW_QUERIES if signed else _IN_PLACE_BELOW_QUERIES
        if n_faces > _IN_PLACE_CACHED_FACES:
            few = n_faces // _IN_PLACE_FACES_PER_QUERY
            if signed:
                few = min(few, _IN_PLACE_SIGNED_MOST_QUERIES)
    else:
        few = max(_POINT_TREE_MIN_QUERIES, n_faces**2 // _POINT_TREE_SQUARED_FACES_PER_QUERY)
    if n_queries * repeats < few or not wp.get_device(mesh.device).is_cuda:
        return None
    return pack_tree(mesh, padded=False)


def searched_mesh(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    mesh: wp.Mesh | None,
    n_queries: int,
    repeats: int = 1,
    *,
    in_place: Literal["closest", "signed"] | None = None,
) -> tuple[wp.Mesh | None, wp.array[wp.vec4] | None]:
    """
    Return ``(mesh, tree)`` for closest-point searches of a mesh that may have no ``wp.Mesh`` yet.

    With ``mesh`` given, it and its [`point_tree`][ordito._common.point_tree]. Without it, on CUDA,
    a tree built straight from the faces and no mesh, in a quarter to three fifths of the time a
    ``wp.Mesh`` and its copy take; its walks name another of several equally near faces than Warp's
    at times. A kernel takes both, ``mesh`` as [`mesh_id`][ordito._common.mesh_id] gives it, and
    must read the mesh through ``kernels/algorithms/packed_tree.searched_corner`` and
    ``searched_position``, or not at all. ``faces`` must not be empty.
    """
    if mesh is None and wp.get_device(faces.device).is_cuda:
        return None, linear_tree(vertices, faces)
    if mesh is None:
        # The mesh aliases the caller's buffers and lives for one call, so it needs no copy.
        mesh = wp.Mesh(points=vertices, indices=faces)
    return mesh, point_tree(mesh, n_queries, repeats, in_place=in_place)


def mesh_id(mesh: wp.Mesh | None) -> wp.uint64:
    """Return ``mesh``'s id, null for ``None``."""
    return wp.uint64(0 if mesh is None else mesh.id)


def linear_tree(  # cuda only
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]
) -> wp.array[wp.vec4]:
    """
    Build [`point_tree`][ordito._common.point_tree]'s layout over faces with no ``wp.Mesh``.

    It refers to both arrays, which must outlive it.
    """
    device = faces.device
    n_faces = faces.size // 3
    keys, order = _launch.sort_buffers(n_faces, wp.int32, device)
    _launch.launch(
        kernel_packed_tree.linear_tree_keys,
        dim=n_faces,
        inputs=[vertices, faces, axis_quantiles(vertices)],
        outputs=[keys, order],
        device=device,
    )
    _launch.radix_sort_pairs(keys, order, count=n_faces, end_bit=30)
    if n_faces >= _TREE_BY_LEAVES_FROM:
        starts, leaves, ends = _tree_leaves(keys, order, n_faces, kernel_packed_tree.LINEAR_LEAF)
        rows = kernel_packed_tree.NODE_ROWS * leaves + kernel_packed_tree.FACE_ROWS * n_faces
        tree = _launch.empty(rows, dtype=wp.vec4, device=device)
        _launch.launch(
            kernel_packed_tree.build_linear_leaves,
            dim=leaves,
            inputs=[vertices, faces, keys, order, starts, leaves, ends],
            outputs=[tree],
            device=device,
        )
        return tree
    rows = kernel_packed_tree.NODE_ROWS + kernel_packed_tree.FACE_ROWS
    tree = _launch.empty(rows * n_faces, dtype=wp.vec4, device=device)
    ends = _launch.zeros(n_faces, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_packed_tree.build_linear_tree,
        dim=n_faces,
        inputs=[vertices, faces, keys, order, ends],
        outputs=[tree],
        device=device,
    )
    return tree


# Items from which a linear tree is climbed from its leaves, listed first by two more launches, a
# scan and a readback, so that it holds a row a node its walks open and not one an item: 72 bytes a
# face for 112 and 30 a point for 80, the same tree. From every item / from the leaves, 2026-12-31,
# RTX 5090, ms at Warp's default pool threshold: ``nearest_neighbor_distance`` of 0.5 M points 0.38
# / 0.41, 1 M 0.69 / 0.60, 4 M 2.96 / 2.29, ``lucy``'s 14 M 9.5 / 7.3; ``closest_point_on_mesh``
# from 200 k points on ``dragon`` 0.96 / 0.84; ``transfer_onto_vertices`` on ``lucy`` 24.2 / 22.6.
# Below, the extra calls cost 40 us. Declined: runs of 4 faces or 8 points in sorted order as the
# leaves, which need no list but split what is near (closest points 1.4-3.4x).
#
# ``pack_tree``'s gate too, whose copy of Warp's tree then numbers the nodes a walk opens alone, 71
# bytes a face for 112 (a cuBQL tree, a face a leaf, keeps its size and pays 0.03 ms). A row a face
# / a row an opened node, 2027-01-01: ``closest_point_on_mesh`` over a held mesh from 1 000, 100 000
# and 1 M points, ``dragon`` 0.45 / 0.36, 0.60 / 0.50, 1.51 / 1.44, ``lucy`` 14.3 / 10.9, 15.5 /
# 12.1, 25.2 / 21.6; a ray from each of ``lucy``'s vertices 45.7 / 42.1. At 328 k faces 0.07 / 0.09.
_TREE_BY_LEAVES_FROM = 3 << 18


def _tree_leaves(  # cuda only
    keys: wp.array[wp.int32], order: wp.array[wp.int32], n: int, leaf: int
) -> tuple[wp.array[wp.int32], int, wp.array[wp.int32]]:
    """
    Return ``(starts, leaves, ends)``, what a climb from a tree's leaves takes.

    The leaves of at most ``leaf`` items of the tree over the ``n`` sorted ``keys``, their first
    positions and the end, and a zeroed slot each. Both arrays take the halves of ``sort_buffers``'
    pair that the sort is done with.
    """
    device = keys.device
    dim = _launch.whole_blocks(n + 1, 32)
    counts = _launch.empty(dim // 32, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_packed_tree.count_tree_leaves,
        dim=dim,
        inputs=[keys, n, leaf],
        outputs=[counts],
        device=device,
    )
    # Host readback: the count sizes the tree, whose compactness is the point of the list.
    leaves = scan_count(counts) - 1
    starts = _launch.view(keys, n, 2 * n)
    _launch.launch(
        kernel_packed_tree.list_tree_leaves,
        dim=dim,
        inputs=[keys, n, leaf, counts],
        outputs=[starts],
        device=device,
    )
    ends = _launch.view(order, n, n + leaves)
    _launch.zero_(ends)
    return starts, leaves, ends


class SearchedCloud(NamedTuple):
    """A cloud as ``kernels/neighbors.nearest_point`` searches it (``searched_cloud``)."""

    bvh: wp.Bvh | None
    """Warp's tree over the points: the caller's, or the one a CPU search walks."""
    tree: wp.array[wp.vec4] | None
    """The tree a CUDA search walks in its place."""
    order: wp.array[wp.int32] | None
    """``(n,)`` the points along the curve ``tree`` was built over, for a search from them."""

    @property
    def id(self) -> wp.uint64:
        """``bvh``'s id, null for ``None``."""
        return wp.uint64(0 if self.bvh is None else self.bvh.id)


def searched_cloud(points: wp.array[wp.vec3], bvh: wp.Bvh | None = None) -> SearchedCloud:
    """
    Return the tree nearest-point searches of ``points`` descend, ``bvh`` where it is given.

    Without one, a tree of the points is built: on CUDA straight from their order along a curve,
    with no ``wp.Bvh``, whose build outliers or a clump can slow a hundredfold. ``points`` must not
    be empty.
    """
    if bvh is not None:
        return SearchedCloud(bvh, None, None)
    if not wp.get_device(points.device).is_cuda:
        # One point a leaf: the fastest to descend.
        return SearchedCloud(wp.Bvh(points, points, leaf_size=1), None, None)
    n = points.size
    device = points.device
    keys, order = _robust_curve_keys(points, even=True)
    if n >= _TREE_BY_LEAVES_FROM:
        starts, leaves, ends = _tree_leaves(keys, order, n, kernel_packed_tree.POINT_LEAF)
        rows = kernel_packed_tree.NODE_ROWS * leaves + kernel_packed_tree.POINT_ROWS * n
        tree = _launch.empty(rows, dtype=wp.vec4, device=device)
        _launch.launch(
            kernel_packed_tree.build_point_leaves,
            dim=leaves,
            inputs=[points, keys, order, starts, leaves, ends],
            outputs=[tree],
            device=device,
        )
        return SearchedCloud(None, tree, _launch.view(order, 0, n))
    rows = kernel_packed_tree.NODE_ROWS + kernel_packed_tree.POINT_ROWS
    tree = _launch.empty(rows * n, dtype=wp.vec4, device=device)
    _launch.launch(
        kernel_packed_tree.build_point_tree,
        dim=n,
        inputs=[points, keys, order, _launch.zeros(n, dtype=wp.int32, device=device)],
        outputs=[tree],
        device=device,
    )
    return SearchedCloud(None, tree, _launch.view(order, 0, n))


def nearest_both_ways(
    first: wp.array[wp.vec3], second: wp.array[wp.vec3]
) -> tuple[odt.Array1dInt32, odt.Array1dFloat32]:
    """
    Both directions of a cloud pair's nearest-point search in one launch, over two trees.

    ``(n_first + n_second,)`` indices and distances: each ``first`` point's nearest in ``second``,
    then each ``second`` point's nearest in ``first``. Two small searches launched apart are each
    too few threads to fill the device. Neither cloud may be empty.
    """
    # Lazy: ``kernels/neighbors`` is a module most of what loads this one never reaches.
    from ordito.kernels import neighbors as kernel_neighbors

    device = first.device
    # The CPU's orders are chosen before its trees are built; on CUDA the trees bring their own.
    is_cuda = wp.get_device(device).is_cuda
    order_first = None if is_cuda else search_order(first)
    order_second = None if is_cuda else search_order(second)
    first_cloud = searched_cloud(first)
    second_cloud = searched_cloud(second)
    n_rows = first.size + second.size
    indices = _launch.empty(n_rows, dtype=wp.int32, device=device)
    distances = _launch.empty(n_rows, dtype=wp.float32, device=device)
    lanes = _launch.walk_lanes(n_rows, device)
    _launch.launch(
        kernel_neighbors.nearest_points_both_ways,
        dim=n_rows * lanes,
        inputs=[
            first_cloud.id,
            first_cloud.tree,
            first,
            second_cloud.id,
            second_cloud.tree,
            second,
            first_cloud.order if is_cuda else order_first,
            second_cloud.order if is_cuda else order_second,
            wp.int32(lanes),
        ],
        outputs=[indices, distances],
        device=device,
    )
    return indices, distances


def vote_tree(mesh: wp.Mesh, n_points: int) -> wp.array[wp.vec4] | None:
    """[`point_tree`][ordito._common.point_tree] for ``n_points`` parity votes and no search."""
    n_faces = mesh.indices.size // 3
    few = max(_VOTE_TREE_MIN_POINTS, n_faces // _VOTE_TREE_FACES_PER_POINT)
    if n_points < few or not wp.get_device(mesh.device).is_cuda:
        return None
    return pack_tree(mesh, padded=False)


# ``ray_crossings``: cells across its grid of queries, about one cell a query, and the threads that
# share its wide faces.
_RAY_GRID_MIN_CELLS = 8
_RAY_GRID_MAX_CELLS = 1 << 11
_RAY_SLICE_THREADS = 1 << 17

# When ``inside_by_crossings`` answers a parity vote. Crossings / rays through the tree of a held
# mesh, RTX 5090, 2026-12-30, near the surface and in the box: closed meshes at 100, 10 000 and 1 M
# points ``sphere_large`` 0.36-0.67, 0.27-0.33 and 0.05-0.07x, ``dragon`` 0.31-0.51, 0.33 and
# 0.08x, ``sphere_small`` 1.03, 0.83-0.91 and 0.76-0.83x, 1.2x at 1 000: from ``2**26`` points
# times faces. ``lucy``, whose pass over the faces is 1.8 ms, 1.35-2.4x to 1 000 points, 0.8-0.95x
# at 10 000, 0.25x at 1 M: from a point in 4 096 faces. On the CPU 0.3x at 1 000 points and 0.05x at
# 100 000 on ``sphere_small``, 0.19-0.25x at 10 000 on ``sphere_med``, 0.84-1.2x there on
# ``dragon``, and up to 500x for ten points.
_CROSSINGS_MIN_PAIRS_CUDA = 1 << 26
_CROSSINGS_FACES_PER_POINT_CUDA = 1 << 12
_CROSSINGS_MIN_POINTS_CPU = 1 << 8
_CROSSINGS_FACES_PER_POINT_CPU = 1 << 6
# The open edges a point reads, on average, past which they cost more than the vote. Crossings /
# vote at 10 000, 100 000 and 1 M points, RTX 5090, 2026-12-31: 0.93, 0.58 and 0.33x with 26 a
# point (``bunny`` with 200 holes), 0.34, 0.26 and 0.20x with 20 (``dragon``, 500), 0.93, 0.45 and
# 0.25x with 48 (``lucy``, 3 000), but 0.88, 1.15 and 1.5x with 115 (``bunny``, 1 000). One CPU
# thread, 20 000 points: 0.37x with 26 and 0.92-0.99x with 112-115.
_CROSSINGS_MAX_CANDIDATES_CUDA = 1 << 6
_CROSSINGS_MAX_CANDIDATES_CPU = 1 << 6
# The bins across each of the vote's rays: about one a listed edge. ``1 << 14`` at most filled
# more lists than it shortened, and ``1 << 10`` took 1.6x at 1 M points.
_EDGE_BINS_MIN = 1 << 6
_EDGE_BINS_MAX = 1 << 12


class RayCrossings(NamedTuple):
    """
    What [`ray_crossings`][ordito._common.ray_crossings] found.

    Attributes
    ----------
    units
        ``(m,)`` signed crossings of each query's ray, a turn each in ``ray_winding``'s units.
    boxes
        ``(12,)`` the boxes of the vertices and of the queries, as
        ``kernels/reduce.minmax_vec3_pair_chunked`` leaves them.
    edges
        ``(k,)`` the halfedges homed at a vertex whose edges do not all cancel by index.
    """

    units: wp.array[wp.int64]
    boxes: wp.array[wp.float32]
    edges: wp.array[wp.vec2i]


def ray_crossings(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], points: wp.array[wp.vec3]
) -> RayCrossings:
    """
    Return the exact crossings of a ray a query with a mesh (``kernels/algorithms/ray_winding``).

    One pass over the faces, with no tree, which also finds the edges that do not cancel.
    """
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    device = wp.get_device(points.device)
    n_queries = points.size
    n_faces = faces.size // 3
    cells = min(max(math.isqrt(n_queries), _RAY_GRID_MIN_CELLS), _RAY_GRID_MAX_CELLS)
    offsets, counts, hashes, units = _launch.carve_typed(
        (
            (wp.int32, cells * cells + 2),
            (wp.int32, 2),
            (wp.int64, vertices.size),
            (wp.int64, n_queries),
        ),
        device,
        zeroed=True,
    )
    cell, queries, wide_faces, edges = _launch.carve_typed(
        (
            (wp.int32, n_queries),
            (wp.vec4, n_queries),
            (wp.int32, min(n_faces, kernel_ray_winding.WIDE_FACES_MAX)),
            (wp.vec2i, min(3 * n_faces, kernel_ray_winding.OPEN_EDGES_FIRST)),
        ),
        device,
    )
    boxes = _launch.full(12, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_pair_chunked,
        dim=kernel_reduce.chunks_1d(vertices.size) + kernel_reduce.chunks_1d(n_queries),
        inputs=[vertices, points, wp.int32(1), boxes],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.count_ray_cells,
        dim=n_queries,
        inputs=[points, boxes, wp.int32(cells), cell, offsets],
        device=device,
    )
    _launch.array_scan(offsets, out_array=offsets, inclusive=True)
    _launch.launch(
        kernel_ray_winding.fill_ray_cells,
        dim=n_queries,
        inputs=[points, boxes, cell, offsets, queries],
        device=device,
    )
    # One thread runs the CPU device's launch whatever its shape, so no face is too wide for it.
    wide_cells = kernel_ray_winding.WIDE_FACE_CELLS if device.is_cuda else INT32_MAX
    # A mesh of few faces leaves the device short of threads, and each face many queries.
    slices = 1
    if device.is_cuda:
        slices = max(1, min(32, _RAY_SLICE_THREADS // n_faces))
    _launch.launch(
        kernel_ray_winding.cross_faces,
        dim=(n_faces, slices),
        inputs=[
            vertices,
            faces,
            boxes,
            wp.int32(cells),
            offsets,
            queries,
            wp.int32(wide_cells),
            wp.int32(slices),
            hashes,
            units,
            counts,
            wide_faces,
        ],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.list_open_edges,
        dim=n_faces,
        inputs=[faces, hashes, counts, edges],
        device=device,
    )
    # Only the device knows how many edges do not cancel at their vertices, which sizes what
    # follows, and how many faces are too wide.
    n_edges, n_wide = (int(count) for count in read_array(counts))
    if n_wide > 0:
        n_wide = min(n_wide, wide_faces.size)
        slices = max(1, min(n_queries, _RAY_SLICE_THREADS // n_wide))
        _launch.launch(
            kernel_ray_winding.cross_wide_faces,
            dim=(n_wide, slices),
            inputs=[vertices, faces, wide_faces, offsets, queries, wp.int32(slices), units],
            device=device,
        )
    if n_edges > edges.size:
        edges = _launch.empty(n_edges, dtype=wp.vec2i, device=device)
        _launch.zero_(counts)
        _launch.launch(
            kernel_ray_winding.list_open_edges,
            dim=n_faces,
            inputs=[faces, hashes, counts, edges],
            device=device,
        )
    return RayCrossings(units, boxes, _launch.view(edges, 0, n_edges))


def inside_by_crossings(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    n_sample: int,
    perturbation_scale: float,
    *,
    within_box: bool,
) -> wp.array[wp.bool] | None:
    """
    ``(m,)`` flags of the parity vote (``kernels/proximity.inside_parity_vote``), with no tree.

    One exact ray a point is counted in one pass over the faces. On a mesh whose every edge, by
    position, has an even number of faces, every ray of the vote agrees with it; on any other, a
    voting ray differs from it by the open edges between the two.

    ``within_box`` answers ``False`` outside the mesh's box, where a ray may still meet the inside
    of an open mesh. ``None`` where casting the rays is the shorter: few points, or many open edges.
    """
    device = wp.get_device(points.device)
    m = points.size
    n_faces = faces.size // 3
    if device.is_cuda:
        few = max(
            _CROSSINGS_MIN_PAIRS_CUDA // max(n_faces, 1), n_faces // _CROSSINGS_FACES_PER_POINT_CUDA
        )
    else:
        few = _CROSSINGS_MIN_POINTS_CPU + n_faces // _CROSSINGS_FACES_PER_POINT_CPU
    # A bit a voting ray.
    if m < few or not 1 <= n_sample <= 32:
        return None
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    units, boxes, edges = ray_crossings(vertices, faces, points)
    bins, few_enough = _open_edge_bins(vertices, edges, n_sample, perturbation_scale, boxes=boxes)
    if not few_enough:
        return None
    out_inside = _launch.empty(m, dtype=wp.bool, device=device)
    slices = 0
    flips = None
    if bins is not None:
        slices = 1
        if device.is_cuda and m * n_sample <= _RAY_SLICE_THREADS:
            slices = n_sample
        if slices > 1:
            flips = _launch.zeros(m, dtype=wp.uint32, device=device)
        _launch.launch(
            kernel_ray_winding.flip_votes,
            dim=(m, slices),
            inputs=[bins, wp.int32(slices), points, boxes, within_box, units, flips, out_inside],
            device=device,
        )
    if slices != 1:
        _launch.launch(
            kernel_ray_winding.count_votes,
            dim=m,
            inputs=[units, flips, wp.int32(n_sample), points, boxes, within_box, out_inside],
            device=device,
        )
    return out_inside


# The fewest strips a thread of ``winding_by_crossings`` takes.
_RAY_STRIPS_PER_SLICE = 64


def winding_by_crossings(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    *,
    approximable: bool = False,
) -> wp.array[wp.float32] | None:
    """
    ``(m,)`` exact winding numbers by crossings and open edges (``kernels/algorithms/ray_winding``).

    ``None`` where a mesh has more open edges than faces, whose sum is the shorter: loose triangles;
    and, if ``approximable``, where the open edges are so many that ``_many_strips``.
    """
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    device = wp.get_device(points.device)
    n_queries = points.size
    n_faces = faces.size // 3
    units, boxes, edges = ray_crossings(vertices, faces, points)
    n_edges = edges.size
    out_winding = _launch.empty(n_queries, dtype=wp.float32, device=device)
    slices = 0
    if n_edges > 0:
        start, end, open_count = _open_edge_ends(vertices, edges)
        # Most of a mesh's edges listed is a mesh never welded or loose triangles, and only the
        # count of those that did not cancel tells which. The CPU sums strips faster than faces.
        loose = device.is_cuda and not is_deterministic()
        if (loose and n_edges > n_faces) or (
            approximable and _many_strips(n_queries, n_edges, device)
        ):
            n_edges = int(read_scalar(open_count))
            if approximable and _many_strips(n_queries, n_edges, device):
                return None
            if loose and n_edges > n_faces:
                return None
        if not device.is_cuda:
            _launch.launch(
                kernel_ray_winding.sum_open_strips_serial,
                dim=n_queries,
                inputs=[start, end, open_count, points, boxes, units, out_winding],
                device=device,
            )
            return out_winding
        slices = max(1, min(n_edges // _RAY_STRIPS_PER_SLICE, _RAY_SLICE_THREADS // n_queries))
        _launch.launch(
            kernel_ray_winding.sum_open_strips,
            dim=(n_queries, slices),
            inputs=[start, end, open_count, wp.int32(slices), points, boxes, units, out_winding],
            device=device,
        )
    if slices != 1:
        _launch.launch(
            kernel_ray_winding.winding_turns,
            dim=n_queries,
            inputs=[units, points, out_winding],
            device=device,
        )
    return out_winding


def _open_edge_ends(
    vertices: wp.array[wp.vec3], edges: wp.array[wp.vec2i]
) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3], wp.array[wp.int32]]:
    """``(start, end, count)``: the ends of the ``edges`` that do not cancel by position."""
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    device = vertices.device
    n_edges = edges.size
    table = _launch.zeros(1 << (4 * n_edges).bit_length(), dtype=wp.int64, device=device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    start, end = _launch.carve(wp.vec3, [n_edges, n_edges], device)
    _launch.launch(
        kernel_ray_winding.tally_open_edges,
        dim=n_edges,
        inputs=[vertices, edges, table],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.keep_open_edges,
        dim=n_edges,
        inputs=[vertices, edges, table, count, start, end],
        device=device,
    )
    return start, end, count


# ``inside_by_winding``: faces a point from which a few points beside a mesh that holds Warp's
# solid angles ask its tree, and when the exact numbers give way to it, a walk of which costs as
# much as about ``_WINDING_MANY_EDGES`` strips: that many open edges, and ``_WINDING_MANY_STRIPS``
# of them times the points, which repay building it.
_WINDING_TREE_FACES_PER_POINT_CUDA = 1 << 17
_WINDING_TREE_FACES_PER_POINT_CPU = 1 << 6
_WINDING_MANY_EDGES = 1 << 11
_WINDING_MANY_STRIPS_CUDA = 1 << 31
_WINDING_MANY_STRIPS_CPU = 1 << 27


def _many_strips(n_points: int, n_edges: int, device: wp.Device) -> bool:
    """Whether a walk of Warp's tree a point is the shorter than its strips of the open edges."""
    many = _WINDING_MANY_STRIPS_CUDA if device.is_cuda else _WINDING_MANY_STRIPS_CPU
    return n_edges > _WINDING_MANY_EDGES and n_points * n_edges > many


def inside_by_winding(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    winding_threshold: float = 0.5,
    mesh: wp.Mesh | None = None,
) -> wp.array[wp.bool]:
    """
    ``(m,)`` flags of whether each point's generalized winding number passes the threshold.

    By the exact number ([`winding_number`][ordito.proximity.winding_number]), and by Warp's
    approximation of it where that is a walk of ``mesh``'s tree for a few points, whose doubtful
    ones are found exactly, or where the points times the open edges are too many.
    """
    from ordito.kernels import proximity as kernel_proximity

    device = wp.get_device(points.device)
    m = points.size
    n_faces = faces.size // 3
    out_inside = _launch.empty(m, dtype=wp.bool, device=device)
    faces_per_point = _WINDING_TREE_FACES_PER_POINT_CPU
    if device.is_cuda:
        faces_per_point = _WINDING_TREE_FACES_PER_POINT_CUDA
    by_tree = mesh is not None and mesh.support_winding_number and m < n_faces // faces_per_point
    winding = None
    settled = not by_tree
    if not by_tree and _many_strips(m, 3 * n_faces, device):
        winding = winding_by_crossings(vertices, faces, points, approximable=True)
        by_tree = winding is None
    if by_tree:
        if mesh is None or not mesh.support_winding_number:
            # The mesh aliases the caller's buffers and lives for one call, so it needs no copy.
            mesh = wp.Mesh(points=vertices, indices=faces, support_winding_number=True)
        doubtful = _launch.empty(m, dtype=wp.int32, device=device)
        count = _launch.zeros(1, dtype=wp.int32, device=device)
        lanes = _launch.walk_lanes(m, device, tree_items=n_faces)
        _launch.launch(
            kernel_proximity.flag_inside_by_tree,
            dim=m * lanes,
            inputs=[
                mesh.id,
                points,
                wp.float32(winding_threshold),
                wp.float32(kernel_proximity.WINDING_DOUBT),
                wp.int32(lanes),
                out_inside,
                doubtful,
                count,
            ],
            device=device,
        )
        # Whether any point is in doubt decides whether the exact number is asked at all.
        n_doubtful = 0 if settled else int(read_scalar(count))
        if n_doubtful == 0:
            return out_inside
        order = _launch.view(doubtful, 0, n_doubtful)
        winding = od.proximity.winding_number(vertices, faces, od.array.gather(points, order))
    else:
        order = None
        if winding is None:
            winding = od.proximity.winding_number(vertices, faces, points)
    _launch.launch(
        kernel_proximity.flag_inside_by_winding,
        dim=winding.size,
        inputs=[winding, wp.float32(winding_threshold), order, out_inside],
        device=device,
    )
    return out_inside


def _open_edge_bins(
    vertices: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    n_sample: int,
    perturbation_scale: float,
    *,
    boxes: wp.array[wp.float32] | None = None,
    bounds: tuple[wp.vec3, wp.vec3] = (wp.vec3(), wp.vec3()),
) -> tuple[object | None, bool]:
    """
    ``(bins, few_enough)``: the open edges among ``edges``, for ``flips_between_rays``.

    An edge is open where an odd number of faces share it, by position. ``bins`` is the
    ``kernels/algorithms/ray_winding.EdgeBins`` of a parity vote's rays, over ``ray_crossings``'
    ``boxes`` or else ``bounds``, and ``None`` where no edge is open. ``few_enough`` is ``False``
    where a point would read so many of them that casting its rays is the shorter.
    """
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    device = wp.get_device(vertices.device)
    n_listed = edges.size
    if n_listed == 0:
        return None, True
    n_bins = min(max(1 << n_listed.bit_length(), _EDGE_BINS_MIN), _EDGE_BINS_MAX)
    n_slots = n_sample * n_bins
    table = _launch.zeros(1 << (4 * n_listed).bit_length(), dtype=wp.int64, device=device)
    count, entries, cursor = _launch.carve(wp.int32, (1, 1, n_slots + 1), device, zeroed=True)
    many = _CROSSINGS_MAX_CANDIDATES_CUDA if device.is_cuda else _CROSSINGS_MAX_CANDIDATES_CPU
    limit = many * n_bins
    start, end, directions = _launch.carve(wp.vec3, (n_listed, n_listed, n_sample), device)
    ranges = _launch.empty(n_sample, dtype=wp.vec2, device=device)
    _launch.launch(
        kernel_ray_winding.pair_open_edges,
        dim=n_listed,
        inputs=[vertices, edges, table],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.keep_open_edges,
        dim=n_listed,
        inputs=[vertices, edges, table, count, start, end],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.range_edge_bins,
        dim=n_sample,
        inputs=[wp.float32(perturbation_scale), boxes, *bounds, wp.int32(n_bins)],
        outputs=[directions, ranges],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.count_edge_bins,
        dim=(n_listed, n_sample),
        inputs=[start, end, count, directions, ranges, wp.int32(n_bins), wp.int32(limit), entries],
        outputs=[cursor],
        device=device,
    )
    offsets = _launch.empty(n_slots + 1, dtype=wp.int32, device=device)
    _launch.array_scan(cursor, out_array=offsets, inclusive=False)
    # The entries size the lists, and say whether they are worth reading.
    n_entries = int(read_scalar(offsets))
    if n_entries == 0:
        return None, True
    if n_entries > limit:
        return None, False
    bins = kernel_ray_winding.EdgeBins()
    bins.ranges = ranges
    bins.offsets = offsets
    bins.edges = _launch.empty(n_entries, dtype=wp.int32, device=device)
    bins.start = start
    bins.end = end
    bins.directions = directions
    bins.n = n_bins
    _launch.launch(
        kernel_ray_winding.fill_edge_bins,
        dim=(n_listed, n_sample),
        inputs=[bins, count, cursor, bins.edges],
        device=device,
    )
    return bins, True


# ``lattice_inside``: the threads that share a face's rows of columns.
_LATTICE_FACE_THREADS = 1 << 17
# From where it answers. ``signed_distance_grid`` with it / with a vote a node, RTX 5090,
# 2026-12-31: at ~50 000 nodes ``sphere_small`` 0.73, ``bunny`` 0.89, ``dragon`` 0.89, ``lucy`` 1.0;
# at 256 cells across 0.89, 0.83, 0.81 and 0.94x; at under 8 000 nodes 1.0, 1.29 and 1.13x. On the
# CPU 0.84x with a node for 5 faces, 0.98-1.04x for 7-20 and 1.3-1.5x for more.
_LATTICE_CROSSINGS_MIN_NODES_CUDA = 1 << 15
_LATTICE_CROSSINGS_FACES_PER_NODE_CPU = 1 << 3
# Against a vote a node beside searches that are not capped, 2027-01-01: on CUDA at 3 000, 10 000
# and 50 000 nodes ``sphere_small`` 0.60, 0.55 and 0.41x, ``bunny`` 1.52, 1.25 and 0.65x,
# ``dragon`` 1.17, 0.62 and 0.52x; on the CPU ``dragon`` 1.04x with a node for 160 faces.
_LATTICE_CROSSINGS_MIN_NODES_CAPPED_CUDA = 1 << 13
_LATTICE_CROSSINGS_FACES_PER_NODE_CAPPED_CPU = 1 << 6


def lattice_inside(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    shape: tuple[int, int, int],
    bounds: tuple[wp.vec3, wp.vec3],
    sign_mode: str,
    *,
    capped: bool = False,
) -> odt.ArrayNd | None:
    """
    Return the inside of a mesh at every node of a lattice, 32 nodes of its last axis a word.

    The parity vote, or whether the winding number passes 1/2, by one pass over the faces
    (``kernels/algorithms/lattice_parity``). ``None`` for parity where a vote a node is the
    shorter: few nodes for the faces, or many open edges. ``capped`` where the signs also let the
    searches stop a few cells from the surface.
    """
    from ordito.kernels import proximity as kernel_proximity
    from ordito.kernels.algorithms import lattice_parity as kernel_lattice_parity
    from ordito.kernels.algorithms import ray_winding as kernel_ray_winding

    device = wp.get_device(vertices.device)
    n_faces = faces.size // 3
    if device.is_cuda:
        few = _LATTICE_CROSSINGS_MIN_NODES_CUDA
        if capped:
            few = _LATTICE_CROSSINGS_MIN_NODES_CAPPED_CUDA
    elif capped:
        few = n_faces // _LATTICE_CROSSINGS_FACES_PER_NODE_CAPPED_CPU
    else:
        few = n_faces // _LATTICE_CROSSINGS_FACES_PER_NODE_CPU
    by_winding = sign_mode == "winding"
    if not by_winding and math.prod(shape) < few:
        return None
    lower, step = kernel_array.lattice_lower_and_step(shape, bounds)
    words = _launch.zeros((shape[0], shape[1], -(-shape[2] // 32)), dtype=wp.uint32, device=device)
    turns = _launch.zeros(shape, dtype=wp.int32, device=device) if by_winding else None
    hashes = _launch.zeros(vertices.size, dtype=wp.int64, device=device)
    counts = _launch.zeros(2, dtype=wp.int32, device=device)
    edges = _launch.empty(
        min(3 * n_faces, kernel_ray_winding.OPEN_EDGES_FIRST), dtype=wp.vec2i, device=device
    )
    slices = 1
    if device.is_cuda:
        slices = max(1, min(32, _LATTICE_FACE_THREADS // n_faces))
    _launch.launch(
        kernel_lattice_parity.flip_columns,
        dim=(n_faces, slices),
        inputs=[
            vertices,
            faces,
            lower,
            step,
            wp.vec3i(*shape),
            wp.int32(slices),
            hashes,
            words,
            turns,
        ],
        device=device,
    )
    _launch.launch(
        kernel_ray_winding.list_open_edges,
        dim=n_faces,
        inputs=[faces, hashes, counts, edges],
        device=device,
    )
    if turns is None:
        sum_kernel, inputs = kernel_lattice_parity.sum_columns, [words]
    else:
        sum_kernel, inputs = kernel_lattice_parity.sum_column_turns, [turns, words]
    _launch.launch(sum_kernel, dim=shape[:2], inputs=inputs, device=device)
    # Whether any edge is open decides whether the slanted rays are asked at all.
    n_edges = int(read_scalar(counts, index=0))
    if n_edges == 0:
        return words
    if turns is not None:
        n_nodes = math.prod(shape)
        if n_edges > edges.size:
            edges = _launch.empty(n_edges, dtype=wp.vec2i, device=device)
            _launch.zero_(counts)
            _launch.launch(
                kernel_ray_winding.list_open_edges,
                dim=n_faces,
                inputs=[faces, hashes, counts, edges],
                device=device,
            )
        start, end, count = _open_edge_ends(vertices, _launch.view(edges, 0, n_edges))
        # Edges that cancel by position alone may be most of those listed.
        if _many_strips(n_nodes, n_edges, device) and _many_strips(
            n_nodes, int(read_scalar(count)), device
        ):
            nodes = od.voxels.grid_points(shape, bounds=bounds, device=device)
            _launch.launch(
                kernel_lattice_parity.pack_lattice_bits,
                dim=words.shape,
                inputs=[inside_by_winding(vertices, faces, nodes), wp.int32(shape[2]), words],
                device=device,
            )
            return words
        _launch.launch(
            kernel_lattice_parity.add_lattice_strips
            if device.is_cuda
            else kernel_lattice_parity.add_lattice_strips_serial,
            dim=shape,
            inputs=[start, end, count, lower, step, turns, words],
            device=device,
        )
        return words
    if n_edges > edges.size:
        return None
    bins, few_enough = _open_edge_bins(
        vertices,
        _launch.view(edges, 0, n_edges),
        int(kernel_proximity.PARITY_SAMPLES),
        float(kernel_proximity.PARITY_PERTURBATION),
        bounds=bounds,
    )
    if not few_enough:
        return None
    if bins is not None:
        _launch.launch(
            kernel_lattice_parity.flip_lattice_votes,
            dim=shape,
            inputs=[bins, lower, step, words],
            device=device,
        )
    return words


def pack_tree(mesh: wp.Mesh, *, padded: bool) -> wp.array[wp.vec4]:
    """
    Copy ``mesh``'s BVH and its faces in the tree's order into one buffer laid out for walks.

    One launch over the tree the mesh holds, whichever builder made it; ``padded`` is for rays. See
    ``kernels/algorithms/packed_tree.py`` for the layout and the walks that take it. It holds a
    copy of the positions the mesh had, so it lives for one call.
    """
    device = mesh.device
    n_faces = mesh.indices.size // 3
    marks, counted, node_rows = None, None, n_faces
    if n_faces >= _TREE_BY_LEAVES_FROM and wp.get_device(device).is_cuda:
        dim = _launch.whole_blocks(2 * n_faces, 32)
        marks = _launch.empty(dim // 32, dtype=wp.uint32, device=device)
        counted = _launch.empty(dim // 32, dtype=wp.int32, device=device)
        _launch.launch(
            kernel_packed_tree.mark_opened_nodes,
            dim=dim,
            inputs=[mesh.id],
            outputs=[marks, counted],
            device=device,
        )
        # Host readback: the count sizes the copy, two thirds of one with a row a face.
        node_rows = scan_count(counted) + 1
    rows = kernel_packed_tree.NODE_ROWS * node_rows + kernel_packed_tree.FACE_ROWS * n_faces
    tree = _launch.empty(rows, dtype=wp.vec4, device=device)
    _launch.launch(
        kernel_packed_tree.build_packed_tree,
        dim=2 * n_faces,
        inputs=[mesh.id, padded, marks, counted, node_rows],
        outputs=[tree],
        device=device,
    )
    return tree


def widen_tree(mesh: wp.Mesh) -> wp.array[wp.vec4] | None:  # cuda only
    """
    Lay ``mesh``'s BVH out with eight children a node, its small subtrees built again.

    See ``kernels/algorithms/wide_tree.py``. A cuBQL tree cannot be widened, so such a mesh gets a
    default one first. ``None`` for a mesh whose extent is not finite or whose boxes coincide by
    the dozen.
    """
    device = mesh.device
    n_faces = mesh.indices.size // 3
    if n_faces < 2:
        return None
    tree = _launch.empty(kernel_packed_tree.NODE_ROWS * n_faces, dtype=wp.vec4, device=device)
    parents = _launch.empty(n_faces, dtype=wp.int32, device=device)
    treelets = _launch.empty(n_faces // 2, dtype=wp.vec2i, device=device)
    counts = _launch.zeros(kernel_wide_tree.COUNTS, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_wide_tree.list_treelets,
        dim=2 * n_faces,
        inputs=[mesh.id, parents, treelets, counts],
        outputs=[tree],
        device=device,
    )
    arrived = _launch.zeros(n_faces, dtype=wp.int32, device=device)
    costs = _launch.empty(7 * n_faces, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_wide_tree.solve_treelets,
        dim=min(n_faces // 2, kernel_wide_tree.TREELET_THREADS),
        inputs=[mesh.id, treelets, parents, counts, arrived, costs, tree],
        block_dim=kernel_wide_tree.BUILD_BLOCK,
        device=device,
    )
    # Their readers are done, and the wide nodes take as much again.
    del parents, treelets, arrived, costs
    capacity = n_faces // _FACES_PER_WIDE_NODE + 1
    todo = _launch.zeros(capacity, dtype=wp.int32, device=device)
    rows = kernel_wide_tree.FACES_AT + kernel_packed_tree.FACE_ROWS * n_faces
    wide = _launch.empty(rows + kernel_wide_tree.NODE_ROWS * capacity, dtype=wp.vec4, device=device)
    _launch.launch(
        kernel_wide_tree.emit_wide_nodes,
        dim=min(capacity, kernel_wide_tree.EMIT_THREADS),
        inputs=[mesh.id, tree, counts, todo],
        outputs=[wide],
        block_dim=kernel_wide_tree.BUILD_BLOCK,
        device=device,
    )
    # Read back: whether the tree was written decides which one the caller's rays walk.
    failed = int(read_scalar(counts, kernel_wide_tree.FAILED))
    if failed == kernel_wide_tree.NOT_LINEAR:
        del tree, wide
        return widen_tree(wp.Mesh(points=mesh.points, indices=mesh.indices))
    return None if failed else wide


# Faces to a wide node there is room for: they come to 9-10 on the scan meshes.
_FACES_PER_WIDE_NODE = 5


def searches_face_runs(
    n_queries: int,
    n_faces: int,
    device: wp.DeviceLike,
    *,
    sign: Literal["parity", "pseudonormal"] | None = None,
) -> bool:
    """Whether ``n_queries`` closest-face searches, signed by ``sign``, repay face runs."""
    few, faces_per_query, most = _FACE_RUNS_GATES[sign]
    few = max(few, min(n_faces // faces_per_query, most))
    return n_queries <= few and wp.get_device(device).is_cuda


def closest_faces_in_runs(  # cuda only
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    out_distance: odt.ArrayNdFloat32,
    out_face: odt.ArrayNdInt32,
    out_closest: wp.array[wp.vec3] | None = None,
    out_weights: wp.array[wp.vec3] | None = None,
    *,
    max_dist: float | None = None,
) -> None:
    """
    Write each point's distance to a mesh with no tree and the face it is to (CUDA only).

    What [`closest_point_on_mesh`][ordito.proximity.closest_point_on_mesh] returns, by runs of
    faces; the closest points and barycentric weights only where their buffers are given. For the
    calls [`searches_face_runs`][ordito._common.searches_face_runs] picks.
    """
    from ordito.kernels import proximity as kernel_proximity

    device = vertices.device
    order, lowers, uppers = face_runs(vertices, faces)
    _launch.launch(
        kernel_proximity.closest_point_in_runs,
        dim=points.size * kernel_proximity.RUN_FACES,
        inputs=[
            vertices,
            faces,
            order,
            lowers,
            uppers,
            points,
            wp.float32(math.inf if max_dist is None else max_dist),
        ],
        outputs=[out_distance, out_face, out_closest, out_weights],
        device=device,
    )


def face_runs(  # cuda only
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32]
) -> tuple[wp.array[wp.int32] | None, wp.array[wp.vec3], wp.array[wp.vec3]]:
    """
    ``kernels/proximity.closest_face_in_runs``' tree: the faces' order and its boxes' corners.

    The order is ``None`` for a mesh small enough to keep its own.
    """
    from ordito.kernels import proximity as kernel_proximity

    device = faces.device
    n_faces = faces.size // 3
    order = None
    if n_faces >= kernel_proximity.RUN_ORDER_FACES_FROM:
        keys, order = _launch.sort_buffers(n_faces, wp.int32, device)
        _launch.launch(
            kernel_proximity.face_curve_keys,
            dim=n_faces,
            inputs=[vertices, faces, axis_quantiles(vertices), keys, order],
            device=device,
        )
        _launch.radix_sort_pairs(keys, order, count=n_faces, end_bit=30)
    lowers, uppers, tickets = run_box_buffers(n_faces, device)
    _launch.launch(
        kernel_proximity.face_run_boxes,
        dim=-(-n_faces // kernel_proximity.RUN_FACES),
        inputs=[vertices, faces, order, tickets],
        outputs=[lowers, uppers],
        device=device,
    )
    return order, lowers, uppers


def run_box_buffers(
    n_items: int, device: wp.DeviceLike
) -> tuple[wp.array[wp.vec3], wp.array[wp.vec3], wp.array[wp.int32]]:
    """Room for the boxes of ``kernels/algorithms/box_runs``' tree and its zeroed tickets."""
    run = kernel_box_runs.RUN_ITEMS
    n_runs = -(-n_items // run)
    n_boxes = n_runs
    while n_runs > run:
        n_runs = -(-n_runs // run)
        n_boxes += n_runs
    lowers, uppers = _launch.carve(wp.vec3, [n_boxes, n_boxes], device)
    return lowers, uppers, _launch.zeros(n_boxes, dtype=wp.int32, device=device)


def point_runs(  # cuda only
    points: wp.array[wp.vec3], order: wp.array[wp.int32] | None
) -> tuple[wp.array[wp.vec4], wp.array[wp.vec3], wp.array[wp.vec3]]:
    """
    ``kernels/algorithms/box_runs.nearest_in_runs_kernel``' tree: the points' order and its boxes.

    ``order`` is the points' [`space_filling_order`][ordito._common.space_filling_order], or
    ``None`` for few enough points to keep their own. The points come back in that order, each
    with its index in the last component's bits.
    """
    lowers, uppers, tickets = run_box_buffers(points.size, points.device)
    ordered = _launch.empty(points.size, dtype=wp.vec4, device=points.device)
    _launch.launch(
        kernel_box_runs.point_run_boxes,
        dim=-(-points.size // kernel_box_runs.RUN_ITEMS),
        inputs=[points, order, tickets],
        outputs=[lowers, uppers, ordered],
        device=points.device,
    )
    return ordered, lowers, uppers


# Threads of a launch of closest-face walks from the nodes of a lattice, more than elsewhere
# (``_launch.WALK_THREADS``): its far nodes walk long. Ray parity takes a wider budget still while
# the nodes are few (2026-12-28, at 45 000-69 000 nodes, 32 lanes against 8: 0.68x on
# ``sphere_small``, 0.90x on ``bunny``, 0.73x on ``lucy``, 1.03x on ``dragon``); the winding sign
# loses there on ``dragon``, 1.15x.
_LATTICE_WALK_THREADS = 1 << 20
_LATTICE_WALK_THREADS_FEW_NODES = 5 << 19

# Nodes and faces from which one search a ``LATTICE_SEED_STRIDE``-cubed cell first pays on CUDA,
# over none (2026-12-28): ``dragon`` 0.88x at 366 000 nodes, 0.95x at 2.6 M, 0.86x at 8.6 M,
# ``lucy`` 0.88x at 293 000 and 0.69x past 2 M, but 1.0-1.2x at 50 000 nodes, and 1.04-1.2x on
# ``bunny`` and ``sphere_small`` past 460 000.
_LATTICE_SEED_MIN_NODES_CUDA = 1 << 18
_LATTICE_SEED_MIN_FACES = 1 << 19


# Faces a lattice node from which a lattice repays no tree of its own: a parity-signed one searches
# runs of faces (``face_runs``), a warp a node. Runs / ``linear_tree`` and lattice, 2026-12-29, by
# faces a node: ``dragon`` 0.95x at 141, 1.07x at 95, 1.20x at 65; ``happy_buddha`` 0.74x at 449,
# 0.87x at 198; ``lucy`` 0.83x at 3 000, 0.92x at 803, 1.41x at 125.
#
# Searches capped near the surface (``levelset._band_field``, the whole field) keep the runs
# ahead to a node a face: ``lucy`` 0.28x to 460 000 nodes, 0.39x at 3.6 M, 0.87x at 26 M; ``dragon``
# 0.70x to 236 000, 0.91x at 550 000, 1.6x at 1.8 M; ``sphere_med`` (82 k faces) 0.97x at 91 000,
# 1.4x at 301 000; ``tangle_torus`` (164 k) 0.61-0.67x to 268 000, 1.2x at 615 000.
_LATTICE_RUNS_FACES_PER_NODE = 256


def lattice_searches_runs(
    n_nodes: int, n_faces: int, device: wp.DeviceLike, *, capped: bool = False
) -> bool:
    """
    Whether a lattice of closest-face searches repays ``face_runs``, not a tree of its own.

    ``capped`` for searches that stop a few cells from the surface, which most nodes do at once.
    """
    faces_per_node = 1 if capped else _LATTICE_RUNS_FACES_PER_NODE
    return n_nodes * faces_per_node <= n_faces and wp.get_device(device).is_cuda


def mesh_lattice_signed_distance(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    shape: tuple[int, int, int],
    bounds: tuple[wp.vec3, wp.vec3],
    sign_mode: str,
) -> odt.Array3dFloat32:
    """Return ``lattice_signed_distance`` of a mesh with no ``wp.Mesh`` built yet."""
    from ordito.kernels import proximity as kernel_proximity

    device = vertices.device
    n_nodes = shape[0] * shape[1] * shape[2]
    if lattice_searches_runs(n_nodes, faces.size // 3, device):
        nodes = od.voxels.grid_points(shape, bounds=bounds, device=device)
        field = signed_distance_in_runs(
            vertices,
            faces,
            nodes,
            math.inf,
            (int(kernel_proximity.PARITY_SAMPLES), float(kernel_proximity.PARITY_PERTURBATION)),
            inside_by_winding(vertices, faces, nodes) if sign_mode == "winding" else None,
        )
        return odt.as_array3d(field.reshape(shape), wp.float32)
    searched = searched_mesh(vertices, faces, None, n_nodes)
    return _lattice_signed_distance(searched, (vertices, faces), shape, bounds, sign_mode)


def signed_distance_in_runs(  # cuda only
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    points: wp.array[wp.vec3],
    max_dist: float,
    parity: tuple[int, float] | None,
    inside: wp.array[wp.bool] | None = None,
) -> wp.array[wp.float32]:
    """
    Return ``signed_distance_on_mesh`` without a ``wp.Mesh`` (CUDA only).

    ``parity`` holds the perturbed rays and their scale of the parity sign, which ``inside``
    replaces; ``None`` signs by the pseudonormal.
    """
    from ordito.kernels import proximity as kernel_proximity

    device = vertices.device
    order, lowers, uppers = face_runs(vertices, faces)
    out_distance = _launch.empty(points.size, dtype=wp.float32, device=device)
    kernel = kernel_proximity.signed_distance_in_runs_pseudonormal
    parameters: list[object] = []
    if parity is not None:
        kernel = kernel_proximity.signed_distance_in_runs
        parameters = [wp.int32(parity[0]), wp.float32(parity[1]), inside]
    _launch.launch(
        kernel,
        dim=points.size * kernel_proximity.RUN_FACES,
        inputs=[
            vertices,
            faces,
            order,
            lowers,
            uppers,
            points,
            wp.float32(max_dist),
            *parameters,
            out_distance,
        ],
        device=device,
    )
    return out_distance


def lattice_signed_distance(
    mesh: wp.Mesh, shape: tuple[int, int, int], bounds: tuple[wp.vec3, wp.vec3], sign_mode: str
) -> odt.Array3dFloat32:
    """
    Return the signed distance to ``mesh`` at every node of the lattice spanning ``bounds``.

    [`signed_distance_on_mesh`][ordito.proximity.signed_distance_on_mesh]'s value at the nodes
    [`grid_points`][ordito.voxels.grid_points] stores, at its default sampling parameters.
    """
    tree = point_tree(mesh, shape[0] * shape[1] * shape[2])
    surface = (mesh.points, mesh.indices)
    return _lattice_signed_distance((mesh, tree), surface, shape, bounds, sign_mode)


def _lattice_signed_distance(
    searched: tuple[wp.Mesh | None, wp.array[wp.vec4] | None],
    surface: tuple[wp.array[wp.vec3], wp.array[wp.int32]],
    shape: tuple[int, int, int],
    bounds: tuple[wp.vec3, wp.vec3],
    sign_mode: str,
) -> odt.Array3dFloat32:
    """``lattice_signed_distance`` of ``searched_mesh``'s pair."""
    # Imported on first use, so importing ``_common`` builds no proximity kernels.
    from ordito.kernels import proximity as kernel_proximity

    mesh, tree = searched
    vertices, faces = surface
    device, n_faces = vertices.device, faces.size // 3
    n_nodes = shape[0] * shape[1] * shape[2]
    lower, step = kernel_array.lattice_lower_and_step(shape, bounds)
    inside = lattice_inside(vertices, faces, shape, bounds, sign_mode)
    seed_shape = (0, 0, 0)
    if (
        wp.get_device(device).is_cuda
        and n_nodes >= _LATTICE_SEED_MIN_NODES_CUDA
        and n_faces >= _LATTICE_SEED_MIN_FACES
    ):
        stride = kernel_proximity.LATTICE_SEED_STRIDE
        seed_shape = (-(-shape[0] // stride), -(-shape[1] // stride), -(-shape[2] // stride))
    seeds = odt.empty_3d(seed_shape, wp.int32, device=device)
    if seeds.size > 0:
        lanes = _launch.walk_lanes(seeds.size, device, _LATTICE_WALK_THREADS, tree_items=n_faces)
        _launch.launch(
            kernel_proximity.closest_face_lattice_seeds,
            dim=(seed_shape[0], seed_shape[1], seed_shape[2] * lanes),
            inputs=[mesh_id(mesh), tree, lower, step, wp.vec3i(*shape), wp.int32(lanes)],
            outputs=[seeds],
            device=device,
        )
    field = odt.empty_3d(shape, wp.float32, device=device)
    few = n_nodes < _launch.LARGE_TREE_MIN_WALKS
    threads = _LATTICE_WALK_THREADS_FEW_NODES if few else _LATTICE_WALK_THREADS
    lanes = _launch.walk_lanes(n_nodes, device, threads, tree_items=n_faces)
    _launch.launch(
        kernel_proximity.signed_distance_on_lattice,
        dim=kernel_array.lattice_brick_dims(shape, lanes),
        inputs=[mesh_id(mesh), tree, lower, step, seeds, wp.int32(lanes), inside, field],
        device=device,
    )
    return field


def is_scattered(points: wp.array[wp.vec3]) -> bool:
    """
    Whether consecutive ``points`` lie far apart, as in a scrambled numbering.

    A small sampled launch and a readback; a scan's or a mesh's own order is not scattered.
    """
    count = _launch.empty(1, dtype=wp.float32, device=points.device)
    _launch_long_steps_count(points, count)
    # A host decision between two forms of a call.
    return _counts_scattered(read_scalar(count, index=0))


def bounds_and_search_order(
    points: wp.array[wp.vec3],
    queries: wp.array[wp.vec3],
    min_queries: int | None = None,
    always_queries_cuda: int | None = None,
) -> tuple[tuple[wp.vec3, wp.vec3], wp.array[wp.int32] | None]:
    """
    Return ``((min_bound, max_bound), order)``: the box of ``points`` and ``search_order(queries)``.

    One readback for both: the sampled test of [`search_order`][ordito._common.search_order], when
    it is taken, writes its count beside the box's six corners, so a search that reads the box of
    its cloud anyway chooses its order for one small launch. ``points`` must be non-empty.
    """
    mode = _search_order_mode(queries, min_queries, always_queries_cuda)
    test = mode == _ORDER_TEST
    device = points.device
    # Slots 0..5 the box, the lower corner and the negated upper one (``minmax_vec3_chunked``);
    # slot 6 the test's count.
    corners = _launch.full(7, math.inf, dtype=wp.float32, device=device)
    _launch.launch(
        kernel_reduce.minmax_vec3_chunked,
        dim=kernel_reduce.chunks_1d(points.size),
        inputs=[points, corners],
        device=device,
    )
    if test:
        _launch_long_steps_count(queries, _launch.view(corners, 6, 7))
    # The box sizes the search; the count, when taken, rides on the same read.
    values = read_values(corners, 0, 7 if test else 6)
    bounds = (wp.vec3(*values[:3]), wp.vec3(*(-value for value in values[3:6])))
    if mode == _ORDER_NONE or (test and not _counts_scattered(values[6])):
        return bounds, None
    return bounds, robust_curve_order(queries)


def _search_order_mode(
    queries: wp.array[wp.vec3], min_queries: int | None, always_queries_cuda: int | None
) -> int:
    """``_ORDER_NONE`` below the floor, ``_ORDER_ALWAYS`` past the CUDA gate, else the test."""
    m = queries.size
    if m < (SEARCH_ORDER_MIN_QUERIES if min_queries is None else min_queries):
        return _ORDER_NONE
    always = (
        SEARCH_ORDER_ALWAYS_QUERIES_CUDA if always_queries_cuda is None else always_queries_cuda
    )
    if wp.get_device(queries.device).is_cuda and m >= always:
        return _ORDER_ALWAYS
    return _ORDER_TEST


def _launch_long_steps_count(queries: wp.array[wp.vec3], out_count: wp.array[wp.float32]) -> None:
    """Launch ``kernels/array.count_long_steps`` over ``queries`` into ``out_count[0]``."""
    _launch.launch_tiled(
        kernel_array.count_long_steps,
        dim=[1],
        inputs=[queries, SEARCH_ORDER_SAMPLES],
        outputs=[out_count],
        block_dim=TILE_1D,
        device=queries.device,
    )


def _counts_scattered(count: float) -> bool:
    """Whether ``count_long_steps``' count names a scattered order."""
    return count >= SEARCH_ORDER_LONG_FRACTION * SEARCH_ORDER_SAMPLES


# The long rings ``halfedge.vertex_one_rings`` read back, keyed by the rings' offsets (each
# call's own array, which every caller passes on unchanged): the vertices whose ring has
# ``kernels/halfedge.ring_long_from`` halfedges or more. An entry lives as long as the offsets do,
# and is a view of the allocation they are a view of, so it keeps no memory alive of its own.
_LONG_RINGS: weakref.WeakKeyDictionary[wp.array[wp.int32], wp.array[wp.int32]] = (
    weakref.WeakKeyDictionary()
)


def note_long_rings(offsets: wp.array[wp.int32], listed: wp.array[wp.int32]) -> None:
    """
    Record that the rings with CSR ``offsets`` hold the long rings ``listed``.

    ``listed`` is every vertex whose ring has ``kernels/halfedge.ring_long_from`` halfedges or
    more, a nonempty list a call read back the length of (``halfedge.vertex_one_rings`` on a CUDA
    device). A ring kernel that walks a ring in one thread can then skip those rings and leave
    them to a kernel launched over ``listed`` alone, where it could not otherwise tell whether any
    exists without a readback of its own. [`long_rings`][ordito._common.long_rings] reads it.
    """
    _LONG_RINGS[offsets] = listed


def long_rings(offsets: wp.array[wp.int32]) -> wp.array[wp.int32] | None:
    """
    Return the long rings noted for the rings with CSR ``offsets``, or ``None``.

    ``None`` means no long ring is known: none exists, or the rings came from a call that did not
    read their count back (the CPU device, or ``vertex_one_rings`` with nothing to check).
    """
    return _LONG_RINGS.get(offsets)


# ``kernels/normals``' normalizing kernels with the setting off and on, set by the first
# ``accumulate_and_normalize``.
_normalize_kernels: Any = None


def accumulate_and_normalize(
    n_vertices: int,
    faces: wp.array[wp.int32],
    kernel: Any,
    inputs: Sequence[Any],
    accumulator: odt.ArrayNd | None = None,
    exact_kernel: Any = None,
) -> wp.array[wp.vec3]:
    """
    Scatter vectors onto each face's corners and unit-normalize every vertex's sum.

    The shared body of every normal in ``normals`` and of ``smoothing.filter_mut_dif_laplacian``'s:
    the scatter kernel decides what each face contributes to each of its corners (a supplied
    vector, scaled by a per-corner weight or not, or a weighted normal it forms from the geometry
    so that no per-face table is written). The sums are
    [`scatter_normal_sums`][ordito._common.scatter_normal_sums]' (its ``kernel``, ``inputs``,
    ``accumulator`` and ``exact_kernel``), read by ``kernels/normals.normalize_accumulated_rows``
    (``normalize_group_sum_rows`` with the setting on). A zero sum (an unreferenced vertex, a
    cancelling fan) gives the zero vector. The launch ``dim`` is taken from ``faces``, the one
    per-face array whose length also bounds the gather the scatter does; callers check the rest
    agree (``normals._require_face_rows``).
    """
    sums, launch_pass = scatter_normal_sums(
        n_vertices, faces, kernel, inputs, accumulator=accumulator, exact_kernel=exact_kernel
    )
    normals = _launch.empty(n_vertices, dtype=wp.vec3, device=faces.device)
    global _normalize_kernels
    if _normalize_kernels is None:
        # Imported on first use, so importing ``_common`` builds no normal kernels.
        from ordito.kernels import normals as kernel_normals

        _normalize_kernels = (
            kernel_normals.NORMALIZE_ACCUMULATED_ROWS[wp.float64],
            kernel_normals.normalize_group_sum_rows,
        )
    if sums is not None:
        _launch.launch(
            _normalize_kernels[0], dim=n_vertices, inputs=[sums, normals], device=faces.device
        )
    else:
        _launch.launch(
            _normalize_kernels[1],
            dim=n_vertices,
            inputs=[launch_pass, normals],
            device=faces.device,
        )
    return normals


def scatter_normal_sums(
    n_vertices: int,
    faces: wp.array[wp.int32],
    kernel: Any,
    inputs: Sequence[Any],
    outputs: Sequence[Any] = (),
    accumulator: odt.ArrayNd | None = None,
    exact_kernel: Any = None,
) -> tuple[odt.ArrayNd | None, Any]:
    """
    Sum vectors onto each face's corners by the deterministic setting; return what a reader takes.

    ``kernel`` runs a thread a face over ``(*inputs, pass, normal_sums, *outputs)`` and adds
    through ``kernels/scatter.scatter_add_vec3_row``, which takes the mode from the pass. With
    [`ordito.config.is_deterministic`][ordito.config.is_deterministic] off it is one launch into a
    zeroed ``(n_vertices, 3)`` ``float64`` accumulator in arrival order (``accumulator`` when the
    caller carved one, else one allocated here): steady in practice, but not for a normal whose
    components cancel to near zero. With it on every vertex's terms go into an exact group sum,
    one launch a pass, so the sums repeat bit for bit and ``normal_sums`` is ``None``; a kernel
    with other ``outputs`` writes them in the last pass alone. The pair goes to
    ``kernels/normals.accumulated_row_normal``. ``exact_kernel``, when given, is a twin taking the
    pass that runs with the setting on, and ``kernel`` then takes no pass: a kernel whose work is
    the scatter (``kernels/scatter.scatter_sum_vec``), where the on-mode branch slowed the CPU's
    off mode.
    """
    device = faces.device
    n_faces = faces.size // 3
    if not is_deterministic():
        sums = accumulator
        if sums is None:
            sums = _launch.zeros((n_vertices, 3), dtype=wp.float64, device=device)
        launch_pass = _launch.empty_group_sum_pass()
        if exact_kernel is not None:
            _launch.launch(kernel, dim=n_faces, inputs=[*inputs, sums, *outputs], device=device)
        else:
            _launch.launch(
                kernel, dim=n_faces, inputs=[*inputs, launch_pass, sums, *outputs], device=device
            )
        return sums, launch_pass
    # A vertex receives at most one term a face.
    exact = _launch.group_sums(n_vertices, wp.vec3, max(n_faces, 1), device, fused=True)
    _launch.launch_group_sums(
        kernel if exact_kernel is None else exact_kernel,
        n_faces,
        inputs,
        exact,
        outputs=outputs,
        device=device,
    )
    return None, exact.launch_pass


def radix_select_scratch(  # cuda only
    device: wp.DeviceLike,
) -> tuple[wp.array[wp.uint64], wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Return a zeroed radix select's ``(state, hist, ticket)``, one allocation.

    The state ``kernels/reduce``'s select passes write (``SELECT_STATE_SIZE`` words), the digit
    histogram and the passes' ticket. Each pass's last block re-zeroes the bins it read and the
    ticket, so a select may run again over this scratch once its state is zeroed.
    """
    bins = kernel_reduce.RADIX_SELECT_BINS
    state_bytes = kernel_reduce.SELECT_STATE_SIZE * 8
    scratch = _launch.zeros(
        kernel_reduce.SELECT_STATE_SIZE + (bins + 2) // 2, dtype=wp.uint64, device=device
    )
    state = _launch.view(scratch, 0, kernel_reduce.SELECT_STATE_SIZE)
    hist = _launch.alias(scratch, wp.int32, state_bytes, bins)
    ticket = _launch.alias(scratch, wp.int32, state_bytes + 4 * bins, 1)
    return state, hist, ticket


def launch_radix_select(  # cuda only
    values: odt.ArrayNdScalar,
    rank: int,
    pair: bool,
    state: wp.array[wp.uint64],
    hist: wp.array[wp.int32],
    ticket: wp.array[wp.int32],
) -> wp.array[wp.uint64]:
    """
    Launch the radix select of ``values``' ``rank``-th smallest into the zeroed ``state``.

    Three digit passes of a 32-bit dtype's order-preserving keys, six of a 64-bit one
    (``kernels/reduce.RADIX_SELECT_PASS``), and with ``pair`` the pass finding the smallest key
    above the selected one (``RADIX_SELECT_SUCCESSOR``), all on the device with no readback or
    allocation, so a recorded loop may hold them. The scratch is
    [`radix_select_scratch`][ordito._common.radix_select_scratch]'s. Returns ``state``: the
    selected key, its rank within its run of equals, the run's length and the successor key
    complemented (``kernels/reduce.SELECT_*``).
    """
    device = values.device
    dtype = values.dtype
    passes = (
        kernel_reduce.RADIX_SELECT_PASSES_32
        if wp.types.type_size_in_bytes(dtype) == 4
        else kernel_reduce.RADIX_SELECT_PASSES_64
    )
    blocks = -(-values.size // kernel_reduce.RADIX_SELECT_ITEMS_PER_BLOCK)
    select_pass = kernel_reduce.RADIX_SELECT_PASS[dtype]
    seed_rank = rank
    for shift, width in passes:
        _launch.launch_tiled(
            select_pass,
            dim=[blocks],
            inputs=[values, shift, width, seed_rank, hist, ticket, state],
            block_dim=TILE_1D,
            device=device,
        )
        seed_rank = -1
    if pair:
        _launch.launch_tiled(
            kernel_reduce.RADIX_SELECT_SUCCESSOR[dtype],
            dim=[blocks],
            inputs=[values, state],
            block_dim=TILE_1D,
            device=device,
        )
    return state


# ``mesh_piece``: the share of a mesh's faces past which a piece of it is not worth its cut.
_PIECE_SHARE = 16


class MeshPiece(NamedTuple):
    """
    A few of a mesh's faces as a mesh of their own (``mesh_piece``).

    Faces and vertices keep the order they have in the mesh, so a pass over the piece meets its
    edges, rows and ties in the order a pass over the mesh would.
    """

    vertices: wp.array[wp.vec3]
    faces: wp.array[wp.int32]
    vertex_index: wp.array[wp.int32]
    """``(n_piece_vertices,)`` ascending mesh vertex of each piece vertex."""
    face_index: wp.array[wp.int32]
    """``(n_piece_faces,)`` ascending mesh face of each piece face."""


def mesh_piece(
    vertices: wp.array[wp.vec3], faces: wp.array[wp.int32], vertex_mask: wp.array[wp.bool]
) -> MeshPiece | None:
    """
    Cut out the faces with a corner in ``vertex_mask``; ``None`` where there are many, or none.

    Many is a sixteenth of the mesh. One pass reads the mesh and lists the faces, and everything
    after it is the size of the piece. Every face at a marked vertex is in it, so what a pass reads
    around those vertices is what it would read in the mesh; the piece's other vertices lie on its
    cut and miss faces.
    """
    device = faces.device
    # The list is a sort's double-width buffer.
    listed = _launch.empty(2 * (faces.size // 3 // _PIECE_SHARE), dtype=wp.int32, device=device)
    count = _launch.zeros(1, dtype=wp.int32, device=device)
    _launch.launch(
        kernel_selection.list_faces_of_vertices,
        dim=faces.size // 3,
        inputs=[faces, vertex_mask],
        outputs=[_launch.view(listed, 0, listed.size // 2), count],
        device=device,
    )
    # The count decides the form and sizes the piece.
    n_listed = int(read_scalar(count))
    if n_listed == 0 or n_listed > listed.size // 2:
        return None
    # One of a kind each, so this is a sort into an array of its own.
    face_index = od.grouping.unique_1d(
        _launch.view(listed, 0, n_listed), max_value=faces.size // 3 - 1
    )
    corners = od.array.gather(odt.as_array2d(faces.reshape((-1, 3)), wp.int32), face_index)
    vertex_index, piece_faces = od.grouping.unique_1d(
        odt.as_dense(corners.reshape(-1)), return_inverse=True, max_value=vertices.size - 1
    )
    return MeshPiece(od.array.gather(vertices, vertex_index), piece_faces, vertex_index, face_index)


def component_forest(
    prehook: odt.Kernel,
    hook: odt.Kernel,
    inputs: Sequence[object],
    dim: int,
    n_nodes: int,
    device: wp.DeviceLike,
) -> tuple[wp.array[wp.int32], wp.array[wp.int32]]:
    """
    Return a union-find forest over ``n_nodes`` nodes, hooked from edges two kernels form.

    ``prehook`` and ``hook`` are launched over ``dim`` with ``inputs`` and the forest last; they run
    ``kernels/algorithms/connected_components.ecl_prehook_pair`` and ``ecl_hook_pair`` (or
    ``ecl_hook_edge``) over the same edges, which they form from their inputs instead of reading an
    edge table: the labelling is the edge-list one's exactly, without the table, its allocation
    and the launch that writes it. Returns the forest and an unwritten ``(n_nodes,)`` label buffer
    carved beside it, for ``ecl_flatten`` (``component_labels``) or a flatten of the caller's own.
    """
    parents, labels = _launch.carve(wp.int32, [n_nodes, n_nodes], device)
    _launch.launch(kernel_array.ARANGE[wp.int32], dim=n_nodes, inputs=[parents], device=device)
    if dim > 0:
        _launch.launch(prehook, dim=dim, inputs=[*inputs, parents], device=device)
        if n_nodes >= kernel_connected_components.ECL_COMPRESS_FROM:
            _launch.launch(
                kernel_connected_components.ecl_compress,
                dim=n_nodes,
                inputs=[parents],
                device=device,
            )
        _launch.launch(hook, dim=dim, inputs=[*inputs, parents], device=device)
    return parents, labels


def component_labels(
    prehook: odt.Kernel,
    hook: odt.Kernel,
    inputs: Sequence[object],
    dim: int,
    n_nodes: int,
    device: wp.DeviceLike,
) -> wp.array[wp.int32]:
    """
    Label each of ``n_nodes`` nodes by the smallest node of its component (``component_forest``).

    The answer
    [`graph.connected_component_labels_from_edges`][ordito.graph.connected_component_labels_from_edges]
    gives for the edges the two kernels form.
    """
    parents, labels = component_forest(prehook, hook, inputs, dim, n_nodes, device)
    _launch.launch(
        kernel_connected_components.ecl_flatten,
        dim=n_nodes,
        inputs=[parents, labels, None],
        device=device,
    )
    return labels


def edited_mesh_result(
    vertices: wp.array[wp.vec3],
    faces: wp.array[wp.int32],
    extra: T,
    return_extra: bool,
    provenance: od.interpolation.Provenance | None,
) -> (
    tuple[wp.array[wp.vec3], wp.array[wp.int32]]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], T]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], od.interpolation.Provenance]
    | tuple[wp.array[wp.vec3], wp.array[wp.int32], T, od.interpolation.Provenance]
):
    """Assemble a mesh edit's returns: ``extra`` if asked, then the provenance if there is one."""
    if provenance is None:
        return (vertices, faces, extra) if return_extra else (vertices, faces)
    if return_extra:
        return vertices, faces, extra, provenance
    return vertices, faces, provenance


@functools.cache
def marching_cubes_table(device: str) -> wp.array[wp.int32]:
    """``kernels/levelset.MARCHING_CUBES_TABLE`` on the device ``device`` names, uploaded once."""
    from ordito.kernels import levelset as kernel_levelset

    return _launch.array(kernel_levelset.MARCHING_CUBES_TABLE, dtype=wp.int32, device=device)
