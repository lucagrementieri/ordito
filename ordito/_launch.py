"""
Private kernel launcher: ``wp.launch`` / ``wp.launch_tiled`` with the per-call resolution cached.

``wp.launch`` re-derives, on every call, everything that is fixed for a kernel on a device: it
re-resolves the device, re-checks that the module is loaded and current, re-reads the kernel's
hooks, and marshals every argument through ``pack_arg``'s general type dispatch. For the short
launches that make up most of this package's host time that resolution *is* the launch, so
[`launch`][ordito._launch.launch] resolves it once per ``(kernel, device, block_dim)`` and keeps one
packer per parameter, then calls the native launch -- on the CPU device, the compiled kernel
itself -- directly.

It is ``wp.launch`` exactly wherever it can be: anything the cache does not cover -- a generic
kernel, an explicit stream, an adjoint or recorded launch, an active tape, an API (APIC) capture,
deterministic or clustered kernels, cooperative CPU blocks, ``verify_cuda`` / ``print_launches``,
an argument that is not already the parameter's exact type -- goes to ``wp.launch`` unchanged, and
so does every launch whose module has been modified since the cache entry was made. A launch
recorded into a CUDA graph capture keeps the cached path and registers its module executable with
the graph, as ``wp.launch`` does. An argument a
packer does not recognise is marshalled by Warp's own ``pack_arg``, so conversions and error
messages are Warp's.
"""

# This module drives Warp's launch machinery directly (``_launch_bounds_classes``, a stream's
# ``_stream``, the runtime's ``_apic_capture``, ``_raise_cuda_launch_error``), which is its purpose.
# pyright: reportPrivateUsage=false

from __future__ import annotations

import ctypes
import struct
import threading
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, TypeVar, cast, overload

import numpy as np
import numpy.typing as npt
import warp as wp
import warp._src.codegen as _codegen
import warp._src.context as _ctx
import warp._src.types as _types

from ordito.config import is_deterministic

if TYPE_CHECKING:
    import ordito.typing as odt

_RELAXED = wp.config.LaunchArrayAccessMode.RELAXED
_Device = _ctx.Device
_bounds_classes = _types._launch_bounds_classes
_pack_arg = _ctx.pack_arg
_types_equal = _types.types_equal
_c_void_p_arrays: dict[int, Any] = {}
_SCALAR_PY = (int, float, bool)
_HALF = (_types.float16, _types.bfloat16)
_ARRAY = wp.array
DType = TypeVar("DType")
# Any Warp array type, kept whole: a union of array types in is the same union out.
ArrayT = TypeVar("ArrayT", bound="wp.array[Any, Any]")


class _Entry:
    """One kernel's launch state on one device and block size."""

    __slots__ = (
        "exec_",
        "hashers",
        "hooks",
        "kernel_dim",
        "key",
        "module",
        "n_args",
        "on_cpu",
        "packers",
        "pool",
        "tid_limit",
    )

    def __init__(
        self,
        kernel: Any,
        exec_: Any,
        hashers: dict[Any, Any],
        hooks: Any,
        context: Any,
        block_dim: int,
    ) -> None:
        self.exec_ = exec_
        self.hashers = hashers
        self.hooks = hooks
        self.module = kernel.module
        self.key = (context, block_dim)
        # Only a CUDA device has a context.
        self.on_cpu = context is None
        self.n_args = len(kernel.adj.args)
        self.kernel_dim = kernel.adj.kernel_dim
        self.tid_limit = kernel.adj.tid_extent_limit_candidate
        self.packers = tuple(_packer(kernel, arg) for arg in kernel.adj.args)
        block = _Block.build(kernel, self.kernel_dim, on_cpu=self.on_cpu)
        if block is not None:
            block.compile(kernel, hooks, context, block_dim)
        # A list, so a launch takes the block with an atomic ``pop``: a second thread launching the
        # same kernel while the first is inside the native call (ctypes releases the GIL) finds the
        # pool empty and marshals per argument instead of overwriting a block being read.
        self.pool = [] if block is None else [block]


# -- the parameter block ---------------------------------------------------------------------------
#
# ``cuLaunchKernel`` takes an array of pointers, one per kernel parameter, and copies the values
# they point at before it returns, so the storage can be reused by the next launch. A block is one
# buffer laid out as the kernel's parameters (the launch bounds, then every argument at 8-byte
# alignment) plus a pointer table built once into it; a launch fills the whole buffer with one
# ``struct.pack_into``. That replaces a ctypes struct per argument -- for a freshly allocated array,
# the ``array_t`` Warp builds and caches on it -- and the pointer table built per call.
#
# A CPU kernel is a C function of two pointers, its launch bounds and one struct of its arguments,
# which it reads before it returns: there the block holds the arguments as that struct lays them
# out, and a launch is the same ``pack_into`` and a call of the function.

_ARRAY_FORMAT = "QQ4i4iHH4x"  # ``array_t``: data, grad, shape[4], strides[4], ndim, flags
_ARRAY_NULL = (0,) * 12
_SCALAR_CHARS = {
    ctypes.c_int8: "b",
    ctypes.c_uint8: "B",
    ctypes.c_int16: "h",
    ctypes.c_uint16: "H",
    ctypes.c_int32: "i",
    ctypes.c_uint32: "I",
    ctypes.c_int64: "q",
    ctypes.c_uint64: "Q",
    ctypes.c_float: "f",
    ctypes.c_double: "d",
    ctypes.c_bool: "?",
}
_KIND_ARRAY, _KIND_SCALAR, _KIND_VALUE, _KIND_STRUCT = 0, 1, 2, 3


class _Block:
    """A kernel's parameters as one buffer, filled per launch by one ``struct.pack_into``."""

    __slots__ = ("buffer", "kinds", "on_cpu", "pack_into", "params", "run")

    def __init__(
        self, layout: struct.Struct, kinds: tuple[Any, ...], offsets: list[int], *, on_cpu: bool
    ) -> None:
        self.on_cpu = on_cpu
        self.pack_into = layout.pack_into
        self.kinds = kinds
        self.buffer = ctypes.create_string_buffer(max(layout.size, 8))
        base = ctypes.addressof(self.buffer)
        self.params = (ctypes.c_void_p * len(offsets))(*[base + o for o in offsets])

    @staticmethod
    def build(kernel: Any, kernel_dim: int, *, on_cpu: bool) -> _Block | None:
        """Return the block for ``kernel``, or ``None`` if a parameter type has no packed form."""
        bounds_size = ctypes.sizeof(_bounds_classes[kernel_dim])
        fmt = ["=", f"{kernel_dim}i", "4x" if kernel_dim % 2 else "", "QQ"]
        offsets = [0]
        kinds = []
        offset = bounds_size
        # The CPU kernel's argument struct, declared field by field as Warp declares it.
        fields: list[tuple[str, Any]] = []
        for j, arg in enumerate(kernel.adj.args):
            arg_type = arg.type
            if on_cpu:
                fields.append((f"a{j}", _field_type(arg_type)))
                if fields[j][1] is None:
                    return None
                declared: Any = type("Arguments", (ctypes.Structure,), {"_fields_": fields})
                pad = bounds_size + getattr(declared, f"a{j}").offset - offset
            else:
                pad = -offset % 8
            if pad:
                fmt.append(f"{pad}x")
                offset += pad
            offsets.append(offset)
            if _types.is_array(arg_type) and _types.concrete_array_type(arg_type) is _ARRAY:
                fmt.append(_ARRAY_FORMAT)
                kinds.append((_KIND_ARRAY, arg_type.ndim, {arg_type.dtype}, arg_type.dtype))
                offset += 56
            elif isinstance(arg_type, type) and issubclass(arg_type, ctypes.Array):
                size = ctypes.sizeof(arg_type)
                fmt.append(f"{size}s")
                kinds.append((_KIND_VALUE, 0, {arg_type}, arg_type))
                offset += size
            elif isinstance(arg_type, _codegen.Struct) and ctypes.alignment(arg_type.ctype) <= 8:
                # A ``@wp.struct`` is its ctypes image, the bytes Warp's own launch hands over.
                size = ctypes.sizeof(arg_type.ctype)
                fmt.append(f"{size}s")
                kinds.append((_KIND_STRUCT, 0, None, arg_type))
                offset += size
            elif (
                isinstance(arg_type, type)
                and arg_type not in _HALF
                and getattr(arg_type, "_type_", None) in _SCALAR_CHARS
            ):
                char = _SCALAR_CHARS[arg_type._type_]
                fmt.append(char)
                kinds.append((_KIND_SCALAR, 0, None, arg_type))
                offset += struct.calcsize("=" + char)
            else:
                return None
        layout = struct.Struct("".join(fmt))
        if layout.size != offset or bounds_size != struct.calcsize("".join(fmt[:4])):
            return None
        return _Block(layout, tuple(kinds), offsets, on_cpu=on_cpu)

    def compile(self, kernel: Any, hooks: Any, context: Any, block_dim: int) -> None:
        """
        Generate ``run``: pack the arguments and launch, specialised to this kernel's parameters.

        The generated function is straight-line code -- one type test per argument, the values
        handed to ``pack_into`` as locals -- closing over everything fixed for the entry (the
        native launch, context, function handle, shared memory and block size; on the CPU, the
        kernel's function), so a launch is one Python call, one ``pack_into`` and the native call.
        It returns ``False`` without launching when an argument has no packed form: not exactly the
        parameter's array class and rank, a gradient-carrying array, a dtype or value type that is
        not Warp-equal to the parameter's, an instance of another struct, an array on another
        device under a strict access mode, or a value outside its C type. A struct's own array
        members are not checked, as in Warp's launch.
        """
        kernel_dim = kernel.adj.kernel_dim
        env: dict[str, Any] = {
            "_ARRAY": _ARRAY,
            "_SCALAR_PY": _SCALAR_PY,
            "_accept": _accept,
            "_error": struct.error,
            "pack_into": self.pack_into,
            "buffer": self.buffer,
            "params": self.params,
            "launch_native": _ctx.runtime.core.wp_cuda_launch_kernel,
            "raise_error": _ctx._raise_cuda_launch_error,
            "kernel": kernel,
            "hooks": hooks,
            "context": context,
            "forward": cpu_function(hooks) if self.on_cpu else hooks.forward,
            "smem": hooks.forward_smem_bytes,
        }
        if self.on_cpu:
            base = ctypes.addressof(self.buffer)
            env["bounds"] = ctypes.c_void_p(base)
            env["arguments"] = ctypes.c_void_p(base + ctypes.sizeof(_bounds_classes[kernel_dim]))
        extents = [f"e{d}" for d in range(kernel_dim)]
        body = [
            "def run(extent, inputs, outputs, device, strict, max_blocks, stream):",
            "    shape, size, cm = extent",
            f"    {', '.join(extents)}, = shape",
            "    args = (*inputs, *outputs) if outputs else inputs",
        ]
        values = [*extents, "size", "cm"]
        for j, (kind, ndim, accepted, target) in enumerate(self.kinds):
            env[f"A{j}"] = accepted
            env[f"D{j}"] = target
            body.append(f"    v = args[{j}]")
            if kind == _KIND_ARRAY:
                shape_names = [f"h{j}_{d}" for d in range(ndim)]
                stride_names = [f"t{j}_{d}" for d in range(ndim)]
                zeros = " = ".join([f"p{j}", f"n{j}", *shape_names, *stride_names])
                body += [
                    "    if v is None:",
                    f"        {zeros} = 0",
                    "    else:",
                    f"        if type(v) is not _ARRAY or v.ndim != {ndim} or v._grad is not None:",
                    "            return False",
                    "        d = v.dtype",
                    f"        if d not in A{j} and not _accept(A{j}, d, D{j}):",
                    "            return False",
                    "        if strict and v.device is not device:",
                    "            return False",
                    f"        p{j} = v.ptr or 0",
                    f"        {', '.join(shape_names)}, = v.shape",
                    f"        {', '.join(stride_names)}, = v.strides",
                    f"        n{j} = {ndim}",
                ]
                pad = ["0"] * (4 - ndim)
                values += [f"p{j}", "0", *shape_names, *pad, *stride_names, *pad, f"n{j}", "0"]
            elif kind == _KIND_SCALAR:
                body += [
                    "    t = type(v)",
                    "    if t is not int and t is not float and t is not bool:",
                    f"        if t is not D{j}:",
                    "            return False",
                    "        v = v.value",
                    f"    x{j} = v",
                ]
                values.append(f"x{j}")
            elif kind == _KIND_VALUE:
                body += [
                    "    t = type(v)",
                    f"    if t not in A{j} and not _accept(A{j}, t, D{j}):",
                    "        return False",
                    f"    x{j} = bytes(v)",
                ]
                values.append(f"x{j}")
            else:
                body += [
                    f"    if getattr(v, '_cls', None) is not D{j}:",
                    "        return False",
                    f"    x{j} = bytes(v._ctype)",
                ]
                values.append(f"x{j}")
        body += [
            "    try:",
            f"        pack_into(buffer, 0, {', '.join(values)})",
            "    except _error:",
            "        return False",
        ]
        if self.on_cpu:
            body.append("    forward(bounds, arguments)")
        else:
            body += [
                "    if launch_native(context, forward, size, max_blocks, "
                f"{block_dim}, 1, 1, smem, params, stream, None):",
                "        raise_error(kernel, device, hooks, False)",
            ]
        body.append("    return True")
        exec("\n".join(body), env)
        self.run = env["run"]


def cpu_function(hooks: Any) -> Any:
    """
    Return a CPU kernel's compiled function, called with its bounds and its argument struct.

    Every cached CPU launch calls what this returned when its entry was made, which is where
    ``benchmarks/census.py`` counts them.
    """
    return hooks.forward


def _field_type(arg_type: Any) -> Any:
    """Return the ctypes type of a kernel argument, or ``None`` where it has no packed form."""
    if _types.is_array(arg_type):
        return _types.array_t
    if isinstance(arg_type, _codegen.Struct):
        return arg_type.ctype
    if isinstance(arg_type, type) and issubclass(arg_type, ctypes.Array):
        return arg_type
    return getattr(arg_type, "_type_", None)


def _packer(kernel: Any, arg: Any) -> Any:
    """Return a function packing one argument value for ``arg``, or ``None`` on a miss."""
    arg_type = arg.type
    label = arg.label

    def generic(value: Any, device: Any) -> Any:
        return _pack_arg(kernel, arg_type, label, value, device)

    if _types.is_array(arg_type):
        cls = _types.concrete_array_type(arg_type)
        dtype = arg_type.dtype
        ndim = arg_type.ndim
        null = arg_type.__ctype__()

        # A kernel generated for a generic signature (``wp.map``, an overload) carries its own
        # ``vec_t`` / ``mat_t`` classes, equal to ``wp.vec3`` / ``wp.mat44`` but not identical,
        # so an element type is accepted by identity and, once ``types_equal`` agrees, remembered.
        dtypes = {dtype}

        def pack_array(value: Any, device: Any) -> Any:
            if type(value) is cls and value.ndim == ndim:
                value_dtype = value.dtype
                if value_dtype in dtypes or _accept(dtypes, value_dtype, dtype):
                    return value.__ctype__()
            if value is None:
                return null
            return generic(value, device)

        return pack_array, True

    if isinstance(arg_type, _codegen.Struct):

        def pack_struct(value: Any, _device: Any) -> Any:
            return value.__ctype__()

        return pack_struct, False

    if isinstance(arg_type, type) and issubclass(arg_type, ctypes.Array):
        value_types = {arg_type}

        def pack_value(value: Any, device: Any) -> Any:
            value_type = type(value)
            if value_type in value_types or _accept(value_types, value_type, arg_type):
                return value
            return generic(value, device)

        return pack_value, False

    if isinstance(arg_type, type) and hasattr(arg_type, "_type_") and arg_type not in _HALF:
        ctor = arg_type._type_

        def pack_scalar(value: Any, device: Any) -> Any:
            if type(value) in _SCALAR_PY:
                return ctor(value)
            if type(value) is arg_type:
                return ctor(value.value)
            return generic(value, device)

        return pack_scalar, False

    return generic, False


def _accept(accepted: set[Any], candidate: Any, target: Any) -> bool:
    """Whether ``candidate`` is Warp-equal to ``target``; remember it in ``accepted`` if so."""
    if _types_equal(candidate, target):
        accepted.add(candidate)
        return True
    return False


def _entry(kernel: Any, device: Any, block_dim: int) -> _Entry | Literal[False] | None:
    """
    Return ``kernel``'s cache entry on ``device``.

    ``None`` if absent or stale, ``False`` if the kernel is not eligible for the cached path.
    """
    cache = kernel.__dict__.get("_od_launch")
    if cache is None:
        return None
    key = (device.context, block_dim)
    entry = cache.get(key)
    if not entry:
        return entry
    module = kernel.module
    if (
        module.hashers is not entry.hashers
        or module.execs.get(key) is not entry.exec_
        or module.has_unresolved_static_expressions
    ):
        return None
    return entry


def _remember(kernel: Any, device: Any, block_dim: int) -> None:
    """After a ``wp.launch`` of ``kernel``, cache its launch state if it is eligible."""
    module = kernel.module
    key = (device.context, block_dim)
    exec_ = module.execs.get(key)
    if exec_ is None or block_dim not in module.hashers or module.has_unresolved_static_expressions:
        return
    cache = kernel.__dict__.setdefault("_od_launch", {})
    hooks = exec_.get_kernel_hooks(kernel)
    det = hooks.det_launch_meta
    if hooks.forward is None or (
        device.is_cuda
        and (
            hooks.cluster_dim > 1
            or (det is not None and det.needs_deterministic)
            or not kernel.grid_stride
        )
    ):
        cache[key] = False
        return
    cache[key] = _Entry(kernel, exec_, module.hashers, hooks, device.context, block_dim)


def launch(
    kernel: odt.Kernel,
    dim: int | Sequence[int],
    inputs: Sequence[Any] = (),
    outputs: Sequence[Any] = (),
    adj_inputs: Sequence[Any] = (),
    adj_outputs: Sequence[Any] = (),
    device: Any = None,  # a ``wp.DeviceLike``; ``Any`` because it is rebound to a ``Device``
    stream: Any = None,
    adjoint: bool = False,
    record_tape: bool = True,
    record_cmd: bool = False,
    max_blocks: int = 0,
    block_dim: int = 256,
) -> Any:
    """Launch ``kernel`` exactly as ``wp.launch`` would, with its resolution cached."""
    kernel_any: Any = kernel
    # The hot path: the same kernel launched again on the device and block size of its last cached
    # launch, outside any capture or tape -- most launches in a wrapper's loop. Every condition the
    # general path tests below is tested here, cheapest first; any miss falls through to it.
    hot = kernel_any.__dict__.get("_od_hot")
    if (
        hot is not None
        and hot[0] is device
        and hot[1] == block_dim
        and stream is None
        and not adjoint
        and not record_cmd
        and not adj_inputs
        and not adj_outputs
    ):
        entry = hot[2]
        runtime = _ctx.runtime
        module = entry.module
        config = wp.config
        if type(dim) is int:
            extent = (
                ((dim,), dim, 1) if 0 < dim <= entry.tid_limit and entry.kernel_dim == 1 else None
            )
        else:
            extent = _extent(dim, entry)
        if (
            extent is not None
            and len(inputs) + len(outputs) == entry.n_args
            and runtime.tape is None
            and runtime._apic_capture is None
            and not runtime.captures
            and not config.verify_cuda
            and not config.print_launches
            and not (entry.on_cpu and config.enable_cpu_blocks)
            and module.hashers is entry.hashers
            and module.execs.get(entry.key) is entry.exec_
            and not module.has_unresolved_static_expressions
        ):
            pool = entry.pool
            if pool:
                try:
                    block = pool.pop()
                except IndexError:
                    block = None
                if block is not None:
                    try:
                        if block.run(
                            extent,
                            inputs,
                            outputs,
                            device,
                            config.launch_array_access_mode is not _RELAXED,
                            max_blocks,
                            None if entry.on_cpu else device._stream.cuda_stream,
                        ):
                            return None
                    finally:
                        pool.append(block)
    runtime = _ctx.runtime
    if type(device) is not _Device:
        # ``_ctx.runtime`` is ``None`` until ``wp.init()``; Warp annotates it as always set.
        device = None if runtime is None else runtime.get_device(device)  # pyright: ignore[reportUnnecessaryComparison]
    if (
        device is None
        or (device.is_cpu and wp.config.enable_cpu_blocks)
        or stream is not None
        or adjoint
        or record_cmd
        or adj_inputs
        or adj_outputs
        or kernel_any.is_generic
        or runtime.tape is not None
        or runtime._apic_capture is not None
        or wp.config.verify_cuda
        or wp.config.print_launches
    ):
        return _fallback(
            kernel,
            dim,
            inputs,
            outputs,
            adj_inputs,
            adj_outputs,
            device,
            stream,
            adjoint,
            record_tape,
            record_cmd,
            max_blocks,
            block_dim,
        )
    asked_block_dim = block_dim
    if device.is_cpu:
        block_dim = 1  # Warp's own width for a CPU launch without cooperative blocks
    elif block_dim <= 0:
        block_dim = 256
    entry = _entry(kernel, device, block_dim)
    if not entry:
        return _slow(kernel, dim, inputs, outputs, device, max_blocks, block_dim, entry)
    kernel_any.__dict__["_od_hot"] = (device, asked_block_dim, entry)

    extent = _extent(dim, entry)
    if extent is None:
        return _slow(kernel, dim, inputs, outputs, device, max_blocks, block_dim, entry)

    packers = entry.packers
    n_args = len(inputs) + len(outputs)
    if n_args != len(packers):
        return _fallback(
            kernel,
            dim,
            inputs,
            outputs,
            (),
            (),
            device,
            None,
            False,
            record_tape,
            False,
            max_blocks,
            block_dim,
        )
    strict = wp.config.launch_array_access_mode is not _RELAXED
    hooks = entry.hooks
    current: Any = device._stream  # set on a CUDA device, ``None`` on the CPU
    if runtime.captures and not entry.on_cpu:
        # A CUDA graph capture records the launch itself (and copies its parameters into the
        # graph node), so the only thing ``wp.launch`` adds is keeping the module executable alive
        # until the graph is released.
        handle = current.cuda_stream
        if runtime.core.wp_cuda_stream_is_capturing(handle):
            graph = runtime.captures.get(runtime.core.wp_cuda_stream_get_capture_id(handle))
            if graph is not None:
                graph._retain_module_exec(entry.exec_)
    pool = entry.pool
    if pool:
        try:
            block = pool.pop()
        except IndexError:
            block = None
        if block is not None:
            try:
                if block.run(
                    extent,
                    inputs,
                    outputs,
                    device,
                    strict,
                    max_blocks,
                    None if entry.on_cpu else current.cuda_stream,
                ):
                    return None
            finally:
                pool.append(block)
    if entry.on_cpu:
        return _slow(kernel, dim, inputs, outputs, device, max_blocks, block_dim, entry)

    shape, size, coord_mult = extent
    bounds = _bounds_classes[len(shape)](shape)
    if coord_mult != 1:
        bounds.coord_mult = coord_mult
        bounds.size = size
    params = [bounds]
    i = 0
    for values in (inputs, outputs):
        for value in values:
            pack, is_array = packers[i]
            if (
                strict
                and is_array
                and value is not None
                and getattr(value, "device", device) != device
            ):
                return _fallback(
                    kernel,
                    dim,
                    inputs,
                    outputs,
                    (),
                    (),
                    device,
                    None,
                    False,
                    record_tape,
                    False,
                    max_blocks,
                    block_dim,
                )
            params.append(pack(value, device))
            i += 1

    n_params = len(params)
    array_type = _c_void_p_arrays.get(n_params)
    if array_type is None:
        array_type = _c_void_p_arrays[n_params] = ctypes.c_void_p * n_params
    kernel_params = array_type(*[ctypes.addressof(p) for p in params])
    if runtime.core.wp_cuda_launch_kernel(
        device.context,
        hooks.forward,
        bounds.size,
        max_blocks,
        block_dim,
        1,
        1,
        hooks.forward_smem_bytes,
        kernel_params,
        current.cuda_stream,
        None,
    ):
        _ctx._raise_cuda_launch_error(kernel_any, device, hooks, False)
    return None


def _extent(dim: Any, entry: _Entry) -> tuple[tuple[int, ...], int, int] | None:
    """
    Return ``dim`` as ``(shape, size, coord_mult)``, as ``_build_launch_bounds_from_tuple`` sets it.

    ``shape`` has the kernel's own rank: a shorter ``dim`` is padded with 1, a longer one folds its
    trailing extents into ``coord_mult``. ``None`` for anything that is not a tuple of positive
    ints within the ``wp.tid()`` extent limit.
    """
    kernel_dim = entry.kernel_dim
    if type(dim) is int:
        if dim <= 0 or dim > entry.tid_limit:
            return None
        if kernel_dim == 1:
            return (dim,), dim, 1
        return (dim,) + (1,) * (kernel_dim - 1), dim, 1
    if type(dim) is not tuple:
        dim = tuple(dim)
    n = len(dim)
    if n == 0 or n > 4:
        return None
    size = 1
    limit = entry.tid_limit
    for extent in dim:
        # Warp bounds every ``wp.tid()`` axis, not only the leading one; an oversized extent
        # goes to ``wp.launch``, whose exact check decides whether it raises.
        if type(extent) is not int or extent <= 0 or extent > limit:
            return None
        size *= extent
    if n == kernel_dim:
        return dim, size, 1
    if n < kernel_dim:
        return dim + (1,) * (kernel_dim - n), size, 1
    coord_mult = 1
    for extent in dim[kernel_dim:]:
        coord_mult *= extent
    return dim[:kernel_dim], size, coord_mult


def _fallback(
    kernel: odt.Kernel,
    dim: int | Sequence[int],
    inputs: Sequence[Any],
    outputs: Sequence[Any],
    adj_inputs: Sequence[Any],
    adj_outputs: Sequence[Any],
    device: wp.DeviceLike,
    stream: wp.Stream | None,
    adjoint: bool,
    record_tape: bool,
    record_cmd: bool,
    max_blocks: int,
    block_dim: int,
) -> Any:
    """``wp.launch`` itself, for every launch the cache does not cover."""
    return wp.launch(
        kernel,
        dim,
        inputs=inputs,
        outputs=outputs,
        adj_inputs=adj_inputs,
        adj_outputs=adj_outputs,
        device=device,
        stream=stream,
        adjoint=adjoint,
        record_tape=record_tape,
        record_cmd=record_cmd,
        max_blocks=max_blocks,
        block_dim=block_dim,
    )


def _slow(
    kernel: odt.Kernel,
    dim: int | Sequence[int],
    inputs: Sequence[Any],
    outputs: Sequence[Any],
    device: wp.Device,
    max_blocks: int,
    block_dim: int,
    entry: _Entry | Literal[False] | None,
) -> None:
    """Launch through ``wp.launch`` and, if the kernel had no cache entry, make one."""
    wp.launch(kernel, dim, inputs=inputs, outputs=outputs, device=device, max_blocks=max_blocks,
              block_dim=block_dim)  # fmt: skip
    if entry is None:
        _remember(kernel, device, block_dim)


# The widest block a debug build can launch (see ``launch_tiled``).
DEBUG_MAX_BLOCK_DIM = 256


def launch_tiled(
    kernel: odt.Kernel,
    dim: int | Sequence[int],
    inputs: Sequence[Any] = (),
    outputs: Sequence[Any] = (),
    device: wp.DeviceLike = None,
    block_dim: int = 256,
    **kwargs: Any,
) -> Any:
    """``wp.launch_tiled`` through [`launch`][ordito._launch.launch]."""
    if type(device) is not _Device:
        device = wp.get_device(device)
    if block_dim > DEBUG_MAX_BLOCK_DIM and wp.config.mode == "debug":
        # A ``--device-debug`` build runs at -O0 and spends up to the 255-register cap per thread,
        # so a 512- or 1 024-lane block exceeds the 64 K-register file and the launch fails with
        # CUDA error 701 (the one-block ear-clip, RDP and CG kernels: 39-56 registers released,
        # 163-255 in debug). 256 lanes always fit 255 registers. Every kernel launched wider
        # strides by ``wp.block_dim()`` (it already runs at width 1 on the CPU device), so the
        # narrower block is the same walk; only float reduction order moves.
        block_dim = DEBUG_MAX_BLOCK_DIM
    if kwargs or (device.is_cpu and wp.config.enable_cpu_blocks):
        return wp.launch_tiled(kernel, dim=dim, inputs=inputs, outputs=outputs, device=device,
                               block_dim=block_dim, **kwargs)  # fmt: skip
    dim = (dim,) if isinstance(dim, int) else tuple(dim)
    if device.is_cpu:
        block_dim = 1  # one lane a block, as ``wp.launch_tiled`` resolves it there
    return launch(kernel, (*dim, block_dim), inputs, outputs, device=device, block_dim=block_dim)


_map_kernels: dict[tuple[Any, ...], tuple[odt.Kernel, tuple[set[Any], ...]]] = {}
_is_array = _types.is_array


def map(  # noqa: A001 - mirrors ``wp.map``
    func: Any, *inputs: Any, out: Any = None, block_dim: int = 256, device: wp.DeviceLike = None
) -> Any:
    """
    ``wp.map`` with its kernel lookup cached, launched through [`launch`][ordito._launch.launch].

    The cache key is ``wp.map``'s own -- per input the array class, dtype, rank and broadcast mask,
    or the scalar's type -- plus the output classes. Anything else (no output, an input that is
    neither an array nor a plain scalar or vector, a gradient-tracked input) is ``wp.map`` itself.
    """
    raw_out: Any = (
        out  # ``out`` is narrowed by the ``isinstance`` below; ``wp.map`` wants it as given
    )
    key = [func]  # the object, not id(): a cached id could be recycled by a new function
    shape = None
    broadcast = False
    for value in inputs:
        if _is_array(value):
            value_shape = value.shape
            if shape is None:
                shape = value_shape
                if device is None:
                    device = value.device
            elif value_shape != shape:
                broadcast = True
            if getattr(value, "requires_grad", False):
                return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
            key.append((type(value), value.dtype, value.ndim, tuple(d == 1 for d in value_shape)))
        else:
            value_type = type(value)
            if value_type not in _SCALAR_PY and not (
                hasattr(value_type, "_wp_scalar_type_") or value_type in _types.scalar_types
            ):
                return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
            key.append(value_type)
    if out is None or shape is None or broadcast:
        return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
    outputs = out if isinstance(out, (list, tuple)) else (out,)
    for o in outputs:
        if not _is_array(o) or o.shape != shape:
            return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
        key.append((type(o), o.dtype))
    key = tuple(key)
    cached = _map_kernels.get(key)
    if cached is None:
        kernel: Any = wp.map(
            func, *inputs, out=raw_out, return_kernel=True, block_dim=block_dim, device=device
        )
        out_dtypes = tuple({arg.type.dtype} for arg in kernel.adj.args[len(inputs) :])
        if len(out_dtypes) != len(outputs):
            return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
        cached = _map_kernels[key] = (kernel, out_dtypes)
    kernel, out_dtypes = cached
    for o, dtypes in zip(outputs, out_dtypes, strict=True):
        if o.dtype not in dtypes and not _accept(dtypes, o.dtype, next(iter(dtypes))):
            return wp.map(func, *inputs, out=raw_out, block_dim=block_dim, device=device)
    launch(kernel, shape, inputs, outputs, device=device, block_dim=block_dim)
    return out


# -- Warp's utility wrappers ---------------------------------------------------------------------
#
# ``wp.utils.array_scan``, ``wp.utils.radix_sort_pairs``, ``wp.copy`` and ``array.fill_`` /
# ``zero_`` are each one native call behind several microseconds of validation, dtype dispatch and
# API-capture bookkeeping. For the case every ordito call site is in -- contiguous CUDA arrays on
# one device, no API capture active -- the functions below make the same native call directly;
# anything else, including every input Warp would reject, is handed to Warp unchanged, so errors
# and the edge cases stay Warp's. The native scan and sort take no context argument and run on the
# current CUDA context, so each is called with the arrays' context pushed, as Warp's own wrappers
# do from 1.20 on (GH-2262): otherwise arrays on a device other than the current one are scanned
# or sorted on the wrong device.

_SCAN_NATIVE = {
    _types.int32: "wp_array_scan_int_device",
    _types.int64: "wp_array_scan_int64_device",
    _types.float32: "wp_array_scan_float_device",
    _types.float64: "wp_array_scan_double_device",
}
_SORT_NATIVE = {
    _types.int32: ("wp_radix_sort_pairs_int_device", 32),
    _types.uint32: ("wp_radix_sort_pairs_uint_device", 32),
    _types.float32: ("wp_radix_sort_pairs_float_device", 32),
    _types.int64: ("wp_radix_sort_pairs_int64_device", 64),
    _types.uint64: ("wp_radix_sort_pairs_uint64_device", 64),
    _types.float64: ("wp_radix_sort_pairs_double_device", 64),
}
_scan_dispatch: dict[Any, tuple[Any, int, int, tuple[int, ...]] | None] = {}


def _plain_cuda(runtime: Any, *arrays: Any) -> bool:
    """Whether every array is a contiguous ``wp.array`` on one CUDA device, outside API capture."""
    return _plain(runtime, *arrays) and arrays[0].device.is_cuda


def _plain(runtime: Any, *arrays: Any) -> bool:
    """Whether every array is a contiguous ``wp.array`` on one device, outside API capture."""
    if runtime is None or runtime._apic_capture is not None:
        return False
    device = arrays[0].device
    for arr in arrays:
        if type(arr) is not _ARRAY or not arr.is_contiguous or arr.device is not device:
            return False
    return True


def _scan_native(dtype: Any) -> tuple[Any, int, int, tuple[int, ...]] | None:  # cuda only
    """
    ``(native function, components, element bytes, trailing arguments)`` scanning ``dtype``.

    ``None`` for a dtype the native scans do not take. The trailing arguments are the
    caller-provided scratch pointer and size Warp 1.20 appended to the native prototype (GH-2247),
    passed as ``(0, 0)`` so the scan allocates its own; empty on the seven-argument prototype of
    earlier versions.
    """
    if dtype not in _scan_dispatch:
        native = None
        if _types.type_is_scalar(dtype) or _types.type_is_vector(dtype):
            name = _SCAN_NATIVE.get(_types.type_scalar_type(dtype))
            if name is not None:
                function = getattr(_ctx.runtime.core, name)
                native = (
                    function,
                    _types.type_size(dtype),
                    _type_size(dtype),
                    (0, 0) if len(function.argtypes) > 7 else (),
                )
        _scan_dispatch[dtype] = native
    return _scan_dispatch[dtype]


def array_scan(in_array: Any, out_array: Any, inclusive: bool = True) -> None:
    """
    ``wp.utils.array_scan``, calling the native scan directly for contiguous CUDA arrays.

    While [`ordito.config.is_deterministic`][ordito.config.is_deterministic] holds (read at the
    call), an inclusive ``float32`` scan on CUDA takes the fixed-order tile scan of
    ``kernels/array.py`` (``float_scan_chunks``) instead of CUB's, whose decoupled look-back sums
    in arrival order and so moves the last bits of the result from call to call. It costs two
    launches and a small allocation over CUB's one call once the input spans more than one
    ``FLOAT_SCAN_CHUNK`` (and is cheaper below that). Every other scan is exact (integers) or
    already sequential (the CPU device), and ignores the setting.

    An inclusive CUDA scan of ``int32`` vectors with ``INT_VECTOR_SCAN_MIN_COMPONENTS`` or more
    components takes a tile scan at the sizes where it beats Warp's component-by-component one
    (``_int_vector_scan``).
    """
    runtime = _ctx.runtime
    size = in_array.size
    dtype = in_array.dtype
    if (
        size
        and out_array.size == size
        and out_array.dtype is dtype
        and _plain_cuda(runtime, in_array, out_array)
    ):
        if inclusive and dtype is _types.float32 and is_deterministic():
            _float_scan_fixed_order(in_array, out_array, size)
            return
        native = _scan_native(dtype)
        if native is not None:
            function, components, itemsize, scratch = native
            if (
                inclusive
                and components >= INT_VECTOR_SCAN_MIN_COMPONENTS
                and _types.type_scalar_type(dtype) is _types.int32
                and (size <= INT_VECTOR_SCAN_UP_TO or size * itemsize >= INT_VECTOR_SCAN_FROM_BYTES)
            ):
                _int_vector_scan(in_array, out_array, size)
                return
            # The CUDA scan returns ``False`` when it fails (an out-of-memory scratch allocation
            # used to launch the scan on a null buffer and leave ``out_array`` partly unwritten);
            # ``wp.utils.array_scan`` raises on it, and so does this path.
            core = runtime.core
            core.wp_cuda_context_push_current(in_array.device.context)
            try:
                status = function(
                    in_array.ptr,
                    out_array.ptr,
                    size,
                    itemsize,
                    itemsize,
                    components,
                    inclusive,
                    *scratch,
                )
            finally:
                core.wp_cuda_context_pop_current()
            if not status:
                raise RuntimeError(runtime.get_error_string())
            return
    wp.utils.array_scan(in_array, out_array, inclusive=inclusive)


_kernel_array: Any = None


def block_partials(n_blocks: int, width: int, dtype: Any, device: Any) -> tuple[Any, int]:
    """
    Allocate the zeroed buffer of a block commit; return it and the ``stride`` its kernel takes.

    ``kernels/reduce.store_block_sum`` / ``store_block_total`` store each of the ``n_blocks``
    blocks' ``width`` sums in a row of it, and the last block to finish adds the rows in a fixed
    order into the first ``width`` slots, where the caller reads them: ``width`` result slots, a
    ticket counter and ``n_blocks`` rows. While
    [`ordito.config.is_deterministic`][ordito.config.is_deterministic] is off (read at the call)
    the buffer is the ``width`` result slots alone, which the blocks ``atomic_add`` into in
    arrival order; a caller that reads more than the first ``width`` slots tells the two apart by
    the buffer's size.
    """
    return zeros(block_partials_size(n_blocks, width), dtype=dtype, device=device), width


def block_partials_size(n_blocks: int, width: int) -> int:
    """
    Return the length of the buffer [`block_partials`][ordito._launch.block_partials] allocates.

    For a caller cutting that buffer out of a zeroed allocation it shares with other tables
    ([`carve`][ordito._launch.carve]): ``width`` with the deterministic setting off, else the
    result slots, the ticket and ``n_blocks`` rows.
    """
    if not is_deterministic():
        return width
    return (n_blocks + 1) * width + 1


_kernel_reduce: Any = None
_off_pass: Any = None
# Above this many terms per slot no headroom keeps two words' sums inside ``int64``.
_MAX_GROUP_SUM_HEADROOM = 31


class GroupSums(NamedTuple):
    """
    The buffers of one per-group sum (``kernels/reduce.py``'s exact group sums), from `group_sums`.

    ``out`` is the ``(n_groups,)`` result in the caller's dtype: with
    [`ordito.config.is_deterministic`][ordito.config.is_deterministic] off it is the zeroed float
    accumulator the scatter adds into in arrival order, and on it is written by
    `finish_group_sums`. ``launch_pass`` is the ``kernels/reduce.GroupSumPass`` the scattering
    kernel takes, launched once per entry of ``phases``: ``(0,)`` when off, ``(1,)`` when a bound
    makes the field pass unnecessary, else ``(0, 1)`` (pass 0 raises the group fields, pass 1 adds
    the words). ``words`` is the fields-and-words buffer, ``None`` when off. ``out`` is ``None``
    with the setting on for ``group_sums(fused=True)``, whose consumer reads the words itself.
    """

    out: Any
    launch_pass: Any
    phases: tuple[int, ...]
    words: Any

    def add_only(self) -> GroupSums:
        """Return these sums with pass 1 alone: a loop's rounds once its fields bound every term."""
        return self._replace(phases=self.phases[-1:])


def group_sums(
    n_groups: int,
    dtype: Any,
    max_terms: int,
    device: Any,
    *,
    bound: float | None = None,
    shared_scale: bool = False,
    fused: bool = False,
) -> GroupSums:
    """
    Allocate a per-group sum of ``dtype`` over ``n_groups`` groups, per the deterministic setting.

    Off: the zeroed ``(n_groups,)`` accumulator alone, the arrival-order scatter's own allocation,
    and a pass whose empty buffer makes ``kernels/scatter.scatter_add`` an ``atomic_add``. On: the
    result and one zeroed ``int64`` buffer holding the group fields and the fixed-point words, one
    word per component for a ``float32`` component and two for a ``float64`` one. ``max_terms``
    bounds the terms any one component of a group receives (the total term count is always safe)
    and sets the headroom: the smaller, the finer the words.

    ``bound`` promises that no term's magnitude exceeds it: one field shared by every group is set
    from it and pass 0 is skipped (a term that breaks the promise makes every group NaN).
    ``shared_scale`` keeps pass 0 but finds one field for every group: no gathered field read in
    either pass, at the cost of setting every group's precision from the largest term overall.

    ``fused`` is the consumer-fused finish: the kernel that reads the sums takes ``out`` and
    ``launch_pass`` and reads each group through ``kernels/reduce.read_group_sum`` (a vector sum
    through ``read_group_sum_vector``), so with the setting on no result is allocated (``out`` is
    ``None``) and `finish_group_sums` is not called. Off, it changes nothing.
    """
    if not is_deterministic():
        return GroupSums(
            zeros(n_groups, dtype=dtype, device=device), empty_group_sum_pass(), (0,), None
        )
    kernel_reduce = _group_sum_kernels()
    two_words, size = kernel_reduce.GROUP_SUM_LAYOUTS[dtype]
    n_slots = n_groups * size
    headroom = max(max_terms - 1, 0).bit_length()
    if headroom > _MAX_GROUP_SUM_HEADROOM:
        raise ValueError(f"a group sum takes at most 2**31 terms per slot, not {max_terms}.")
    base_field = 0
    if bound is not None:
        (bits,) = struct.unpack("<q", struct.pack("<d", abs(float(bound))))
        base_field = (bits >> 52) & 2047
    n_fields = 1 if shared_scale or bound is not None else n_groups
    words = zeros(n_fields + (2 if two_words else 1) * n_slots, dtype=_types.int64, device=device)
    launch_pass = kernel_reduce.GroupSumPass()
    launch_pass.words = words
    launch_pass.n_fields = n_fields
    launch_pass.n_slots = n_slots
    launch_pass.base_field = base_field
    launch_pass.headroom = headroom
    phases = (1,) if bound is not None else (0, 1)
    out = None if fused else empty(n_groups, dtype=dtype, device=device)
    return GroupSums(out, launch_pass, phases, words)


def empty_group_sum_pass() -> Any:
    """
    Return the ``kernels/reduce.GroupSumPass`` holding no words: a group sum's off-mode pass.

    ``kernels/scatter.scatter_add`` then adds atomically and ``kernels/reduce.read_group_sum``
    reads the accumulator. A kernel taking a pass it never reads (a branch of a selector that sums
    nothing) is handed this one, shared by every call.
    """
    global _off_pass
    if _off_pass is None:
        _off_pass = _group_sum_kernels().GroupSumPass()
    return _off_pass


def _group_sum_kernels() -> Any:
    """Return ``kernels/reduce``, imported on first use so ``_launch`` stays kernel-free."""
    global _kernel_reduce
    if _kernel_reduce is None:
        from ordito.kernels import reduce as kernel_reduce

        _kernel_reduce = kernel_reduce
    return _kernel_reduce


def launch_group_sums(
    kernel: Any,
    dim: Any,
    inputs: Sequence[Any],
    sums: GroupSums,
    outputs: Sequence[Any] = (),
    device: Any = None,
    block_dim: int | None = None,
) -> None:
    """
    Launch a scattering kernel once per pass of ``sums``.

    The kernel takes ``inputs``, then the ``GroupSumPass``, then ``sums.out``, then ``outputs``
    (``kernels/scatter.scatter_add``'s caller convention), so with the setting off this is the one
    launch the arrival-order scatter issued. The pass is set before each launch, which copies it
    (a graph capture records each launch's copy). A ``block_dim`` launches a tiled kernel
    ([`launch_tiled`][ordito._launch.launch_tiled]) at that width.
    """
    launch_pass = sums.launch_pass
    for phase in sums.phases:
        if sums.words is not None:
            launch_pass.phase = phase
        if block_dim is not None:
            launch_tiled(
                kernel,
                dim=dim,
                inputs=[*inputs, launch_pass],
                outputs=[sums.out, *outputs],
                device=device,
                block_dim=block_dim,
            )
            continue
        launch(
            kernel,
            dim=dim,
            inputs=[*inputs, launch_pass],
            outputs=[sums.out, *outputs],
            device=device,
        )


def finish_group_sums(sums: GroupSums, *, clear: bool = False) -> Any:
    """
    Write the sums into ``sums.out`` (setting on; nothing to do off) and return it.

    ``clear`` leaves the words zeroed for a loop's next round over the same ``sums``.
    """
    if sums.words is not None:
        out = sums.out
        launch(
            _kernel_reduce.FINISH_GROUP_SUMS[out.dtype],
            dim=out.shape[0],
            inputs=[sums.launch_pass, 1 if clear else 0],
            outputs=[out],
            device=out.device,
        )
    return sums.out


# An inclusive scan of ``int32`` vectors of at least this many components takes the tile scan
# (``kernels/array.int_vector_scan_kernels``) on CUDA up to ``INT_VECTOR_SCAN_UP_TO`` entries and
# again from ``INT_VECTOR_SCAN_FROM_BYTES``, and Warp's component-by-component scan in between,
# where the array stays in L2 and its ``K`` strided passes cost less than the tile scan's lane runs
# (RTX 5090, device time new/Warp: 3, 4, 5 and 10 components 0.69-0.76x, 0.57-0.62x, 0.45-0.53x
# and 0.30-0.34x at 16 k-262 k entries; 0.60-0.99x at 524 k; 0.88-1.86x at 1-2 M below 56 MiB;
# 4 components at 4 M 0.50x, 5 at 4 M 0.42x, 10 at 2-4 M 0.27-0.28x, 5 at 28 M 0.63x). Two
# components lose at every size (1.2-2.4x): Warp's two passes are cheap. Re-probe on another L2.
INT_VECTOR_SCAN_MIN_COMPONENTS = 3
INT_VECTOR_SCAN_UP_TO = 1 << 19
INT_VECTOR_SCAN_FROM_BYTES = 56 << 20


def _int_vector_scan(in_array: Any, out_array: Any, size: int) -> None:  # cuda only
    """Scan a contiguous CUDA ``int32`` vector array inclusively, in place or not, in tiles."""
    global _kernel_array
    kernel_array = _kernel_array
    if kernel_array is None:
        from ordito.kernels import array as kernel_array

        _kernel_array = kernel_array
    totals_kernel, scan_kernel = kernel_array.int_vector_scan_kernels(in_array.dtype)
    chunk = kernel_array.INT_VECTOR_SCAN_CHUNK
    n_chunks = (size + chunk - 1) // chunk
    device = in_array.device
    block_dim = kernel_array.INT_VECTOR_SCAN_BLOCK_DIM
    totals = None
    if n_chunks > 1:
        totals = empty(n_chunks, dtype=in_array.dtype, device=device)
        launch_tiled(totals_kernel, dim=n_chunks, inputs=[in_array, totals],
                     block_dim=block_dim, device=device)  # fmt: skip
    launch_tiled(scan_kernel, dim=n_chunks, inputs=[in_array, totals, out_array],
                 block_dim=block_dim, device=device)  # fmt: skip


def _float_scan_fixed_order(in_array: Any, out_array: Any, size: int) -> None:  # cuda only
    """Scan a contiguous CUDA ``float32`` array inclusively, the same bits on every call."""
    global _kernel_array
    kernel_array = _kernel_array
    if kernel_array is None:
        # Imported on first use, so that ``_launch`` stays kernel-free at import (``ordito`` is
        # lazy).
        from ordito.kernels import array as kernel_array

        _kernel_array = kernel_array
    chunk = int(kernel_array.FLOAT_SCAN_CHUNK)
    n_chunks = (size + chunk - 1) // chunk
    device = in_array.device
    block_dim = kernel_array.FLOAT_SCAN_BLOCK_DIM
    if n_chunks == 1:
        launch_tiled(kernel_array.float_scan_single_chunk, dim=1, inputs=[in_array, out_array],
                     block_dim=block_dim, device=device)  # fmt: skip
        return
    totals = empty(n_chunks, dtype=_types.float32, device=device)
    launch_tiled(kernel_array.float_scan_chunk_totals, dim=n_chunks, inputs=[in_array, totals],
                 block_dim=block_dim, device=device)  # fmt: skip
    launch_tiled(kernel_array.float_scan_chunks, dim=n_chunks, inputs=[in_array, totals, out_array],
                 block_dim=block_dim, device=device)  # fmt: skip


# A launch over a ranked bitmask's set bits takes a thread a set bit on CUDA from this many bits,
# when at most one bit in ``SET_BIT_RANK_DENSITY`` is set (``kernels/array.launched_set_bit``),
# and a thread a position otherwise. The rank launch's search of the ranks is latency it pays once:
# flagged halfedge keys, new/old, ``dragon`` (2.6 M bits) 0.55x at 0.5 % set and 0.71x at 10 %,
# ``lucy`` (84 M) 0.07x and 0.59x, both about even at 21 %; ``sphere_large`` (1 M) even,
# ``tangle_torus`` (0.5 M) and the 80 k-face meshes +1-2 us. The CPU device, whose launch runs its
# threads one after another, keeps the thread a position: ``k`` searches cost a dense rim more than
# ``n`` lookups (``boundary_edges`` on ``rim_long`` 1.53x).
SET_BIT_RANK_FROM_BITS = 1 << 20
SET_BIT_RANK_DENSITY = 8


def set_bit_launch(n_bits: int, count: int, device: Any) -> tuple[int, bool]:
    """
    ``(dim, by_rank)`` for a kernel over a ranked bitmask's ``count`` set bits of ``n_bits``.

    What ``kernels/array.launched_set_bit`` reads its thread index against: ``count`` threads,
    one per set bit, where ``by_rank``, else ``n_bits``, one per position. A mask of several class
    rows whose positions share one item (``kernels/seams.flagged_uv_halfedge``) passes the item
    count as ``n_bits`` and launches a thread an item when not ``by_rank``.
    """
    by_rank = (
        device.is_cuda
        and n_bits >= SET_BIT_RANK_FROM_BITS
        and count * SET_BIT_RANK_DENSITY <= n_bits
    )
    return (count if by_rank else n_bits), by_rank


def key_bits(bound: int) -> int:
    """
    Radix-sort ``end_bit`` for keys in ``[0, bound)``: the bits of ``bound - 1``, in ``[1, 64]``.

    One bit at least, since a sort of zero bits is no sort, and at most the 64 of a ``uint64`` key.
    """
    return min(64, max(1, (bound - 1).bit_length()))


def key_radix(bound: int) -> int:
    """
    Return the power of two from ``bound`` up, to pack a sort's ``(minor, major)`` keys against.

    Keys only compared, or unpacked by the same radix, order alike by any radix from ``bound`` up.
    By a power of two every sort digit is made of the indices' own bits, which neighbouring items
    share, and the host sort scatters them in cache: 0.65-0.9x its time on the edge keys of 18 k to
    438 k vertices, scrambled or not. CUDA's is indifferent.
    """
    return 1 << (bound - 1).bit_length()


def radix_sort_pairs(
    keys: Any, values: Any, count: int, begin_bit: int = 0, end_bit: int | None = None
) -> None:
    """``wp.utils.radix_sort_pairs``, calling the native sort directly for contiguous CUDA keys."""
    runtime = _ctx.runtime
    native = _SORT_NATIVE.get(keys.dtype)
    if (
        native is not None
        and type(count) is int
        and count > 0
        and keys.size >= 2 * count
        and values.size >= 2 * count
        and _type_size(values.dtype) in (4, 8)
        and _plain_cuda(runtime, keys, values)
    ):
        name, width = native
        if end_bit is None:
            end_bit = width
        if type(begin_bit) is int and type(end_bit) is int and 0 <= begin_bit <= end_bit <= width:
            if begin_bit != end_bit:
                core = runtime.core
                core.wp_cuda_context_push_current(keys.device.context)
                try:
                    getattr(core, name)(
                        keys.ptr, values.ptr, count, begin_bit, end_bit, _type_size(values.dtype)
                    )
                finally:
                    core.wp_cuda_context_pop_current()
            return
    wp.utils.radix_sort_pairs(keys, values, count, begin_bit=begin_bit, end_bit=end_bit)


def copy(dest: Any, src: Any, dest_offset: int = 0, src_offset: int = 0, count: int = 0) -> None:
    """``wp.copy``, calling the native copy directly between contiguous arrays on one device."""
    runtime = _ctx.runtime
    if (
        type(dest_offset) is int
        and type(src_offset) is int
        and type(count) is int
        and dest_offset >= 0
        and src_offset >= 0
        and count >= 0
        and _plain(runtime, dest, src)
    ):
        itemsize = _type_size(src.dtype)
        if _type_size(dest.dtype) == itemsize:
            if count == 0:
                count = src.size
            if src_offset + count <= src.size and dest_offset + count <= dest.size:
                if count == 0:
                    return
                device = dest.device
                if device.is_cpu:
                    runtime.core.wp_memcpy_h2h(
                        dest.ptr + dest_offset * itemsize,
                        src.ptr + src_offset * itemsize,
                        count * itemsize,
                    )
                    return
                if not runtime.core.wp_memcpy_d2d(
                    device.context,
                    dest.ptr + dest_offset * itemsize,
                    src.ptr + src_offset * itemsize,
                    count * itemsize,
                    device._stream.cuda_stream,
                ):
                    raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")
                return
    wp.copy(dest, src, dest_offset=dest_offset, src_offset=src_offset, count=count)


def copy_to_host(dest: Any, src: Any, src_offset: int, count: int) -> None:  # cuda only
    """
    ``wp.copy(dest, src, src_offset=src_offset, count=count)`` into a pageable host buffer.

    The one native device-to-host copy for a contiguous CUDA ``src`` and a contiguous CPU ``dest``
    of the same element size, outside any capture, on ``src``'s current stream -- what
    ``wp.copy`` issues there, without its validation. A pageable destination makes the copy return
    only once it has landed, which is what a readback relies on. Anything else, including every
    input Warp would reject, goes to ``wp.copy``.
    """
    runtime = _ctx.runtime
    if (
        runtime is not None  # pyright: ignore[reportUnnecessaryComparison]
        and runtime._apic_capture is None
        and not runtime.captures
        and type(src) is _ARRAY
        and type(dest) is _ARRAY
        and src.is_contiguous
        and dest.is_contiguous
        and type(src_offset) is int
        and type(count) is int
        and 0 <= src_offset
        and 0 < count
        and src_offset + count <= src.size
        and count <= dest.size
        and not dest.pinned
    ):
        # Both are allocated arrays here (a size of at least ``count > 0``), so neither has a
        # ``None`` device or pointer, which Warp's annotations allow.
        device: Any = src.device
        dest_device: Any = dest.device
        src_ptr: Any = src.ptr
        itemsize = _type_size(src.dtype)
        if device.is_cuda and dest_device.is_cpu and _type_size(dest.dtype) == itemsize:
            if not runtime.core.wp_memcpy_d2h(
                device.context,
                dest.ptr,
                src_ptr + src_offset * itemsize,
                count * itemsize,
                device._stream.cuda_stream,
            ):
                raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")
            return
    wp.copy(dest, src, src_offset=src_offset, count=count)


def fill_(arr: Any, value: Any) -> None:
    """``arr.fill_(value)``, as one native memset or memtile for a contiguous scalar array."""
    runtime = _ctx.runtime
    if arr.size and _plain(runtime, arr):
        dtype = arr.dtype
        ctor: Any = getattr(dtype, "_type_", None)
        if ctor in _SCALAR_CHARS and dtype not in _HALF and not issubclass(dtype, ctypes.Array):
            device = arr.device
            if _is_zero(value):
                _clear(runtime, device, arr.ptr, arr.size * _type_size(dtype))
                arr._is_read = False
                return
            value_type = type(value)
            if value_type in _SCALAR_PY or value_type is dtype:
                cvalue = ctor(value if value_type in _SCALAR_PY else value.value)
                if device.is_cpu:
                    runtime.core.wp_memtile_host(
                        arr.ptr, ctypes.byref(cvalue), ctypes.sizeof(cvalue), arr.size
                    )
                else:
                    runtime.core.wp_memtile_device(
                        device.context,
                        arr.ptr,
                        ctypes.byref(cvalue),
                        ctypes.sizeof(cvalue),
                        arr.size,
                    )
                arr._is_read = False
                return
    arr.fill_(value)


def _clear(runtime: Any, device: Any, ptr: Any, n_bytes: int) -> None:
    """Zero ``n_bytes`` from ``ptr`` with the device's native memset."""
    if device.is_cpu:
        runtime.core.wp_memset_host(ptr, 0, n_bytes)
    else:
        runtime.core.wp_memset_device(device.context, ptr, 0, n_bytes, _WP_CURRENT_STREAM)


def pattern(values: Sequence[Any], dtype: Any, device: Any) -> Any:
    """
    ``array(values, dtype, device)`` for a few host scalars: one native fill, no upload.

    On a CUDA device outside capture the scalars are written by one ``wp_memtile_device`` of their
    packed bytes (passed to the fill kernel by value, so nothing is staged from host memory) into a
    stamped [`empty`][ordito._launch.empty] buffer; anything else -- the CPU device, a vector or
    half dtype -- is [`array`][ordito._launch.array].
    """
    if type(device) is not _Device:
        # ``_ctx.runtime`` is ``None`` until ``wp.init()``; Warp annotates it as always set.
        device = None if _ctx.runtime is None else _ctx.runtime.get_device(device)  # pyright: ignore[reportUnnecessaryComparison]
    runtime = _ctx.runtime
    ctor: Any = getattr(dtype, "_type_", None)
    if (
        device is not None
        and device.is_cuda
        and values
        and ctor in _SCALAR_CHARS
        and dtype not in _HALF
        and not issubclass(dtype, ctypes.Array)
        and not runtime.captures
        and runtime._apic_capture is None
    ):
        arr = empty(len(values), dtype=dtype, device=device)
        if type(arr) is _ARRAY:
            packed = (ctor * len(values))(*values)
            runtime.core.wp_memtile_device(
                device.context, arr.ptr, ctypes.byref(packed), ctypes.sizeof(packed), 1
            )
            return arr
    return array(list(values), dtype=dtype, device=device)


def zero_(arr: Any) -> None:
    """``arr.zero_()``, as one native memset for a contiguous array."""
    runtime = _ctx.runtime
    if arr.size and _plain(runtime, arr):
        _clear(runtime, arr.device, arr.ptr, arr.size * _type_size(arr.dtype))
        arr._is_read = False
        return
    arr.zero_()


# -- allocation ------------------------------------------------------------------------------------
#
# ``wp.empty`` builds an array through ``wp.array.__init__`` -> ``_init_new``: a dozen attribute
# writes, a shape canonicalisation, a stride loop, an allocator lookup and an APIC probe. For an
# allocation outside any capture every one of those is fixed by ``(dtype, rank, context)``
# except the shape, the strides, the size and the pointer, so ``empty`` stamps a cached template of
# a real array's attributes and patches those four -- the same trick ``array.split`` uses for views.
# ``__del__`` reads only ``device``, ``ptr``, ``deleter``, ``_allocator`` and ``capacity``, all of
# which are set exactly as ``_init_new`` sets them.

_new_array = object.__new__
_alloc_templates: dict[tuple[Any, ...], tuple[dict[str, Any], Any, int, bool]] = {}
_type_size = _types.type_size_in_bytes
_PY_DTYPES = {int: _types.int32, float: _types.float32, bool: _types.bool}
_WP_CURRENT_STREAM = ctypes.c_void_p(0xFFFFFFFFFFFFFFFF)


# Warp's two CUDA allocators call natives that make the context current themselves
# (``wp_alloc_device_async`` / ``_default`` and the matching frees open a native ``ContextGuard``),
# so the Python-side push and pop Warp wraps around each allocation and each free are two redundant
# native calls. An array stamped from these allocators allocates without them and carries a
# subclass of its allocator that says so to ``array.__del__``; every other Warp reader of
# ``_allocator`` tests it with ``isinstance``, which the subclass satisfies.
_unguarded_classes: dict[type[Any], type[Any]] = {}


# ``CU_EVENT_DISABLE_TIMING``: the event only orders work.
_EVENT_DISABLE_TIMING = 2
_free_order_events: dict[int, int] = {}
_free_order_lock = threading.Lock()


def _deallocate_in_stream_order(self: Any, ptr: Any, _size_in_bytes: int) -> None:  # cuda only
    """
    Free a pool block only after the work queued on a non-blocking current stream.

    Warp frees every pool block on the legacy default stream, which does not wait for a
    non-blocking stream (a torch side stream, the pattern of the streams guide). ordito drops
    temporaries while kernels using them may still be queued there, such as the fronts arena of a
    first sparse Cholesky factorization. With the pool's release threshold at its default of 0, a
    synchronization in any thread then returns the block to the driver under those kernels: an
    illegal memory access, which leaves the context unusable. So the legacy stream first waits for
    the current stream, through one event per context, and the free follows that wait. On a
    blocking or the legacy stream, and while any graph is recorded, the free is Warp's own.
    """
    runtime = _ctx.runtime
    # ``_ctx.runtime`` is ``None`` at interpreter shutdown; Warp annotates it as always set.
    if runtime is not None and not runtime.captures and runtime._apic_capture is None:  # pyright: ignore[reportUnnecessaryComparison]
        current = self.device._stream
        if current is not None and current.cuda_stream and not current.is_blocking:
            core = runtime.core
            context = self.device.context
            with _free_order_lock:
                event = _free_order_events.get(context)
                if event is None:
                    event = core.wp_cuda_event_create(context, _EVENT_DISABLE_TIMING)
                    _free_order_events[context] = event
                # The wait is enqueued at once, so one event serves every free under the lock.
                core.wp_cuda_stream_wait_stream(None, current.cuda_stream, event, False)
                core.wp_free_device_async(context, ptr, None)
            return
    _ctx.runtime.core.wp_free_device_async(self.device.context, ptr, None)


def _unguarded(allocator: Any) -> Any | None:  # cuda only
    """
    ``allocator`` as an instance of a subclass freeing without the Python context guard.

    A pool allocator's subclass also frees only after the work of a non-blocking current stream
    ([`_deallocate_in_stream_order`][ordito._launch._deallocate_in_stream_order]).
    """
    cls = type(allocator)
    if cls not in (_ctx.CudaMempoolAllocator, _ctx.CudaDefaultAllocator):
        return None
    sub = _unguarded_classes.get(cls)
    if sub is None:
        members: dict[str, Any] = {"deallocate_requires_context_guard": False}
        if cls is _ctx.CudaMempoolAllocator:
            members["deallocate"] = _deallocate_in_stream_order
        sub = _unguarded_classes[cls] = type(f"_Unguarded{cls.__name__}", (cls,), members)
    shim = object.__new__(sub)
    shim.__dict__.update(allocator.__dict__)
    return shim


def _template(dtype: Any, ndim: int, device: Any) -> tuple[dict[str, Any], Any, int, bool] | None:
    key = (dtype, ndim, device.context)
    template = _alloc_templates.get(key)
    # A template records the allocator it was made with; ``wp.set_mempool_enabled`` or a custom
    # allocator installed since then must be honoured, so a changed allocator rebuilds it.
    if template is None or template[1] is not device.get_allocator():
        probe = wp.empty((1,) * ndim, dtype=dtype, device=device)
        state = dict(probe.__dict__)
        if state.get("_apic_capture_origin") is not None or state["_requires_grad"]:
            return None
        for name in ("ptr", "shape", "strides", "size", "capacity"):
            state.pop(name)
        allocator = probe._allocator
        shim = _unguarded(allocator)
        if shim is not None:
            state["_allocator"] = shim
            state["deleter"] = shim.deallocate
        guarded = shim is None and device.is_cuda
        template = (state, allocator, _type_size(dtype), guarded)
        _alloc_templates[key] = template
        del probe
    return template


@overload
def empty(
    shape: Any, dtype: type[DType], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]: ...
@overload
def empty(
    shape: Any = 0, *, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[wp.float32, Any]: ...
def empty(
    shape: Any = 0, dtype: Any = float, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[Any]:
    """``wp.empty``, stamped from a cached template for an allocation outside capture."""
    if type(device) is not _Device:
        # ``_ctx.runtime`` is ``None`` until ``wp.init()``; Warp annotates it as always set.
        device = None if _ctx.runtime is None else _ctx.runtime.get_device(device)  # pyright: ignore[reportUnnecessaryComparison]
    runtime = _ctx.runtime
    if kwargs and device is not None and device.is_cuda and kwargs.keys() == {"pinned"}:
        kwargs = {}  # ``pinned`` is a host-memory property; Warp ignores it on a CUDA device
    if kwargs or device is None or runtime.captures or runtime._apic_capture is not None:
        return wp.empty(shape, dtype=dtype, device=device, **kwargs)
    dtype = _PY_DTYPES.get(dtype, dtype)
    if type(shape) is int:
        if shape < 0:
            return wp.empty(shape, dtype=dtype, device=device)
        shape = (shape,)
    else:
        shape = tuple(shape)
        for extent in shape:
            if type(extent) is not int or extent < 0:
                return wp.empty(shape, dtype=dtype, device=device)
        if not 0 < len(shape) <= 4:
            return wp.empty(shape, dtype=dtype, device=device)
    ndim = len(shape)
    template = _template(dtype, ndim, device)
    if template is None:
        return wp.empty(shape, dtype=dtype, device=device)
    state, allocator, itemsize, guarded = template
    if ndim == 1:
        size = shape[0]
        strides = (itemsize,)
    else:
        strides = [itemsize] * ndim
        size = shape[-1]
        for i in range(ndim - 1, 0, -1):
            strides[i - 1] = strides[i] * shape[i]
            size *= shape[i - 1]
        strides = tuple(strides)
    capacity = size * itemsize
    if capacity > 0:
        if guarded:
            guard = device.context_guard
            guard.__enter__()
            try:
                ptr = allocator.allocate(capacity)
            finally:
                guard.__exit__(None, None, None)
        else:
            ptr = allocator.allocate(capacity)
    else:
        ptr = None
    arr = _new_array(_ARRAY)
    d = arr.__dict__
    d.update(state)
    d["ptr"] = ptr
    d["shape"] = shape
    d["strides"] = strides
    d["size"] = size
    d["capacity"] = capacity
    return arr


@overload
def zeros(
    shape: Any, dtype: type[DType], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]: ...
@overload
def zeros(
    shape: Any = 0, *, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[wp.float32, Any]: ...
def zeros(
    shape: Any = 0, dtype: Any = float, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[Any]:
    """``wp.zeros`` through [`empty`][ordito._launch.empty] plus one native memset."""
    if kwargs:
        return wp.zeros(shape, dtype=dtype, device=device, **kwargs)
    arr = empty(shape, dtype=dtype, device=device)
    arr_device: Any = arr.device
    if arr.capacity and type(arr) is _ARRAY and not _ctx.runtime.captures:
        _clear(_ctx.runtime, arr_device, arr.ptr, arr.capacity)
    elif arr.capacity:
        arr.zero_()
    return arr


def _is_zero(value: Any) -> bool:
    """Whether ``value`` is a plain scalar zero whose bytes are all zero (``-0.0`` is not)."""
    return (
        type(value) in _SCALAR_PY
        and value == 0
        and not (type(value) is float and str(value)[0] == "-")
    )


@overload
def full(
    shape: Any, value: Any, dtype: type[DType], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]: ...
@overload
def full(
    shape: Any = None,
    value: Any = 0,
    dtype: None = None,
    device: wp.DeviceLike = None,
    **kwargs: Any,
) -> wp.array[Any]: ...
def full(
    shape: Any = None,
    value: Any = 0,
    dtype: Any = None,
    device: wp.DeviceLike = None,
    **kwargs: Any,
) -> wp.array[Any]:
    """
    Return ``wp.full`` through [`empty`][ordito._launch.empty].

    ``wp.full`` itself when ``dtype`` is left to be inferred from ``value``.
    """
    if kwargs or dtype is None or shape is None:
        return wp.full(shape, value, dtype=dtype, device=device, **kwargs)
    if _is_zero(value):
        return zeros(shape, dtype=dtype, device=device)
    arr = empty(shape, dtype=dtype, device=device)
    fill_(arr, value)
    return arr


@overload
def ones(
    shape: Any, dtype: type[DType], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]: ...
@overload
def ones(
    shape: Any = None, *, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[wp.float32, Any]: ...
def ones(
    shape: Any = None, dtype: Any = float, device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[Any]:
    """``wp.ones`` through [`full`][ordito._launch.full]."""
    if kwargs or shape is None:
        return wp.ones(shape, dtype=dtype, device=device, **kwargs)
    return full(shape, 1, dtype=_PY_DTYPES.get(dtype, dtype), device=device)


def empty_packed(
    dtype: type[DType], device: wp.DeviceLike
) -> tuple[wp.array[DType, Any], wp.array[wp.int32, Any]]:
    """Return the packed ``(values, offsets)`` pair of no items: no values, offsets ``[0]``."""
    return empty(0, dtype=dtype, device=device), zeros(1, dtype=wp.int32, device=device)


def _like_fast(src: Any, device: Any, kwargs: dict[str, Any]) -> bool:
    """Whether a ``*_like`` / ``clone`` of ``src`` can take the stamped path."""
    return (
        not kwargs
        and type(src) is _ARRAY
        and not src.requires_grad
        and (device is None or device is src.device)
    )


def empty_like(
    src: wp.array[DType, Any], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]:
    """``wp.empty_like`` through [`empty`][ordito._launch.empty]."""
    if not _like_fast(src, device, kwargs):
        return wp.empty_like(src, device=device, **kwargs)
    return empty(src.shape, dtype=src.dtype, device=src.device)


def zeros_like(
    src: wp.array[DType, Any], device: wp.DeviceLike = None, **kwargs: Any
) -> wp.array[DType, Any]:
    """``wp.zeros_like`` through [`zeros`][ordito._launch.zeros]."""
    if not _like_fast(src, device, kwargs):
        return wp.zeros_like(src, device=device, **kwargs)
    return zeros(src.shape, dtype=src.dtype, device=src.device)


def clone(src: ArrayT, device: wp.DeviceLike = None, **kwargs: Any) -> ArrayT:
    """``wp.clone`` of a contiguous array through [`empty`][ordito._launch.empty]."""
    if not _like_fast(src, device, kwargs) or not src.is_contiguous:
        return cast("ArrayT", wp.clone(src, device=device, **kwargs))
    dst = empty(src.shape, dtype=src.dtype, device=src.device)
    copy(dst, src)
    return cast("ArrayT", dst)  # ``src``'s own dtype and shape


# Thread budgets of ``walk_lanes``: past the threads the device holds of a kernel, a further lane
# only queues. A kernel's registers set that number, so there is a budget for the walks of a tree,
# a mesh or a grid in general, one for the walks carrying more state (the tangent-sphere shrink,
# the full first-hit record, the register-row k-NN up to 24 slots) and one for the k-NN rows of 32
# slots and up. CUDA, swept over 1 000-80 000 queries and 1-32 lanes on ``bunny`` and ``dragon``:
# the general walks run 0.35-0.65x one lane at 1 000-4 000 queries, 0.45-0.75x at 10 000 and
# 0.75-0.9x at 50 000. Each budget sits below the first loss: 1.07-1.24x at 131 072 threads,
# 1.13-1.32x at 100 000 and 1.07-1.56x at 60 000 for the three in turn.
WALK_THREADS = 7 << 14
WALK_THREADS_NARROW = 5 << 14
WALK_THREADS_WIDE_ROW = 5 << 13


# Past ``LARGE_TREE_ITEMS`` faces or points a tree outgrows the L2 cache, and a launch of scattered
# searches wants fewer of them resident: the budget is then a thread per ``ITEMS_PER_THREAD``, from
# ``MIN_WALKS`` walks (fewer take the ordinary budget) and up to 16 lanes (32 gained nothing).
# ``lucy`` (28 M faces, 14 M points), 2026-12-28, against the ordinary budget: the closest face
# 0.85x at 140 000 queries, 0.61-0.71x at 250 000-1 M, 0.85-0.89x at 2 M; its normal 0.41-0.85x,
# the signed distance 0.68-0.93x, the nearest point 0.43-1.02x. Queries in a scan's order lose
# 1.15-1.65x, hence ``_common.search_order_and_spread``. Declined for the walks that collect or
# count (balls, boxes, k-NN rows), the ray heads and the tangent spheres, which all lose.
LARGE_TREE_ITEMS = 1 << 23
LARGE_TREE_ITEMS_PER_THREAD = 5
LARGE_TREE_MIN_WALKS = 1 << 17
LARGE_TREE_LANES = 16


def walk_lanes(
    m: int, device: wp.DeviceLike, threads: int = WALK_THREADS, *, tree_items: int = 0
) -> int:
    """
    Threads an item for a serial per-item walk launched over ``m`` items: a power of two up to 32.

    The kernel maps its thread to the item with ``kernels/array.walk_item``: the first thread of
    each group works and the rest return. Few long walks of different lengths then each own a
    warp instead of running one after the other in a shared one; the groups shrink as ``m`` fills
    the device, keeping the launch within ``threads`` threads. ``tree_items`` is what the walked
    tree holds, whose size raises the budget (``LARGE_TREE_ITEMS``). One on the CPU device, which
    runs a launch's threads one after another.
    """
    if not wp.get_device(device).is_cuda:
        return 1
    lanes = 1
    while lanes < 32 and 2 * lanes * m <= threads:
        lanes *= 2
    if tree_items >= LARGE_TREE_ITEMS and m >= LARGE_TREE_MIN_WALKS:
        threads = tree_items // LARGE_TREE_ITEMS_PER_THREAD
        while lanes < LARGE_TREE_LANES and 2 * lanes * m <= threads:
            lanes *= 2
    return lanes


def whole_blocks(m: int, block_dim: int) -> int:
    """Threads for a launch over ``m`` items whose blocks work together: ``m`` in whole blocks."""
    return -(-m // block_dim) * block_dim


def view(src: ArrayT, start: int, stop: int) -> ArrayT:
    """
    ``src[start:stop]`` of a contiguous 1-D array, stamped without ``wp.array.__getitem__``.

    The view Warp's slicing builds -- same state, ``src`` held as its owner -- at a fraction of the
    cost, for a caller cutting many per-level views out of one buffer. Anything else (another rank,
    a gradient, a bound outside ``[0, src.size]``) goes through ``__getitem__``.
    """
    s: Any = src
    if (
        type(s) is not _ARRAY
        or s.ndim != 1
        or s._grad is not None
        or s._requires_grad
        or not 0 <= start <= stop <= s.shape[0]
        or start == s.shape[0]
    ):
        return cast("ArrayT", s[start:stop])
    strides: Any = s.strides
    itemsize = int(strides[0])
    return cast("ArrayT", _stamp_view(s, s.dtype, itemsize, start * itemsize, stop - start))


def alias(src: wp.array[Any], dtype: type[DType], byte_start: int, count: int) -> wp.array[DType]:
    """
    ``count`` contiguous ``dtype`` elements of ``src``'s storage from ``byte_start``, ``src`` held.

    A typed view of a contiguous 1-D array's bytes, for a table that can live in another buffer's
    scratch (a sort's upper half once the sort has run) and must keep that buffer alive, which a
    ``wp.array(ptr=...)`` would not. The caller guarantees the span lies inside ``src`` and that
    ``byte_start`` is aligned for ``dtype``.
    """
    s: Any = src
    itemsize = _type_size(dtype)
    assert s.is_contiguous
    assert s.ndim == 1
    assert byte_start >= 0
    assert byte_start + count * itemsize <= s.capacity
    return cast("wp.array[DType]", _stamp_view(s, dtype, itemsize, byte_start, count))


def view_as(src: wp.array[Any], dtype: type[DType]) -> wp.array[DType]:
    """
    Reinterpret the bytes of a contiguous 1-D ``src`` as a 1-D ``dtype`` array it owns.

    For a caller borrowing a spare region of a buffer of another dtype as scratch (the upper half
    of a radix sort's ``uint64`` keys as ``int32`` tables). Elements that do not fill a whole
    ``dtype`` at the end are dropped.
    """
    s: Any = src
    if type(s) is not _ARRAY or s.ndim != 1 or not s.is_contiguous:
        raise ValueError("view_as takes a contiguous 1-D array")
    return alias(s, dtype, 0, s.size * _type_size(s.dtype) // _type_size(dtype))


def component_view(src: wp.array[Any], component: int) -> wp.array[Any]:
    """
    Component ``component`` of each entry of a contiguous 1-D vector array, a strided view.

    For a kernel function over a scalar table (``kernels/array.or_counted_bit``'s counts) whose
    table is one component of a vector the caller scans as one.
    """
    s: Any = src
    assert s.is_contiguous
    assert s.ndim == 1
    dtype = s.dtype._wp_scalar_type_
    arr = _stamp_view(s, dtype, _type_size(s.dtype), component * _type_size(dtype), s.size)
    arr.is_contiguous = False
    return arr


def _stamp_view(s: Any, dtype: Any, itemsize: int, byte_start: int, count: int) -> Any:
    """``count`` contiguous ``dtype`` elements of ``s`` from ``byte_start``, ``s`` their owner."""
    arr = _new_array(_ARRAY)
    arr.__dict__.update(
        _array_interface=None,
        _grad=None,
        _is_read=False,
        _memory_kind=None,
        _ref=s,
        _requires_grad=False,
        _retain_grad=False,
        _storage_base_ptr=None,
        _storage_nbytes=None,
        capacity=count * itemsize,
        ctype=None,
        deleter=None,
        device=s.device,
        dtype=dtype,
        is_contiguous=True,
        is_transposed=False,
        ndim=1,
        pinned=s.pinned,
        ptr=None if s.ptr is None else s.ptr + byte_start,
        shape=(count,),
        size=count,
        strides=(itemsize,),
    )
    return arr


# Each view ``carve`` cuts starts on a multiple of this many elements, at least 128 bytes for every
# dtype, so a carved table is aligned as a fresh allocation of its own would be for any vector load.
_CARVE_ALIGN = 32
# Warp refuses an array of this many elements or more (``check_array_shape``); the stamped CUDA
# ``empty`` does not check, so a carve past it would succeed on CUDA and raise on the CPU.
_CARVE_MAX_ELEMENTS = 2**31


def carve(
    dtype: type[DType], sizes: Sequence[int], device: wp.DeviceLike, *, zeroed: bool = False
) -> list[wp.array[DType]]:
    """
    One allocation of ``dtype``, zeroed under ``zeroed``, cut into consecutive views of ``sizes``.

    For a call's same-dtype tables that live and die together: one allocation (and at most one
    memset) where each table took its own, at the cost of a [`view`][ordito._launch.view] each.
    Any view holds the whole buffer alive, so a table that outlives the call (a return) does not
    belong in one. A zero size gets its own zero-length array. Tables whose sum reaches Warp's
    largest array take an allocation each instead.
    """
    starts: list[int] = []
    total = 0
    for size in sizes:
        starts.append(total)
        total += -(-size // _CARVE_ALIGN) * _CARVE_ALIGN
    if total >= _CARVE_MAX_ELEMENTS:
        return [(zeros if zeroed else empty)(size, dtype=dtype, device=device) for size in sizes]
    buffer = (zeros if zeroed else empty)(total, dtype=dtype, device=device)
    return [
        view(buffer, start, start + size) if size > 0 else empty(0, dtype=dtype, device=device)
        for start, size in zip(starts, sizes, strict=True)
    ]


def carve_typed(
    parts: Sequence[tuple[Any, int]], device: wp.DeviceLike, *, zeroed: bool = False
) -> list[wp.array[Any]]:
    """
    One allocation, zeroed under ``zeroed``, cut into consecutive 1-D views of ``(dtype, size)``.

    [`carve`][ordito._launch.carve] for tables of different dtypes that live and die together,
    each view starting on a 128-byte boundary. Any view holds the whole buffer alive, so a table
    that outlives the call does not belong in one. A part whose element is not a whole number of
    4-byte words, a zero size, or a buffer reaching Warp's largest array takes an allocation of
    its own instead.
    """
    allocate = zeros if zeroed else empty
    sizes = [_type_size(dtype) for dtype, _ in parts]
    starts: list[int] = []
    total = 0
    for (_, count), size in zip(parts, sizes, strict=True):
        starts.append(total)
        total += -(-count * size // 128) * 128
    if (
        any(count <= 0 or size % 4 for (_, count), size in zip(parts, sizes, strict=True))
        or total // 4 >= _CARVE_MAX_ELEMENTS
    ):
        return [allocate(count, dtype=dtype, device=device) for dtype, count in parts]
    buffer = allocate(total // 4, dtype=wp.int32, device=device)
    return [
        _stamp_view(buffer, dtype, size, start, count)
        for (dtype, count), size, start in zip(parts, sizes, starts, strict=True)
    ]


def carve_struct(struct_type: Any, count: int, device: wp.DeviceLike) -> Any:
    """
    Return a ``struct_type`` instance whose every field, a rank-1 array, holds ``count`` elements.

    The fields are [`carve_typed`][ordito._launch.carve_typed] views of one allocation, for a
    struct of scratch tables a kernel works through together (the ear clipper's): one allocation
    where each field took its own. Any field holds the whole buffer alive.
    """
    names = list(struct_type.vars)
    arrays = carve_typed([(struct_type.vars[name].type.dtype, count) for name in names], device)
    instance = struct_type()
    for name, array in zip(names, arrays, strict=True):
        setattr(instance, name, array)
    return instance


def sort_buffers(
    count: int, key_dtype: type[DType], device: wp.DeviceLike, payload_dtype: Any = wp.int32
) -> tuple[wp.array[DType], wp.array[Any]]:
    """
    ``(keys, payload)`` for one [`radix_sort_pairs`][ordito._launch.radix_sort_pairs] of ``count``.

    Both are ``2 * count`` long, the upper halves being the sort's scratch, and both are cut from
    one allocation ([`carve_typed`][ordito._launch.carve_typed]): the pair is written, sorted and
    read together, so one buffer serves where each took its own. Neither is initialized.
    """
    keys, payload = carve_typed(((key_dtype, 2 * count), (payload_dtype, 2 * count)), device)
    return keys, payload


# -- host upload ----------------------------------------------------------------------------------
#
# ``wp.array(data, dtype=..., device=cuda)`` converts ``data`` with ``np.asarray(data, dtype=<the
# dtype's NumPy scalar type>)``, reconciles the shape with a vector or matrix element type,
# allocates through ``_init_new``, wraps the host buffer in a CPU array and copies it with
# ``wp.copy``. For a C-contiguous result whose trailing axes are exactly the element type's shape,
# that is a stamped ``empty`` plus one native host-to-device copy; ``array`` does that and hands
# every other case -- Warp's reshape leniency, native / struct element types, a CPU device, any
# keyword -- to ``wp.array``.

_upload_dtypes: dict[Any, tuple[Any, tuple[int, ...]] | None] = {}


def _upload_layout(dtype: Any) -> tuple[Any, tuple[int, ...]] | None:
    """``(NumPy scalar dtype, element shape)`` for uploading into ``dtype``, or ``None``."""
    if dtype not in _upload_dtypes:
        layout = None
        scalar = getattr(dtype, "_wp_scalar_type_", dtype)
        element_shape = tuple(getattr(dtype, "_shape_", ()))
        np_dtype = _types.warp_type_to_np_dtype.get(scalar)
        if np_dtype is not None and scalar not in _HALF[1:] and not _types.is_native_type(dtype):
            layout = (np.dtype(np_dtype), element_shape)
        _upload_dtypes[dtype] = layout
    return _upload_dtypes[dtype]


@overload
def array(
    data: Any, dtype: type[DType], device: Any = None, **kwargs: Any
) -> wp.array[DType, Any]: ...
@overload
def array(
    data: Any, dtype: _codegen.Struct, device: Any = None, **kwargs: Any
) -> wp.array[_codegen.StructInstance, Any]: ...
def array(
    data: Any, dtype: type[DType] | _codegen.Struct, device: Any = None, **kwargs: Any
) -> wp.array[DType, Any] | wp.array[_codegen.StructInstance, Any]:
    """``wp.array(data, dtype=dtype, device=device)``, uploaded directly for the common case."""
    if type(device) is not _Device:
        # ``_ctx.runtime`` is ``None`` until ``wp.init()``; Warp annotates it as always set.
        device = None if _ctx.runtime is None else _ctx.runtime.get_device(device)  # pyright: ignore[reportUnnecessaryComparison]
    layout = None if kwargs or device is None else _upload_layout(dtype)
    if (
        layout is not None
        and len(layout[1]) > 1
        and type(data) is list
        and data
        and isinstance(data[0], ctypes.Array)
    ):
        # A list of Warp matrices: ``np.asarray`` walks each one row by row, which costs more than
        # everything this path saves (a list of vectors converts quickly and stays).
        layout = None
    if layout is not None:
        np_dtype, element_shape = layout
        try:
            host = np.asarray(data, dtype=np_dtype)
        except (TypeError, ValueError):
            host = None
        # A 0-d result is a scalar, which ``wp.array`` rejects; it keeps that error.
        if host is not None and host.ndim and host.flags.c_contiguous:
            k = len(element_shape)
            shape = host.shape
            if k and (host.ndim > k and shape[-k:] == element_shape and shape[-1] != 1):
                shape = shape[:-k]
            elif k:
                shape = None
            if shape is not None:
                # A struct dtype has no upload layout, so this branch only sees a plain dtype.
                out = empty(shape, dtype=cast("type[DType]", dtype), device=device)
                if type(out) is _ARRAY and out.capacity:
                    if out.capacity != host.nbytes:
                        return wp.array(data, dtype=dtype, device=device)
                    runtime = _ctx.runtime
                    target: Any = device  # Warp types a ``Device``'s context and stream optional
                    if target.is_cpu:
                        runtime.core.wp_memcpy_h2h(out.ptr, host.ctypes.data, host.nbytes)
                        return out
                    if not runtime.core.wp_memcpy_h2d(
                        target.context,
                        out.ptr,
                        host.ctypes.data,
                        host.nbytes,
                        target._stream.cuda_stream,
                    ):
                        raise RuntimeError(f"Warp copy error: {runtime.get_error_string()}")
                    return out
                if type(out) is _ARRAY:
                    return out
    return wp.array(data, dtype=dtype, device=device, **kwargs)


_struct_record_dtypes: dict[Any, np.dtype[Any]] = {}


def matrix(dtype: type[DType], host: npt.ArrayLike) -> DType:
    """
    ``dtype(*host.flatten())`` for a host matrix, from its bytes in ``dtype``'s scalar type.

    A Warp matrix constructor imports its arguments one by one; the type is a ``ctypes`` array, so
    copying the row-major buffer in builds the same value 4-10x cheaper (a ``wp.mat44`` 0.5 against
    3.2 us). Each entry is rounded to the scalar type to nearest either way.
    """
    layout = _upload_layout(dtype)
    assert layout is not None
    raw = np.ascontiguousarray(host, dtype=layout[0])
    # ``from_buffer_copy`` reads the leading bytes of a longer buffer without complaint.
    assert raw.nbytes == ctypes.sizeof(cast("Any", dtype)), (dtype, raw.shape)
    return cast("Any", dtype).from_buffer_copy(raw.tobytes())


def struct_records(struct: _codegen.Struct, count: int) -> npt.NDArray[np.void]:
    """
    ``count`` zeroed host records of ``struct``, for a descriptor table filled field by field.

    ``Struct.numpy_dtype()`` builds the record layout afresh on every call (tens of microseconds for
    a struct holding arrays), so it is built once per struct here. Upload with
    [`struct_array`][ordito._launch.struct_array].
    """
    record_dtype = _struct_record_dtypes.get(struct)
    if record_dtype is None:
        # ``numpy_dtype()`` is unannotated and builds a plain ``dict``, where ``np.dtype`` wants
        # the ``_DTypeDict`` TypedDict.
        record_dtype = np.dtype(cast("npt.DTypeLike", struct.numpy_dtype()))
        assert record_dtype.itemsize == _type_size(cast("type[Any]", struct))
        assert record_dtype.itemsize % 4 == 0
        _struct_record_dtypes[struct] = record_dtype
    return cast("npt.NDArray[np.void]", np.zeros(count, dtype=record_dtype))


def struct_array(
    records: npt.NDArray[np.void], struct: _codegen.Struct, device: Any
) -> wp.array[_codegen.StructInstance]:
    """
    Upload ``records`` from [`struct_records`][ordito._launch.struct_records] as a ``struct`` array.

    The bytes go up as ``int32`` words through [`array`][ordito._launch.array]'s direct copy and
    are viewed as the struct, so Warp never rebuilds the record layout to convert them.
    """
    words = array(records.view(np.int32), dtype=wp.int32, device=device)
    return alias(words, cast("type[Any]", struct), 0, records.shape[0])


# Segment count from which a segmented copy (``array.concatenate``, ``array.split(copy=True)``,
# ``combine.concatenate``) builds a descriptor table and copies in one launch instead of one
# ``wp.copy`` per segment. The loop costs a few microseconds of host time per segment whatever it
# holds; the launch is flat in the segment count. On CUDA the lines cross around half this value,
# and the threshold is the first swept point on the winning side.
SEGMENTS_IN_ONE_LAUNCH_FROM = 32

# On the CPU a launch copies a word at a time where ``wp.copy`` is a memcpy, so a few large segments
# still copy faster one by one: past this many words a segment on average the loop wins (250 k
# ``vec3`` in 32-128 segments, 0.26-0.56x the launch), below it the launch (20 k ``int32`` from 32
# segments, 0.09-0.75x the loop).
SEGMENTS_IN_ONE_LAUNCH_CPU_MEAN_WORDS = 2048

# Widest per-segment launch dimension of a segmented copy on CUDA: each thread strides its segment
# by it, so it bounds the grid and never the work (without a cap a 256-way split whose first piece
# holds nearly all of a 2.6 M-element buffer launched 670 M threads, 99.6 % exiting at once). The
# CPU runs a launch's threads one after another, so there a segment is one thread's sequential
# copy: the strided grid scattered each thread's words across cache lines (0.15-0.6x).
SEGMENT_COPY_MAX_WIDTH = 4096


def segments_in_one_launch(n_segments: int, total_words: int, device: Any) -> bool:
    """Whether ``n_segments`` holding ``total_words`` 4-byte words copy in one launch."""
    return n_segments >= SEGMENTS_IN_ONE_LAUNCH_FROM and (
        device.is_cuda or total_words <= SEGMENTS_IN_ONE_LAUNCH_CPU_MEAN_WORDS * n_segments
    )


def segment_copy_width(longest_words: int, device: Any) -> int:
    """Return the second launch dimension of a segmented copy with that longest segment."""
    return min(longest_words, SEGMENT_COPY_MAX_WIDTH) if device.is_cuda else 1
