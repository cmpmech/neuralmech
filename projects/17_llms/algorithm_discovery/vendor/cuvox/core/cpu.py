"""numpy in the role of cupy: what cuvox calls beyond numpy, and kernels for the host.

A name not defined here is numpy's. The host is one synchronous device, so streams and
events are no-ops. `RawModule`, `RawKernel`, `ElementwiseKernel` and `ReductionKernel`
compile their CUDA with the host C++ compiler and OpenMP behind `kernels/cpu.hpp`, the
library cached on disk by source and flags (docs/core/cpu.md).
"""

import ctypes
import functools
import hashlib
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

HEADER = Path(__file__).parent / "kernels" / "cpu.hpp"
# CUVOX_CXXFLAGS default; no gnu-unique, so an inline helper's statics stay per module
CXXFLAGS = "-O3 -march=native -fopenmp -ffp-contract=off -fno-gnu-unique"
CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cuvox"
SUFFIX = ".dll" if sys.platform == "win32" else ".so"

# NVRTC's options without a host meaning, accepted and dropped
_DROPPED = re.compile(
    r"--use_fast_math|--fmad=(true|false)|-std=c\+\+\d+|--Ofast-compile=\w+"
)
_COLLECTIVE = re.compile(
    r"\b(__syncthreads\w*|__shfl\w*_sync|__ballot_sync|__activemask)\b"
)
_HEAD = re.compile(r"\)\s*(?:(?:const|noexcept|override|mutable)\s*)*\Z")
_NAME = re.compile(r"(\w+)\s*\Z")
_CTYPES = {
    "bool": "bool",
    "int8": "signed char",
    "uint8": "unsigned char",
    "int16": "short",
    "uint16": "unsigned short",
    "int32": "int",
    "uint32": "unsigned int",
    "int64": "long long",
    "uint64": "unsigned long long",
    "float16": "__half",
    "float32": "float",
    "float64": "double",
    "complex64": "complex<float>",
    "complex128": "complex<double>",
}


def __getattr__(name: str):
    """numpy's `name`: the array calls cuvox makes alike on cupy and numpy."""
    return getattr(np, name)


def asnumpy(a: npt.ArrayLike) -> np.ndarray:
    """A copy of `a`, as `cupy.asnumpy` copies a device array, so a later step leaves it."""
    return np.array(a)


def get_array_module(*args) -> object:
    """numpy, whatever `args` hold."""
    return np


def fuse(*args, **kwargs):
    """`cupy.fuse` on the host: the function itself, numpy evaluating it as written."""
    if len(args) == 1 and callable(args[0]) and not kwargs:
        return args[0]
    return lambda function: function


# ------------------------------------ CUDA runtime -----------------------------------
class Stream:
    """A stream of the synchronous host: entering, recording, waiting and synchronizing do nothing."""

    def __init__(self, non_blocking: bool = False, priority: int = 0) -> None:
        pass

    def __enter__(self) -> "Stream":
        return self

    def __exit__(self, *exc) -> None:
        return None

    def synchronize(self) -> None:
        pass

    def record(self, event: "Event | None" = None) -> "Event":
        """`event`, or a new one: reached at once."""
        return Event() if event is None else event

    def wait_event(self, event: "Event") -> None:
        pass

    def is_capturing(self) -> bool:
        """False: the host records no graphs."""
        return False


class Event:
    """An event of the synchronous host: always reached."""

    def __init__(self, disable_timing: bool = False) -> None:
        pass

    def record(self, stream: Stream | None = None) -> None:
        pass

    def synchronize(self) -> None:
        pass


Stream.null = Stream()
cuda = SimpleNamespace(
    Stream=Stream,
    Event=Event,
    get_current_stream=lambda: Stream.null,
    memory=SimpleNamespace(OutOfMemoryError=MemoryError),
)


# -------------------------------------- kernels --------------------------------------
class RawKernel:
    """`cupy.RawKernel` for the host: the kernel `name` of `code`, launched as cupy launches one."""

    __slots__ = ("_launch",)  # a GPU attribute set on it raises

    def __init__(self, code: str, name: str, options: tuple[str, ...] = ()) -> None:
        self._launch = RawModule(code=code, options=options).get_function(name)._launch

    @classmethod
    def _of(cls, launch: ctypes._CFuncPtr) -> "RawKernel":
        """The kernel behind a library's `launch_<name>`."""
        uint = ctypes.c_uint  # grid, block, then the shared bytes and the team key
        launch.argtypes = [uint] * 6 + [ctypes.c_void_p, ctypes.c_ulong, uint]
        launch.restype = None
        kernel = cls.__new__(cls)
        kernel._launch = launch
        return kernel

    def __call__(
        self,
        grid: int | tuple[int, ...],
        block: int | tuple[int, ...],
        args: list | tuple,
        shared_mem: int = 0,
    ) -> None:
        """Launch over `grid` blocks of `block` threads with `shared_mem` bytes of `extern __shared__` memory each; an array is passed by pointer, a scalar by value as cupy passes it."""
        if not shared_mem >= 0:
            raise ValueError(f"shared_mem {shared_mem} is negative")
        held = [_argument(_contiguous(a)) for a in args]
        pointers = (ctypes.c_void_p * len(held))(*(address for _, address in held))
        self._launch(*_extent(grid), *_extent(block), pointers, shared_mem, _team())


class RawModule:
    """`cupy.RawModule` for the host: `code` compiled with the `-D` and `-U` `options`.

    NVRTC's `--use_fast_math`, `--fmad`, `-std` and `--Ofast-compile` are accepted and
    dropped, so the host keeps IEEE arithmetic; any other option raises. The
    compiler is `CXX` (default `c++`) with `CUVOX_CXXFLAGS` (default `CXXFLAGS`); it
    needs C++20 and OpenMP. The constructor builds the library, `compile` has nothing left.
    """

    def __init__(self, code: str, options: tuple[str, ...] = ()) -> None:
        source = HEADER.read_text() + _host_source(code)
        self._library = ctypes.CDLL(str(_compile(source, _defines(options))))

    @classmethod
    def private(cls, code: str, options: tuple[str, ...] = ()) -> "RawModule":
        """`RawModule(code, options)` loaded from a copy of its library, so that its `__constant__` tables are its own: every other module of one source shares one library and its tables, as CuPy's modules of one source do."""
        module = cls.__new__(cls)
        source = HEADER.read_text() + _host_source(code)
        module._library = _load_copy(_compile(source, _defines(options)))
        return module

    def compile(self) -> None:
        """Nothing: the constructor compiled the module."""

    def get_function(self, name: str) -> RawKernel:
        """The kernel `name`."""
        try:
            return RawKernel._of(getattr(self._library, f"launch_{name}"))
        except AttributeError:
            raise ValueError(f"the module defines no kernel {name!r}") from None

    def get_global(self, name: str) -> ctypes.Array:
        """The memory of the module global `name` (a `__constant__` table), writable."""
        try:
            size = ctypes.c_ulong.in_dll(self._library, f"sizeof_{name}").value
        except ValueError:
            raise ValueError(f"the module defines no global {name!r}") from None
        return (ctypes.c_char * size).in_dll(self._library, name)


# ----------------------------------- inline kernels ----------------------------------
class _Param(NamedTuple):
    """A parameter of an inline kernel, parsed from CuPy's `"[raw] type name"`."""

    raw: bool
    type: str  # a dtype name, or a one-letter placeholder its arrays settle
    name: str


class _Loop(ctypes.Structure):
    """The header's `cuvox_loop`: a loop's extents and its arrays' byte strides."""

    _fields_ = [
        ("shape", ctypes.c_void_p),
        ("strides", ctypes.c_void_p),
        ("ndim", ctypes.c_int),
        ("arrays", ctypes.c_int),
    ]


class ElementwiseKernel:
    """`cupy.ElementwiseKernel` for the host: `operation` per element of the broadcast arrays.

    The parameters are CuPy's, `"[raw] type name, ..."`, the type a dtype name or a
    one-letter placeholder the array arguments settle. A non-raw array is broadcast and
    read as its element (an output by reference), a raw one is indexed by the body, a
    scalar arrives in its parameter's type. The body sees the flat index `i` and the loop
    size `_ind.size()`, after the `preamble`. Called as cupy calls it: the inputs, the
    outputs or none (allocated), `size` where every array is raw; returns the outputs.
    """

    def __init__(
        self,
        in_params: str,
        out_params: str,
        operation: str,
        name: str = "kernel",
        *,
        preamble: str = "",
        options: tuple[str, ...] = (),
    ) -> None:
        self.ins, self.outs = _params(in_params), _params(out_params)
        self.operation, self.name, self.preamble = operation, name, preamble
        self._defines = _defines(options)
        self._built = {}

    def __call__(self, *args, size: int | None = None) -> np.ndarray | tuple:
        """The outputs: one array, or a tuple of several."""
        ins, outs = _split(self.name, self.ins, self.outs, args)
        types = _settle(self.name, self.ins, self.outs, ins, outs)

        # the loop shape: the non-raw arrays broadcast, or `size` where all are raw
        given = zip((*self.ins, *self.outs), (*ins, *outs))
        arrays = [a for p, a in given if _array(a) and not p.raw]
        if arrays and size is not None:
            raise ValueError(f"{self.name}: size {size} is for raw arrays alone")
        if not arrays and size is None:
            raise ValueError(f"{self.name}: no non-raw array decides the size")
        shape = np.broadcast_shapes(*(a.shape for a in arrays)) if arrays else (size,)
        outs = _outputs(self.name, self.outs, outs, types, shape)

        # one library per dtype and kind of each argument
        params = (*self.ins, *self.outs)
        values = [_cast(self.name, p, a, types) for p, a in zip(params, (*ins, *outs))]
        key = tuple((v.dtype.str, _array(v)) for v in values)
        if key not in self._built:
            self._built[key] = self._build(values, types)
        if math.prod(shape):
            broadcast = [v for p, v in zip(params, values) if _array(v) and not p.raw]
            loop = _loop(shape, broadcast)
            _launch_inline(self._built[key], values, (math.prod(shape),), loop)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def _build(self, values: list, types: dict[str, np.dtype]) -> ctypes._CFuncPtr:
        """The library of one signature: the body per element, in parallel."""
        params, n_in = (*self.ins, *self.outs), len(self.ins)
        elements = [
            (j, p, v, j < n_in)
            for j, (p, v) in enumerate(zip(params, values))
            if _array(v) and not p.raw
        ]
        source = [
            *_header(types, self.preamble),
            *_bind(params, values, n_in),
            "const cuvox_index _ind{_cuvox_n[0]};",
            "cuvox_elementwise(_cuvox_n[0], [&](const ptrdiff_t i) {",
            *_elements(elements, "i", "_cuvox_in"),
            f"{self.operation};",
            "});",
            "}",
        ]
        return _inline("\n".join(source), self._defines)


class ReductionKernel:
    """`cupy.ReductionKernel` for the host: `map_expr` per element, combined by `reduce_expr` over `axis`.

    The parameters are CuPy's as in `ElementwiseKernel`, none raw. `reduce_expr` combines
    two partials `a` and `b` of `reduce_type` (the first output's type by default), each
    started at `identity`; `post_map_expr` writes the outputs from the result `a`. A host
    thread combines 1024 elements in turn (`CUVOX_CHUNK`), the partials then in order.
    Called as cupy calls it: the inputs, the outputs or none (allocated, or `out`), the
    `axis` reduced (all by default), `keepdims`; returns the outputs.
    """

    def __init__(
        self,
        in_params: str,
        out_params: str,
        map_expr: str,
        reduce_expr: str,
        post_map_expr: str,
        identity: str,
        name: str = "reduce_kernel",
        reduce_type: str | None = None,
        *,
        preamble: str = "",
        options: tuple[str, ...] = (),
    ) -> None:
        self.ins, self.outs = _params(in_params), _params(out_params)
        if any(p.raw for p in (*self.ins, *self.outs)):
            raise ValueError(f"{name}: a reduction takes no raw parameters")
        self.map_expr, self.reduce_expr = map_expr, reduce_expr
        self.post_map_expr, self.identity = post_map_expr, identity
        self.name, self.reduce_type = name, reduce_type or self.outs[0].type
        self.preamble, self._defines = preamble, _defines(options)
        self._built = {}

    def __call__(
        self,
        *args,
        out: np.ndarray | None = None,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
    ) -> np.ndarray | tuple:
        """The outputs: one array, or a tuple of several."""
        args = args if out is None else (*args, out)
        ins, outs = _split(self.name, self.ins, self.outs, args)
        types = _settle(self.name, self.ins, self.outs, ins, outs)

        # the inputs broadcast, the kept axes first and the reduced ones last
        shape = np.broadcast_shapes(*(a.shape for a in ins if _array(a)))
        ndim = len(shape)
        axes = range(ndim) if axis is None else np.atleast_1d(axis).tolist()
        reduced = sorted({int(a) % max(ndim, 1) for a in axes})
        if len(reduced) != len(axes) or not all(-ndim <= a < ndim for a in axes):
            raise ValueError(
                f"{self.name}: axis {axis} is not distinct axes of {shape}"
            )
        kept = [d for d in range(ndim) if d not in reduced]
        out_shape = tuple(1 if d in reduced else shape[d] for d in range(ndim))
        out_shape = out_shape if keepdims else tuple(shape[d] for d in kept)
        outs = _outputs(self.name, self.outs, outs, types, out_shape)

        # one library per dtype and kind of each argument
        params = (*self.ins, *self.outs)
        values = [_cast(self.name, p, a, types) for p, a in zip(params, (*ins, *outs))]
        key = tuple((v.dtype.str, _array(v)) for v in values)
        if key not in self._built:
            self._built[key] = self._build(values, types)

        # the inputs looped over their kept and reduced axes, the outputs over the kept
        order = (*kept, *reduced)
        inputs = [
            np.broadcast_to(v, shape).transpose(order)
            for v in values[: len(ins)]
            if _array(v)
        ]
        counts = (
            math.prod(shape[d] for d in kept),
            math.prod(shape[d] for d in reduced),
        )
        if counts[0]:
            loop = _loop(tuple(shape[d] for d in order), inputs)
            out_loop = _loop(out_shape, outs)
            _launch_inline(self._built[key], values, counts, loop, out_loop)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def _build(self, values: list, types: dict[str, np.dtype]) -> ctypes._CFuncPtr:
        """The library of one signature: the header's `cuvox_reduce` on the expressions."""
        params, n_in = (*self.ins, *self.outs), len(self.ins)
        indexed = list(enumerate(zip(params, values)))
        reads = [(j, p, v, True) for j, (p, v) in indexed[:n_in] if _array(v)]
        writes = [(j, p, v, False) for j, (p, v) in indexed[n_in:]]
        reduce_type = _CTYPES.get(self.reduce_type, self.reduce_type)
        source = [
            *_header(types, self.preamble),
            *_bind(params, values, n_in),
            f"typedef {reduce_type} _type_reduce;",
            "cuvox_reduce(_cuvox_n[0], _cuvox_n[1],",
            f"_type_reduce({self.identity}),",
            "[&](const long long _cuvox_j) {",
            *_elements(reads, "_cuvox_j", "_cuvox_in"),
            f"return static_cast<_type_reduce>({self.map_expr});",
            "},",
            "[](const _type_reduce a, const _type_reduce b) {",
            f"return _type_reduce({self.reduce_expr});",
            "},",
            "[&](const long long _cuvox_r, const _type_reduce a) {",
            *_elements(writes, "_cuvox_r", "_cuvox_out"),
            f"{self.post_map_expr};",
            "});",
            "}",
        ]
        return _inline("\n".join(source), self._defines)


# -------------------------------------- helpers --------------------------------------
def _array(a: object) -> bool:
    return isinstance(a, np.ndarray)


def _argument(a: object) -> tuple[object, int]:
    """(what keeps it alive, its address) of kernel argument `a`, an array by pointer."""
    if _array(a) or a is None:
        pointer = ctypes.c_void_p(None if a is None else a.ctypes.data)
        return pointer, ctypes.addressof(pointer)
    value = np.asarray(a)  # a Python int as int64 and a float as float64, as cupy
    return value, value.ctypes.data


def _contiguous(a: object) -> object:
    """`a`, raising where it is an array a kernel cannot index flat."""
    if _array(a) and not a.flags.c_contiguous:
        raise ValueError(f"kernel argument of strides {a.strides} is not C-contiguous")
    return a


def _extent(dims: int | tuple[int, ...]) -> list[int]:
    """`dims` as the three of a CUDA `dim3`, x first."""
    dims = [int(dims)] if np.isscalar(dims) else [int(d) for d in dims]
    return dims + [1] * (3 - len(dims))


def _params(spec: str) -> tuple[_Param, ...]:
    """The parameters of CuPy's `"[raw] type name, ..."`; ValueError on another form."""
    params = []
    for item in filter(str.strip, spec.split(",")):
        words = item.split()
        if not (len(words) == 2 or (len(words) == 3 and words[0] == "raw")):
            raise ValueError(f"parameter {item.strip()!r} is not '[raw] type name'")
        if len(words[-2]) > 1 and words[-2] not in _CTYPES:
            raise ValueError(f"parameter {item.strip()!r} names no dtype")
        params.append(_Param(len(words) == 3, *words[-2:]))
    return tuple(params)


def _split(name: str, ins: tuple, outs: tuple, args: tuple) -> tuple[tuple, tuple]:
    """(inputs, outputs) of `args`, the outputs given or none."""
    if len(args) not in (len(ins), len(ins) + len(outs)):
        raise TypeError(
            f"{name} takes {len(ins)} or {len(ins) + len(outs)} arguments, "
            f"not {len(args)}"
        )
    return args[: len(ins)], args[len(ins) :]


def _settle(
    name: str, ins: tuple, outs: tuple, in_args: tuple, out_args: tuple
) -> dict[str, np.dtype]:
    """The placeholders' dtypes from the array arguments, outputs first as in cupy; TypeError on an array of another dtype than its parameter's."""
    types = {}
    for p, a in (*zip(outs, out_args), *zip(ins, in_args)):
        if not _array(a):
            continue
        expected = types.setdefault(p.type, a.dtype) if len(p.type) == 1 else p.type
        if a.dtype != expected:
            raise TypeError(f"{name}: {p.name} is {a.dtype}, not {np.dtype(expected)}")
    return types


def _dtype(name: str, p: _Param, types: dict[str, np.dtype]) -> np.dtype:
    """The dtype of parameter `p`; TypeError for a placeholder no array settles."""
    if len(p.type) > 1:
        return np.dtype(p.type)
    if p.type not in types:
        raise TypeError(f"{name}: no array argument settles {p.type} of {p.name}")
    return types[p.type]


def _cast(name: str, p: _Param, a: object, types: dict[str, np.dtype]) -> object:
    """An array as it is (C-contiguous where raw), a scalar in the type of its parameter."""
    if _array(a):
        return _contiguous(a) if p.raw else a
    if p.raw:
        raise TypeError(f"{name}: raw {p.name} needs an array, not {type(a).__name__}")
    return _dtype(name, p, types).type(a)


def _outputs(
    name: str, params: tuple, given: tuple, types: dict, shape: tuple[int, ...]
) -> list[np.ndarray]:
    """The output arrays: those given (the non-raw ones of `shape`), else new ones of `shape`."""
    if not given:
        return [np.empty(shape, _dtype(name, p, types)) for p in params]
    for p, a in zip(params, given):
        if not _array(a):
            raise TypeError(f"{name}: output {p.name} must be an array")
        if not p.raw and a.shape != shape:
            raise ValueError(f"{name}: output {p.name} of shape {a.shape}, not {shape}")
    return list(given)


def _loop(
    shape: tuple[int, ...], arrays: list[np.ndarray]
) -> tuple[list[int], list[int], int]:
    """(extents, byte strides of each array per axis, arrays) of a loop over `shape`, adjacent axes merged where every array steps evenly through them."""
    strides = [np.broadcast_to(a, shape).strides for a in arrays]
    axes = []  # (extent, the arrays' strides)
    for d, n in enumerate(shape):
        step = [s[d] for s in strides]
        if n == 1:
            continue
        if axes and all(p == c * n for p, c in zip(axes[-1][1], step)):
            axes[-1] = (axes[-1][0] * n, step)
        else:
            axes.append((n, step))
    flat = [axes[d][1][k] for k in range(len(arrays)) for d in range(len(axes))]
    return [n for n, _ in axes], flat, len(arrays)


def _header(types: dict[str, np.dtype], preamble: str) -> list[str]:
    """An inline kernel's source up to its arguments: shim, placeholders, preamble, signature."""
    typedefs = [f"typedef {_CTYPES[t.name]} {k};" for k, t in types.items()]
    return [HEADER.read_text(), *typedefs, preamble, "CUVOX_INLINE {"]


def _bind(params: tuple, values: list, n_in: int) -> list[str]:
    """The arguments by name: a scalar by value, a raw array indexed, a non-raw one's base pointer."""
    lines = []
    for j, (p, v) in enumerate(zip(params, values)):
        ctype, const = _CTYPES[v.dtype.name], "const " if j < n_in else ""
        pointer = f"*({const}{ctype} **)_cuvox_args[{j}]"
        if not _array(v):
            lines.append(f"const {ctype} {p.name} = *({ctype} *)_cuvox_args[{j}];")
        elif p.raw:
            raw = f"cuvox_raw<{const}{ctype}>"
            lines.append(f"const {raw} {p.name}{{{pointer}, _cuvox_sizes[{j}]}};")
        else:
            lines.append(f"char *const _cuvox_{j} = *(char **)_cuvox_args[{j}];")
    return lines


def _elements(arrays: list[tuple], index: str, loop: str) -> list[str]:
    """The non-raw arrays' elements at flat `index` of `loop`: an input by value, an output by reference."""
    lines = [f"long long _cuvox_o[{max(len(arrays), 1)}];"]
    lines.append(f"{loop}.offsets({index}, _cuvox_o);")
    for k, (j, p, v, read) in enumerate(arrays):
        ctype = _CTYPES[v.dtype.name]
        declared = f"const {ctype} {p.name}" if read else f"{ctype} &{p.name}"
        lines.append(f"{declared} = *({ctype} *)(_cuvox_{j} + _cuvox_o[{k}]);")
    return lines


def _inline(source: str, defines: list[str]) -> ctypes._CFuncPtr:
    """The `cuvox_inline` function of `source`, compiled."""
    function = ctypes.CDLL(str(_compile(source, defines))).cuvox_inline
    function.argtypes = [ctypes.c_void_p] * 3 + [_Loop, _Loop]
    function.restype = None
    return function


def _launch_inline(
    function: ctypes._CFuncPtr,
    values: list,
    counts: tuple[int, ...],
    loop: tuple[list[int], list[int], int],
    out_loop: tuple[list[int], list[int], int] = ([], [], 0),
) -> None:
    """Run an inline kernel on `values`, `counts` its loop sizes, over `loop` and its outputs over `out_loop`."""
    held = [_argument(v) for v in values]
    pointers = (ctypes.c_void_p * len(held))(*(address for _, address in held))
    sizes = np.array([v.size if _array(v) else 0 for v in values], np.int64)
    counts = np.array(counts, np.int64)
    tables = [np.array(t, np.int64) for t in (*loop[:2], *out_loop[:2])]
    loops = [
        _Loop(shape.ctypes.data, strides.ctypes.data, len(shape), arrays)
        for shape, strides, arrays in zip(
            tables[::2], tables[1::2], (loop[2], out_loop[2])
        )
    ]
    function(pointers, sizes.ctypes.data, counts.ctypes.data, *loops)


def _defines(options: tuple[str, ...]) -> list[str]:
    """The `-D` and `-U` flags of NVRTC `options`, in order; ValueError on one the host cannot follow."""
    kept = [o for o in options if o.startswith(("-D", "-U"))]
    unknown = [o for o in options if o not in kept and not _DROPPED.fullmatch(o)]
    if unknown:
        raise ValueError(f"options {unknown} have no host equivalent")
    return kept


def _host_source(code: str) -> str:
    """`code` for the host: the CUDA half-precision includes (in the shim) dropped, `extern __shared__` the launch's buffer."""
    code = re.sub(r"(?m)^\s*#\s*include\s*<cuda_(fp16|bf16)\.h>", "", code)
    return re.sub(
        r"extern\s+__shared__\s+(?:__align__\s*\(\s*\d+\s*\)\s*)?"
        r"([\w\s]*?\w)\s+(\w+)\s*\[\s*\]\s*;",
        r"\1 *const \2 = (\1 *)cuvox_dynamic_shared;",
        code,
    )


def _collective(scan: str) -> set[str]:
    """The functions of the preprocessed `scan` that reach a collective, in their own body or through the functions they call (by name)."""
    bodies, i = {}, 0
    while (i := scan.find("{", i)) >= 0:
        # a body after a parameter list: outside a body only a function has one
        head = _HEAD.search(scan, max(0, i - 256), i)
        if head is None:
            i += 1
            continue
        start, end = _matching(scan, head.start()), _matching(scan, i)
        name = _NAME.search(scan, max(0, start - 256), start)
        if name:
            bodies[name[1]] = bodies.get(name[1], "") + scan[i : end + 1]
        i = end + 1

    # the closure over calls by name
    words = {name: set(re.findall(r"\w+", body)) for name, body in bodies.items()}
    reach = {name for name, body in bodies.items() if _COLLECTIVE.search(body)}
    while grown := {n for n, w in words.items() if n not in reach and w & reach}:
        reach |= grown
    return reach


def _matching(text: str, at: int) -> int:
    """The index of the bracket matching the one at `at`, forward from an opening one, back from a closing one."""
    pair = "()" if text[at] in "()" else "{}"
    step, depth = (1 if text[at] == pair[0] else -1), 0
    while 0 <= at < len(text):
        depth += (text[at] == pair[0]) - (text[at] == pair[1])
        if depth == 0:
            return at
        at += step
    raise ValueError(f"the {pair} at {at} of the preprocessed source match none")


def _run(command: list[str], source: str = "") -> str:
    """The output of `command` fed `source`, raising with the compiler's message on failure."""
    try:
        done = subprocess.run(command, input=source, capture_output=True, text=True)
    except FileNotFoundError:
        raise RuntimeError(
            f"no C++ compiler {command[0]!r}: install one with OpenMP, or set CXX"
        ) from None
    if done.returncode:
        raise RuntimeError(f"{' '.join(command)} failed:\n{done.stderr}")
    return done.stdout


@functools.cache
def _team() -> int:
    """The pthread key under which every module finds its OS thread's team of fibers."""
    key = ctypes.c_uint()
    if ctypes.CDLL(None).pthread_key_create(ctypes.byref(key), None):
        raise RuntimeError("no pthread key left for the teams of fibers")
    return key.value


@functools.cache
def _target(compiler: str, flags: tuple[str, ...]) -> str:
    """The compiler's predefined macros under `flags`: the instruction sets a library uses."""
    return _run([compiler, *flags, "-E", "-dM", "-x", "c++", "-"])


def _compile(source: str, defines: list[str]) -> Path:
    """The shared library of `source`, built unless the cache holds it."""
    compiler = os.environ.get("CXX", "c++")
    flags = os.environ.get("CUVOX_CXXFLAGS", CXXFLAGS).split()
    flags += ["-std=c++20", "-shared", "-fPIC", "-w"]
    target = _target(compiler, tuple(flags))  # a cache shared across machines
    flags += defines
    key = hashlib.sha256("\0".join([compiler, *flags, target, source]).encode())
    library = CACHE / f"{key.hexdigest()[:32]}{SUFFIX}"
    if library.exists():
        return library

    # what the preprocessor keeps, so a kernel under #if is not named
    scan = _run(
        [compiler, *flags, "-DCUVOX_SCAN", "-E", "-P", "-x", "c++", "-"], source
    )
    kernels = re.findall(r"\bCUVOX_KERNEL\s+void\s+(\w+)\s*\(", scan)
    tables = re.findall(r"\bCUVOX_GLOBAL\s+[\w\s]*?(\w+)\s*\[", scan)
    team = _collective(scan)
    exports = [f"CUVOX_LAUNCH{'_TEAM' * (k in team)}({k})\n" for k in kernels]
    exports += [f"CUVOX_SIZEOF({t})\n" for t in tables]

    # built aside and moved in at once, as another process may build it too
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE) as build:
        path = Path(build) / "module.cpp"
        path.write_text(source + "\n" + "".join(exports))
        built = Path(build) / f"module{SUFFIX}"
        _run([compiler, *flags, str(path), "-o", str(built)])
        os.replace(built, library)
    return library


def _load_copy(library: Path) -> ctypes.CDLL:
    """`library` loaded from a copy of its own (the loader shares one library per file); the copy's file goes, its mapping stays and keeps the file's inode from another copy."""
    with tempfile.TemporaryDirectory(dir=CACHE, ignore_cleanup_errors=True) as folder:
        copy = Path(folder) / library.name
        shutil.copyfile(library, copy)
        return ctypes.CDLL(str(copy))
