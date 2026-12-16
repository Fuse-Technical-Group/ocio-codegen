"""Compile a transpiled kernel with NVRTC and launch it on a CUDA device
(§spec:cuda-kernel).

The compiler executes a kernel only to verify or measure it; execution in
production is the consumer's (§spec:non-goals). The CUDA bindings load
lazily, inside the functions that need them, so importing this module needs
no toolkit and no device (§spec:architecture).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import numpy as np

from ocio_codegen.transpiler import CHANNELS, Argument, Kernel

__all__ = [
    "compile_cubin",
    "compile_ptx",
    "device_arch",
    "device_name",
    "device_planes",
    "driver_version",
    "event_timer",
    "launch",
    "launch_packed",
    "loaded",
    "nvrtc_version",
    "pack",
    "run_kernel",
]

#: Threads per block for both entry points. One thread per pixel, no shared
#: memory, so occupancy is insensitive to this within the usual range.
BLOCK = 256


def device_arch() -> str:
    """The compute capability NVRTC should target, read off device zero."""
    from cuda.bindings import driver as cu

    _check(cu.cuInit(0))
    device = _check(cu.cuDeviceGet(0))
    major = _check(
        cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device
        )
    )
    minor = _check(
        cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device
        )
    )
    return f"compute_{major}{minor}"


def device_name() -> str:
    """Returns device zero's name, as the driver reports it."""
    from cuda.bindings import driver as cu

    _check(cu.cuInit(0))
    name = _check(cu.cuDeviceGetName(64, _check(cu.cuDeviceGet(0))))
    return name.split(b"\0", 1)[0].decode()


def driver_version() -> str:
    """Returns the CUDA version the driver supports, as ``major.minor``."""
    from cuda.bindings import driver as cu

    _check(cu.cuInit(0))
    version = _check(cu.cuDriverGetVersion())
    return f"{version // 1000}.{version % 1000 // 10}"


def nvrtc_version() -> str:
    """Returns the NVRTC library's version, as ``major.minor``."""
    from cuda.bindings import nvrtc

    err, major, minor = nvrtc.nvrtcVersion()
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC: {err}")
    return f"{major}.{minor}"


def compile_ptx(source: str, arch: str | None = None) -> bytes:
    """Compile a generated kernel to PTX, or fail with NVRTC's own log.

    ``arch`` is a virtual architecture (``compute_75``). PTX is what the
    census compiles, with no device present.
    """
    return _compile(source, arch or device_arch(), cubin=False)


@functools.lru_cache(maxsize=8)
def compile_cubin(source: str, arch: str | None = None) -> bytes:
    """Compile a generated kernel to a cubin for one real architecture
    (``sm_89``; the device's by default), or fail with NVRTC's own log.

    Execution loads this rather than PTX. The driver JIT-compiles PTX, and a
    driver older than the NVRTC that emitted it refuses that PTX even within
    one CUDA major (minor-version compatibility covers binaries, not the
    JIT), so verifying through PTX fails wherever the driver trails the
    toolkit. A cubin needs no JIT.

    Cached, because verifying one kernel at several live settings loads the
    same source once per setting.
    """
    return _compile(
        source, arch or device_arch().replace("compute_", "sm_"), cubin=True
    )


def _compile(source: str, arch: str, *, cubin: bool) -> bytes:
    """NVRTC over ``source`` for ``arch``, returning the PTX or the cubin.

    ``--use_fast_math`` is not an option here but the contract: it selects
    the hardware log2/exp2 paths GLSL's ``pow`` uses, `oracle.TOLERANCE` was
    measured under it, and the accurate paths cost 3x for a difference the
    tolerance cannot see.
    """
    from cuda.bindings import nvrtc

    err, program = nvrtc.nvrtcCreateProgram(
        source.encode(), b"ocio_codegen.cu", 0, [], []
    )
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC: {err}")
    options = [f"--gpu-architecture={arch}".encode(), b"--use_fast_math"]
    (result,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if result != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(program)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"NVRTC refused the generated kernel:\n{log.decode()}")
    if cubin:
        _, size = nvrtc.nvrtcGetCUBINSize(program)
        code = b" " * size
        nvrtc.nvrtcGetCUBIN(program, code)
    else:
        _, size = nvrtc.nvrtcGetPTXSize(program)
        code = b" " * size
        nvrtc.nvrtcGetPTX(program, code)
    return code


def run_kernel(
    kernel: Kernel,
    samples: np.ndarray,
    precision: str = "f32",
    *,
    settings: Sequence[Any] | None = None,
) -> np.ndarray:
    """Executes a generated kernel over lattice-shaped samples, on device zero.

    ``precision`` names the entry point. The half path quantizes the samples
    to float16 on the way in, which is the claim that entry point makes: the
    same arithmetic behind half-precision edges. ``settings`` holds one
    setting per live argument, in launch order — a `Grade` for a CDL, stops
    for an exposure — and each argument runs at its default when it is
    ``None``. Raises ``ValueError`` when ``settings`` holds a different count.
    """
    values = kernel.values(settings)
    from cuda.bindings import driver as cu

    shape = np.shape(samples)
    planes = np.ascontiguousarray(np.reshape(samples, (CHANNELS, -1)), dtype=np.float32)
    host_in = planes if precision == "f32" else planes.astype(np.float16)

    with (
        loaded(kernel.code, kernel.entry(precision)) as function,
        device_planes(host_in) as (d_in, d_out),
    ):
        launch(function, d_in, d_out, planes.shape[1], values, kernel.arguments)
        host_out = np.empty_like(host_in)
        _check(cu.cuMemcpyDtoH(host_out.ctypes.data, d_out, host_out.nbytes))
    return np.reshape(host_out.astype(np.float32), shape)


@contextlib.contextmanager
def loaded(source: str, entry: str) -> Iterator[object]:
    """Yields ``entry`` of ``source``, compiled to a cubin for device zero and
    loaded into its primary context, which stays current for the caller."""
    from cuda.bindings import driver as cu

    code = compile_cubin(source)
    context = _check(cu.cuDevicePrimaryCtxRetain(_check(cu.cuDeviceGet(0))))
    _check(cu.cuCtxSetCurrent(context))
    module = _check(cu.cuModuleLoadData(code))
    try:
        yield _check(cu.cuModuleGetFunction(module, entry.encode()))
    finally:
        cu.cuModuleUnload(module)


@contextlib.contextmanager
def device_planes(host_in: np.ndarray) -> Iterator[tuple[object, object]]:
    """Yields an input and an output buffer on the current device, each the
    size of ``host_in``, with ``host_in`` copied into the first."""
    from cuda.bindings import driver as cu

    d_in = _check(cu.cuMemAlloc(host_in.nbytes))
    d_out = _check(cu.cuMemAlloc(host_in.nbytes))
    try:
        _check(cu.cuMemcpyHtoD(d_in, host_in.ctypes.data, host_in.nbytes))
        yield d_in, d_out
    finally:
        cu.cuMemFree(d_in)
        cu.cuMemFree(d_out)


@dataclasses.dataclass(frozen=True, eq=False)
class Packed:
    """A launch's grid and arguments, laid out once for the driver.

    ``buffers`` holds the host arrays ``pointers`` addresses, so they live
    as long as the record does.
    """

    blocks: int
    buffers: tuple[np.ndarray, ...]
    pointers: np.ndarray


def pack(
    d_in,
    d_out,
    count: int,
    values: Sequence[tuple[float, ...]],
    arguments: Sequence[Argument],
) -> Packed:
    """Returns the launch over ``count`` planar pixels, one thread per pixel,
    with ``values`` as the by-value arguments its entry point takes,
    described by ``arguments``, in `Kernel.arguments` order. Raises
    ``ValueError`` when the two hold different counts."""
    buffers = [
        np.array([int(d_in)], dtype=np.uint64),
        np.array([int(d_out)], dtype=np.uint64),
        np.array([count], dtype=np.int32),
    ]
    buffers += [
        np.array(value, dtype=argument.dtype)
        for value, argument in zip(values, arguments, strict=True)
    ]
    return Packed(
        blocks=(count + BLOCK - 1) // BLOCK,
        buffers=tuple(buffers),
        pointers=np.array([b.ctypes.data for b in buffers], dtype=np.uint64),
    )


def launch_packed(kernel, packed: Packed) -> None:
    """Launches ``kernel`` with ``packed`` on the default stream."""
    from cuda.bindings import driver as cu

    _check(
        cu.cuLaunchKernel(
            kernel,
            packed.blocks,
            1,
            1,
            BLOCK,
            1,
            1,
            0,
            0,
            packed.pointers.ctypes.data,
            0,
        )
    )


def launch(
    kernel,
    d_in,
    d_out,
    count: int,
    values: Sequence[tuple[float, ...]],
    arguments: Sequence[Argument],
) -> None:
    """Launches ``kernel`` over ``count`` planar pixels on the default stream,
    packed as `pack` lays the launch out. Raises ``ValueError`` when
    ``values`` and ``arguments`` hold different counts."""
    launch_packed(kernel, pack(d_in, d_out, count, values, arguments))


@contextlib.contextmanager
def event_timer() -> Iterator[Callable[[Callable[[], object]], float]]:
    """Yields a timer that runs a callable and returns, in milliseconds, the
    device time between two events recorded on the default stream either
    side of it. The host's own time in the callable falls outside the
    figure, except where it delays the device."""
    from cuda.bindings import driver as cu

    flags = cu.CUevent_flags.CU_EVENT_DEFAULT
    start = _check(cu.cuEventCreate(flags))
    try:
        end = _check(cu.cuEventCreate(flags))
        try:

            def timed(run: Callable[[], object]) -> float:
                _check(cu.cuEventRecord(start, 0))
                run()
                _check(cu.cuEventRecord(end, 0))
                _check(cu.cuEventSynchronize(end))
                return float(_check(cu.cuEventElapsedTime(start, end)))

            yield timed
        finally:
            cu.cuEventDestroy(end)
    finally:
        cu.cuEventDestroy(start)


def _check(result):
    """Unpack a cuda-python result tuple, raising on any error code."""
    from cuda.bindings import driver as cu

    error, *rest = result if isinstance(result, tuple) else (result,)
    if error != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver: {error}")
    return rest[0] if len(rest) == 1 else rest
