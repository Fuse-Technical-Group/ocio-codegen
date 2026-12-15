"""Time both artifacts of a transform on a GPU (§spec:artifact-cost).

A consumer picks the graph or the kernel per transform, and the answer
depends on the device, the executor and the transform, so this module
measures rather than quotes. The graph runs under ONNX Runtime on a GPU
execution provider and the kernel under the CUDA driver, each over the same
frame resident on the device, and each figure is the median wall time of a
synchronized run after warm-up.

The arithmetic of a report — the median, the winner, the table — works on
plain values. The two timers are the only parts that touch a device, and
both load their runtime lazily, as the oracle does.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import importlib
import pathlib
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Sequence

import numpy as np
import onnx

from ocio_codegen import cuda
from ocio_codegen.addressing import Resolved
from ocio_codegen.builder import CHANNELS, IMAGE_SHAPE
from ocio_codegen.compiler import compile_processor
from ocio_codegen.emitters import UnsupportedOpError

#: The frame a consumer's real-time pipeline most often carries: UHD.
DEFAULT_SIZE = (3840, 2160)

#: Untimed runs ahead of the timed ones. The first run of a session builds
#: its engine or loads its module; the next few settle clocks and caches.
WARMUP = 5

#: Timed runs per artifact. The median of these is the figure.
REPEATS = 30

#: The TensorRT-RTX execution provider. NVIDIA ships it as a plugin library
#: beside the plain onnxruntime package, which ONNX Runtime registers at run
#: time.
RTX_PROVIDER = "NvTensorRTRTXExecutionProvider"

#: The module the TensorRT-RTX plugin's package installs.
RTX_MODULE = "onnxruntime_ep_nv_tensorrt_rtx"

#: The providers onnxruntime-gpu carries, preferred first: TensorRT fuses more
#: of the graph where its libraries load.
GPU_PACKAGE_PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider")

#: Every GPU execution provider the graph may run under. The two runtimes
#: install the same module, so one environment carries one of them.
PROVIDERS = (RTX_PROVIDER, *GPU_PACKAGE_PROVIDERS)

#: The CUDA runtime the TensorRT-RTX plugin links against, by soname.
CUDA_RUNTIME = "libcudart.so.13"

#: The seed of the frame both artifacts read, so two runs time one input.
SEED = 0


class NoGpuProviderError(RuntimeError):
    """ONNX Runtime has no GPU execution provider for the graph."""


@dataclasses.dataclass(frozen=True)
class Machine:
    """What a report was measured on: each field moves the numbers."""

    device: str
    provider: str
    onnxruntime: str
    ocio: str
    config: str
    width: int
    height: int


@dataclasses.dataclass(frozen=True)
class Cost:
    """One transform's frame time per artifact, or the refusal in its place."""

    label: str
    graph_ms: float | None = None
    kernel_ms: float | None = None
    graph_refusal: str | None = None
    kernel_refusal: str | None = None

    @property
    def faster(self) -> str | None:
        """Returns the artifact that costs less, or None unless both ran."""
        if self.graph_ms is None or self.kernel_ms is None:
            return None
        return "kernel" if self.kernel_ms < self.graph_ms else "graph"


def median_ms(
    run: Callable[[], object],
    *,
    warmup: int = WARMUP,
    repeats: int = REPEATS,
    clock: Callable[[], float] = time.perf_counter,
) -> float:
    """Returns the median wall time of ``run`` in milliseconds, over
    ``repeats`` timed calls after ``warmup`` untimed ones. ``run`` returns
    only once its work has finished on the device."""
    for _ in range(warmup):
        run()
    durations = []
    for _ in range(repeats):
        start = clock()
        run()
        durations.append(clock() - start)
    return statistics.median(durations) * 1e3


def gpu_provider(session_providers: Sequence[str]) -> str:
    """Returns the GPU provider a session runs on, or raises
    `NoGpuProviderError`. ONNX Runtime falls back to the CPU without raising
    when a GPU provider fails to load, so the session's own list is the one
    that answers."""
    first = session_providers[0] if session_providers else None
    if first not in PROVIDERS:
        raise NoGpuProviderError(
            "ONNX Runtime fell back to the CPU because no GPU execution provider "
            "loaded; check that the bench or bench-rtx extra's libraries load"
        )
    return first


def frame(width: int, height: int) -> np.ndarray:
    """Returns a seeded frame of uniform values in [0, 1], channels first."""
    rng = np.random.default_rng(SEED)
    return rng.random((1, CHANNELS, height, width), dtype=np.float32)


def _load_cuda_runtime(plugin_dir: pathlib.Path) -> None:
    """Loads the CUDA runtime the TensorRT-RTX plugin links against.

    The plugin finds the runtime by soname. A host with CUDA installed
    resolves it there, as the consumer's image does. The wheel bundles a copy
    under a versioned file name only, so a host without CUDA cannot resolve
    the soname, and this loads the bundled copy under it.
    """
    try:
        ctypes.CDLL(CUDA_RUNTIME, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        bundled = sorted(plugin_dir.glob(f"{CUDA_RUNTIME}.*"))
        if not bundled:
            raise
        ctypes.CDLL(str(bundled[-1]), mode=ctypes.RTLD_GLOBAL)


class GraphTimer:
    """Times graphs under ONNX Runtime on a GPU execution provider, with the
    frame and the output bound on the device so no host transfer is timed.

    The provider follows the runtime the environment carries: the TensorRT-RTX
    plugin where the bench-rtx extra installed it, and otherwise
    onnxruntime-gpu's TensorRT provider where its libraries load, then its CUDA
    provider.
    """

    def __init__(self, image: np.ndarray) -> None:
        plugin = rtx_plugin()
        if plugin is not None:
            _load_cuda_runtime(pathlib.Path(plugin.get_library_path()).parent)
        import onnxruntime as ort

        self._ort = ort
        self._shape = dict(zip(IMAGE_SHAPE, image.shape, strict=True))
        if plugin is not None:
            self._devices = _rtx_devices(ort, plugin.get_library_path())
            # The plugin's device carries NVIDIA's vendor id, and ONNX Runtime
            # has no transfer path to a vendor-less GPU device.
            place = ("gpu", 0, ort.OrtDeviceVendorId.NVIDIA)
        else:
            self._devices = None
            _require_gpu_package(ort)
            place = ("cuda", 0)
        self._image = ort.OrtValue.ortvalue_from_shape_and_type(
            image.shape, np.float32, *place
        )
        self._image.update_inplace(image)
        self._output = ort.OrtValue.ortvalue_from_shape_and_type(
            image.shape, np.float32, *place
        )
        self.provider: str | None = None

    @property
    def version(self) -> str:
        return self._ort.__version__

    def _session(self, model: onnx.ModelProto):
        options = self._ort.SessionOptions()
        options.log_severity_level = 3
        if self._devices is not None:
            # TensorRT-RTX builds an engine for every size the graph accepts
            # unless told the one it runs at; a real-time pipeline runs one.
            for name, size in self._shape.items():
                if isinstance(name, str):
                    options.add_free_dimension_override_by_name(name, size)
            options.add_provider_for_devices(self._devices, {})
            return self._ort.InferenceSession(
                model.SerializeToString(), sess_options=options
            )
        # ONNX Runtime prints a provider that fails to load, and its fallback,
        # to standard output, where the report goes.
        with contextlib.redirect_stdout(sys.stderr):
            return self._ort.InferenceSession(
                model.SerializeToString(),
                options,
                providers=list(GPU_PACKAGE_PROVIDERS),
            )

    def __call__(self, model: onnx.ModelProto) -> float:
        """Returns the graph's median frame time in milliseconds."""
        session = self._session(model)
        self.provider = gpu_provider(session.get_providers())
        binding = session.io_binding()
        binding.bind_ortvalue_input(model.graph.input[0].name, self._image)
        binding.bind_ortvalue_output(model.graph.output[0].name, self._output)

        def run() -> None:
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()

        return median_ms(run)


def rtx_plugin():
    """Returns the TensorRT-RTX plugin's module, or None where it is not
    installed."""
    try:
        plugin = importlib.import_module(RTX_MODULE)
    except ImportError:
        return None
    # The plugin writes soname links into its own directory when imported,
    # and uninstalling it leaves them: Python then imports the bare directory
    # as an empty namespace package.
    return plugin if hasattr(plugin, "get_library_path") else None


def _rtx_devices(ort, library: str) -> list:
    """Returns the TensorRT-RTX plugin's devices, registering it first."""
    # Registering a plugin twice in one process is an error, and a process
    # may build more than one timer.
    if not any(d.ep_name == RTX_PROVIDER for d in ort.get_ep_devices()):
        ort.register_execution_provider_library(RTX_PROVIDER, library)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == RTX_PROVIDER]
    if not devices:
        raise NoGpuProviderError(
            "the TensorRT-RTX execution provider found no supported GPU; it "
            "needs an NVIDIA RTX card, Ampere or later"
        )
    return devices


def _require_gpu_package(ort) -> None:
    """Raises `NoGpuProviderError` unless onnxruntime-gpu's CUDA provider is
    available."""
    # The CUDA and cuDNN libraries the bench extra installs from PyPI are not
    # on the loader's path until this loads them. The CPU-only package has no
    # such function, and the provider check below refuses.
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        preload()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise NoGpuProviderError(
            "this ONNX Runtime has no GPU execution provider; install the bench "
            "extra for TensorRT and CUDA, or bench-rtx for TensorRT-RTX"
        )


class KernelTimer:
    """Times kernels' float32 entry points over the frame on device zero."""

    def __init__(self, image: np.ndarray) -> None:
        self._planes = np.ascontiguousarray(np.reshape(image, (CHANNELS, -1)))

    def __call__(self, source: str) -> float:
        """Returns the kernel's median frame time in milliseconds."""
        count = self._planes.shape[1]
        with (
            cuda.loaded(source, cuda.entry_name("f32")) as kernel,
            cuda.device_planes(self._planes) as (d_in, d_out),
        ):

            def run() -> None:
                cuda.launch(kernel, d_in, d_out, count)
                cuda.synchronize()

            return median_ms(run)


def measure(
    resolved: Resolved,
    graph: Callable[[onnx.ModelProto], float],
    kernel: Callable[[str], float],
) -> Cost:
    """Returns both artifacts' frame times for ``resolved``, with a refusal in
    place of either the compiler will not emit."""
    times: dict[str, float | None] = {"graph": None, "kernel": None}
    refusals: dict[str, str | None] = {"graph": None, "kernel": None}
    try:
        times["graph"] = graph(compile_processor(resolved))
    except UnsupportedOpError as exc:
        refusals["graph"] = str(exc)
    try:
        times["kernel"] = kernel(cuda.kernel_source(resolved))
    except UnsupportedOpError as exc:
        refusals["kernel"] = str(exc)
    return Cost(
        resolved.endpoints,
        graph_ms=times["graph"],
        kernel_ms=times["kernel"],
        graph_refusal=refusals["graph"],
        kernel_refusal=refusals["kernel"],
    )


def render(machine: Machine, costs: Iterable[Cost]) -> str:
    """Returns the report as Markdown: the machine, then a row per
    transform, then the reason for each refusal."""
    costs = list(costs)
    lines = [
        "# Artifact cost",
        "",
        "| Measured on | |",
        "| --- | --- |",
        f"| Device | {machine.device} |",
        f"| Frame | {machine.width}x{machine.height} float32 planar RGB |",
        f"| Graph executor | ONNX Runtime {machine.onnxruntime}, {machine.provider} |",
        f"| OCIO | {machine.ocio} |",
        f"| Config | {machine.config} |",
        "",
        "Median wall time per frame in milliseconds, input and output on the "
        f"device, after {WARMUP} warm-up runs, over {REPEATS} runs.",
        "",
        "| Transform | Graph (ms) | Kernel (ms) | Cheaper |",
        "| --- | ---: | ---: | --- |",
    ]
    refusals = []
    for cost in costs:
        cells = []
        for ms, refusal, artifact in (
            (cost.graph_ms, cost.graph_refusal, "graph"),
            (cost.kernel_ms, cost.kernel_refusal, "kernel"),
        ):
            if refusal is not None:
                refusals.append(f"- {cost.label}, {artifact}: {refusal}")
            cells.append("refused" if ms is None else f"{ms:.3f}")
        cheaper = ""
        if cost.faster is not None:
            ratio = max(cost.graph_ms, cost.kernel_ms) / min(
                cost.graph_ms, cost.kernel_ms
            )
            cheaper = f"{cost.faster} {ratio:.1f}x"
        lines.append(f"| {cost.label} | {cells[0]} | {cells[1]} | {cheaper} |")
    if refusals:
        lines += ["", "Refused:", "", *refusals]
    return "\n".join(lines) + "\n"
