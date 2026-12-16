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

import dataclasses
import statistics
import time
from collections.abc import Callable, Iterable

import numpy as np
import onnx

from ocio_codegen import cuda, transpiler
from ocio_codegen.addressing import Resolved
from ocio_codegen.builder import IMAGE_SHAPE
from ocio_codegen.compiler import compile_processor
from ocio_codegen.gpu_runtime import GpuRuntime
from ocio_codegen.transpiler import CHANNELS, UnsupportedOpError

#: The frame a consumer's real-time pipeline most often carries: UHD.
DEFAULT_SIZE = (3840, 2160)

#: Untimed runs ahead of the timed ones. The first run of a session builds
#: its engine or loads its module; the next few settle clocks and caches.
WARMUP = 5

#: Timed runs per artifact. The median of these is the figure.
REPEATS = 30

#: The seed of the frame both artifacts read, so two runs time one input.
SEED = 0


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


def frame(width: int, height: int) -> np.ndarray:
    """Returns a seeded frame of uniform values in [0, 1], channels first."""
    rng = np.random.default_rng(SEED)
    return rng.random((1, CHANNELS, height, width), dtype=np.float32)


class GraphTimer:
    """Times graphs under ONNX Runtime on the runtime's GPU execution
    provider, with the frame and the output bound on the device so no host
    transfer is timed."""

    def __init__(self, image: np.ndarray, runtime: GpuRuntime) -> None:
        self._runtime = runtime
        self._sizes = {
            name: size
            for name, size in zip(IMAGE_SHAPE, image.shape, strict=True)
            if isinstance(name, str)
        }
        self._image = runtime.device_value(image.shape)
        self._image.update_inplace(image)
        self._output = runtime.device_value(image.shape)

    @property
    def provider(self) -> str | None:
        return self._runtime.provider_name

    @property
    def version(self) -> str:
        return self._runtime.version

    def __call__(self, model: onnx.ModelProto) -> float:
        """Returns the graph's median frame time in milliseconds."""
        session = self._runtime.session(model, self._sizes)
        binding = session.io_binding()
        binding.bind_ortvalue_input(model.graph.input[0].name, self._image)
        binding.bind_ortvalue_output(model.graph.output[0].name, self._output)

        def run() -> None:
            session.run_with_iobinding(binding)
            binding.synchronize_outputs()

        return median_ms(run)


class KernelTimer:
    """Times kernels' float32 entry points over the frame on device zero."""

    def __init__(self, image: np.ndarray) -> None:
        self._planes = np.ascontiguousarray(np.reshape(image, (CHANNELS, -1)))

    def __call__(self, kernel: transpiler.Kernel) -> float:
        """Returns the kernel's median frame time in milliseconds, with each
        live argument at its default."""
        count = self._planes.shape[1]
        values = [argument.default for argument in kernel.arguments]
        with (
            cuda.loaded(kernel.code, kernel.entry("f32")) as function,
            cuda.device_planes(self._planes) as (d_in, d_out),
        ):

            def run() -> None:
                cuda.launch(function, d_in, d_out, count, values, kernel.arguments)
                cuda.synchronize()

            return median_ms(run)


def measure(
    resolved: Resolved,
    graph: Callable[[onnx.ModelProto], float],
    kernel: Callable[[transpiler.Kernel], float],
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
        times["kernel"] = kernel(transpiler.transpile(resolved))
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
