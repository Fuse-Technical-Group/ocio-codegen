"""Time the kernel of a transform on a GPU (§spec:artifact-cost).

What a kernel costs depends on the device, the driver and the transform, so
this module measures rather than quotes. The kernel runs under the CUDA
driver over one frame resident on the device, and each figure is the median
wall time of a synchronized run after warm-up.

The arithmetic of a report — the median, the table — works on plain values.
The timer is the only part that touches a device, and it reaches the driver
through `cuda`, which loads its bindings lazily.
"""

from __future__ import annotations

import dataclasses
import statistics
import time
from collections.abc import Callable, Iterable

import numpy as np

from ocio_codegen import cuda, transpiler
from ocio_codegen.addressing import Resolved
from ocio_codegen.transpiler import CHANNELS, UnsupportedOpError

#: The frame a consumer's real-time pipeline most often carries: UHD.
DEFAULT_SIZE = (3840, 2160)

#: Untimed runs ahead of the timed ones. The first run of a session loads its
#: module; the next few settle clocks and caches.
WARMUP = 5

#: Timed runs per kernel. The median of these is the figure.
REPEATS = 30

#: The seed of the frame every kernel reads, so two runs time one input.
SEED = 0


@dataclasses.dataclass(frozen=True)
class Machine:
    """What a report was measured on: each field moves the numbers."""

    device: str
    driver: str
    nvrtc: str
    ocio: str
    config: str
    width: int
    height: int


@dataclasses.dataclass(frozen=True)
class Cost:
    """One transform's kernel frame time, or the refusal in its place."""

    label: str
    kernel_ms: float | None = None
    refusal: str | None = None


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
    """Returns a seeded frame of uniform values in [0, 1], as planes."""
    rng = np.random.default_rng(SEED)
    return rng.random((CHANNELS, height * width), dtype=np.float32)


class KernelTimer:
    """Times kernels' float32 entry points over the frame on device zero."""

    def __init__(self, planes: np.ndarray) -> None:
        self._planes = np.ascontiguousarray(planes)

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


def measure(resolved: Resolved, kernel: Callable[[transpiler.Kernel], float]) -> Cost:
    """Returns the kernel's frame time for ``resolved``, or the refusal in
    its place where the compiler will not emit one."""
    try:
        compiled = transpiler.transpile(resolved)
    except UnsupportedOpError as exc:
        return Cost(resolved.endpoints, refusal=str(exc))
    return Cost(resolved.endpoints, kernel_ms=kernel(compiled))


def render(machine: Machine, costs: Iterable[Cost]) -> str:
    """Returns the report as Markdown: the machine, then a row per
    transform, then the reason for each refusal."""
    lines = [
        "# Kernel cost",
        "",
        "| Measured on | |",
        "| --- | --- |",
        f"| Device | {machine.device} |",
        f"| Frame | {machine.width}x{machine.height} float32 planar RGB |",
        f"| CUDA driver | {machine.driver} |",
        f"| NVRTC | {machine.nvrtc} |",
        f"| OCIO | {machine.ocio} |",
        f"| Config | {machine.config} |",
        "",
        "Median wall time per frame in milliseconds, input and output on the "
        f"device, after {WARMUP} warm-up runs, over {REPEATS} runs.",
        "",
        "| Transform | Kernel (ms) |",
        "| --- | ---: |",
    ]
    refusals = []
    for cost in costs:
        if cost.refusal is not None:
            refusals.append(f"- {cost.label}: {cost.refusal}")
        cell = "refused" if cost.kernel_ms is None else f"{cost.kernel_ms:.3f}"
        lines.append(f"| {cost.label} | {cell} |")
    if refusals:
        lines += ["", "Refused:", "", *refusals]
    return "\n".join(lines) + "\n"
