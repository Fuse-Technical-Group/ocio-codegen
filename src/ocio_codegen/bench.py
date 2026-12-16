"""Time the kernel of a transform on a GPU (§spec:artifact-cost).

What a kernel costs depends on the device, the driver and the transform, so
this module measures rather than quotes. The kernel runs under the CUDA
driver over one frame resident on the device. Its arguments are packed once,
and CUDA events recorded either side of each launch time it on the device,
so the figure is the median GPU time of a run after warm-up.

The arithmetic of a report — the median, the table — works on plain values.
The timer is the only part that touches a device, and it reaches the driver
through `cuda`, which loads its bindings lazily.
"""

from __future__ import annotations

import dataclasses
import statistics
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
    timed: Callable[[], float],
    *,
    warmup: int = WARMUP,
    repeats: int = REPEATS,
) -> float:
    """Returns the median of ``repeats`` calls to ``timed``, after ``warmup``
    calls whose figures are dropped. Each call runs the work once and returns
    its duration in milliseconds."""
    for _ in range(warmup):
        timed()
    return statistics.median(timed() for _ in range(repeats))


def frame(width: int, height: int) -> np.ndarray:
    """Returns a seeded frame of uniform values in [0, 1], as planes."""
    rng = np.random.default_rng(SEED)
    return rng.random((CHANNELS, height * width), dtype=np.float32)


class KernelTimer:
    """Times kernels' float32 entry points over the frame on device zero."""

    def __init__(self, planes: np.ndarray) -> None:
        """``planes`` is a C-contiguous frame, as `frame` returns one."""
        self._planes = planes

    def __call__(self, kernel: transpiler.Kernel) -> float:
        """Returns the kernel's median GPU time per frame in milliseconds,
        with each live argument at its default."""
        with (
            cuda.loaded(kernel.code, kernel.entry("f32")) as function,
            cuda.device_planes(self._planes) as (d_in, d_out),
            cuda.event_timer() as timed,
        ):
            packed = cuda.pack(
                d_in,
                d_out,
                self._planes.shape[1],
                kernel.values(),
                kernel.arguments,
            )
            return median_ms(
                lambda: timed(lambda: cuda.launch_packed(function, packed))
            )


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
        "Median GPU time per frame in milliseconds, measured between CUDA "
        "events either side of the launch, input and output on the device, "
        f"after {WARMUP} warm-up runs, over {REPEATS} runs.",
        "",
        "| Transform | GPU time (ms) |",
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
