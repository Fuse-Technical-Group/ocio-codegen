"""OCIO's CPU processor is the oracle (§spec:verification).

The failure mode this catches is not a wrong constant but a subtly wrong
reading of the config — a direction inverted, a breakpoint on the wrong side
of a comparison. Hand-checked values do not catch that; a lattice against the
reference does. So the harness comes before the emitters: it is the failing
test each one is written against.

Every sample it draws is evidence: one the tolerance decides, or one where the
two sides carry the same class of non-finite value. None is dropped, and a
graph verifies only once the finite kind has occurred (§spec:evidence-floor).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import onnx
import PyOpenColorIO as OCIO

from ocio_codegen import cuda, emitters, transpiler
from ocio_codegen.addressing import (
    CDL,
    OPTIMIZATION_FLAGS,
    Chain,
    Exposure,
    Grade,
    Resolved,
    dynamic_transform,
)
from ocio_codegen.builder import INPUT
from ocio_codegen.compiler import compile_processor
from ocio_codegen.transpiler import CHANNELS

#: Re-exported: the reference is OCIO's CPU processor at the same optimization
#: level the compiler read its op list at, and reading them from one place is
#: what makes that so (`addressing.OPTIMIZATION_FLAGS`).
__all__ = [
    "GPU_TOLERANCE",
    "OPTIMIZATION_FLAGS",
    "Comparison",
    "checked_settings",
    "checks",
    "compare",
    "lattice",
    "verify",
    "verify_kernel",
]

#: A dense sweep across and beyond the unit interval.
SWEEP = (-1.0, 2.0, 401)

#: Values outside any transform's design range. float16's finite limit bounds
#: both ends: a consumer feeding a half-float image cannot exceed it.
EXTREMES = (-65504.0, -100.0, 100.0, 1000.0, 65504.0)

#: Either side of zero, where a log or a division is most fragile.
NEAR_ZERO = (-1e-3, -1e-6, 0.0, 1e-9, 1e-6, 1e-3)

#: 18% mid grey, diffuse white, and the two decades around them.
ANCHORS = (0.0078125, 0.18, 1.0, 10.0)

#: How far either side of a breakpoint the lattice samples. The absolute term
#: is a floor: scaling a breakpoint near zero moves it nowhere.
BREAKPOINT_REL = 1e-4
BREAKPOINT_ABS = 1e-6

#: Each channel carries the same values in a different order, so a graph that
#: swaps or drops a channel cannot agree with the reference.
CHANNEL_ROLLS = (0, 7, 13)


@dataclasses.dataclass(frozen=True)
class Tolerance:
    """The looser of an absolute and a relative bound (§spec:verification).

    Stated both ways because either alone is wrong, and combined with ``max``
    rather than a sum: a sum would admit up to twice the deviation wherever
    the two bounds meet.
    """

    absolute: float
    relative: float

    def bound(self, want):
        """The largest deviation from ``want`` that still agrees."""
        return np.maximum(self.absolute, self.relative * np.abs(want))


TOLERANCE = Tolerance(absolute=2e-5, relative=1e-4)

#: What the kernel is held to (§spec:verification). Wider than the graph's
#: `TOLERANCE` because GPU transcendentals are not libm: OCIO's own GPU
#: renderer lands ~3e-5 from its CPU renderer on these transforms, and the
#: kernel was measured at 5.8e-5 worst-case over two million stress samples
#: (1.2e-6 across the verification lattice). The band still catches what
#: verification exists to catch — a transposed matrix, an off-by-one table
#: index — which miss by orders of magnitude.
GPU_TOLERANCE = Tolerance(absolute=2e-4, relative=1e-3)


@dataclasses.dataclass(frozen=True)
class Worst:
    """The sample that missed the tolerance by the widest margin."""

    channel: int
    index: int
    value: float
    want: float
    got: float
    absolute: float
    relative: float


@dataclasses.dataclass(frozen=True)
class Inverted:
    """A sample where the graph answered a different kind of value.

    There is no deviation to report — the point is which of the four answers
    each side gave, and at which input.
    """

    channel: int
    index: int
    value: float
    want: float
    got: float


@dataclasses.dataclass(frozen=True)
class Comparison:
    """What the oracle found, in enough detail to act on without a debugger.

    Every sample lands in exactly one of three counts (§spec:evidence-floor):
    ``compared`` held against the tolerance, ``matched`` where both sides are
    the same class of non-finite value, and ``disagreed`` where the classes
    differ. Their sum is the lattice, so a report states what was established
    rather than what survived a filter.

    Each of the two ways to fail names a sample: ``worst`` the widest miss of
    the tolerance, ``inverted`` the first class disagreement.
    """

    compared: int
    failures: int
    matched: int
    disagreed: int
    max_abs: float
    max_rel: float
    worst: Worst | None
    inverted: Inverted | None = None

    @property
    def ok(self) -> bool:
        """Every finite comparison inside the tolerance, every other sample on
        the reference's class, and evidence that the finite kind occurred at
        all (§spec:evidence-floor)."""
        return self.failures == 0 and self.disagreed == 0 and self.compared > 0

    def __str__(self) -> str:
        parts = [
            f"{self.failures} of {self.compared} samples outside tolerance "
            f"(max abs {self.max_abs:.3g}, max rel {self.max_rel:.3g})"
            if self.compared
            else "no finite sample was compared, so nothing was established"
        ]
        if self.matched:
            parts.append(f"{self.matched} non-finite samples agreed on class")
        if self.disagreed:
            parts.append(
                f"{self.disagreed} samples disagreed on class "
                "(finite, +inf, -inf, and NaN are four distinct answers)"
            )
        if self.inverted is not None:
            i = self.inverted
            parts.append(
                f"first at channel {i.channel} index {i.index}, "
                f"input {i.value:.9g}: want {i.want:.9g}, got {i.got:.9g}"
            )
        if self.worst is not None:
            w = self.worst
            parts.append(
                f"worst at channel {w.channel} index {w.index}, "
                f"input {w.value:.9g}: want {w.want:.9g}, got {w.got:.9g} "
                f"(abs {w.absolute:.3g}, rel {w.relative:.3g})"
            )
        return "; ".join(parts)


#: The four answers a sample can carry. A non-finite value has no magnitude to
#: measure a tolerance against, so agreement there is agreement on the class
#: (§spec:evidence-floor).
FINITE, POSITIVE_INFINITY, NEGATIVE_INFINITY, NOT_A_NUMBER = range(4)


def channel_of(index: int, shape: tuple[int, ...]) -> int:
    """Which channel a flat index falls in.

    Zero where the arrays carry no channel axis, which is a caller comparing
    bare vectors rather than a lattice.
    """
    return int(np.unravel_index(index, shape)[1]) if len(shape) > 1 else 0


def classify(values: np.ndarray) -> np.ndarray:
    """Which of the four classes each value falls in.

    The labels carry no order or magnitude; they exist to be compared for
    equality.
    """
    return np.select(
        [np.isfinite(values), np.isnan(values), values == np.inf],
        [FINITE, NOT_A_NUMBER, POSITIVE_INFINITY],
        default=NEGATIVE_INFINITY,
    )


def straddle(value: float) -> tuple[float, float, float]:
    """A breakpoint and the two values either side of it."""
    delta = max(abs(value) * BREAKPOINT_REL, BREAKPOINT_ABS)
    return value, value - delta, value + delta


def lattice(processor: OCIO.Processor | None = None) -> np.ndarray:
    """Input samples shaped ``(1, 3, 1, N)`` at float32.

    Covers the unit interval and beyond, the out-of-range extremes, both sides
    of zero, and the grey and white anchors. Given a processor, each op is
    asked where it switches branches and the lattice straddles every answer
    (``emitters.breakpoints``), so an op added later widens the lattice by
    declaring its breakpoints rather than by editing this function.
    """
    points = [
        np.linspace(*SWEEP),
        np.array(EXTREMES + NEAR_ZERO + ANCHORS, dtype=np.float64),
    ]
    if processor is not None:
        for transform in processor.createGroupTransform():
            for value in emitters.breakpoints(transform):
                points.append(np.array(straddle(value), dtype=np.float64))

    values = np.unique(np.concatenate(points)).astype(np.float32)
    rolled = np.stack([np.roll(values, roll) for roll in CHANNEL_ROLLS])
    return np.ascontiguousarray(rolled.reshape(1, CHANNELS, 1, -1))


def cpu_reference(
    processor: OCIO.Processor,
    samples: np.ndarray,
    *,
    cpu: OCIO.CPUProcessor | None = None,
) -> np.ndarray:
    """Run ``samples`` through OCIO's CPU processor.

    ``cpu`` is `cpu_processor`'s answer for ``processor``, for a caller
    running the same processor many times; it is built here when not given.

    ``applyRGB`` wants a contiguous ``(N, 3)`` float32 array and mutates it in
    place, so the channels-first lattice is transposed in and back out.

    The copy is unconditional. Transposing a lattice of more than one column
    yields a non-contiguous array, so ``ascontiguousarray`` alone happens to
    copy — but at one column it returns the caller's own buffer, and OCIO then
    overwrites the samples a caller is about to hand to the graph.
    """
    shape = np.shape(samples)
    planes = np.reshape(samples, (shape[0], CHANNELS, -1))
    pixels = np.array(
        planes.transpose(0, 2, 1).reshape(-1, CHANNELS), dtype=np.float32, order="C"
    )
    (cpu if cpu is not None else cpu_processor(processor)).applyRGB(pixels)
    return np.reshape(
        pixels.reshape(planes.shape[0], planes.shape[2], CHANNELS).transpose(0, 2, 1),
        shape,
    )


def cpu_processor(processor: OCIO.Processor) -> OCIO.CPUProcessor:
    """Returns OCIO's CPU renderer for ``processor``, at `OPTIMIZATION_FLAGS`."""
    return processor.getOptimizedCPUProcessor(OPTIMIZATION_FLAGS)


def reference_band(
    processor: OCIO.Processor,
    samples: np.ndarray,
    *,
    cpu: OCIO.CPUProcessor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """The lowest and highest finite answers OCIO gives within one float32 ulp
    of each sample (§spec:verification).

    Each channel is nudged one ulp down and one ulp up in turn, so the band
    spans seven evaluations: the sample itself and its six neighbours. A
    neighbour whose answer is not finite is left out, and the sample's own
    answer is always in, so the band holds the reference wherever the
    reference is finite. ``cpu`` is as `cpu_reference` takes it.
    """
    samples = np.asarray(samples, dtype=np.float32)
    # Built once for all seven evaluations rather than once per evaluation.
    cpu = cpu if cpu is not None else cpu_processor(processor)
    want = cpu_reference(processor, samples, cpu=cpu)
    low = np.where(np.isfinite(want), want, np.inf)
    high = np.where(np.isfinite(want), want, -np.inf)
    planes = np.reshape(samples, (np.shape(samples)[0], CHANNELS, -1))
    for channel in range(CHANNELS):
        for direction in (-np.inf, np.inf):
            nudged = planes.copy()
            nudged[:, channel] = np.nextafter(nudged[:, channel], np.float32(direction))
            answer = cpu_reference(
                processor, nudged.reshape(np.shape(samples)), cpu=cpu
            )
            finite = np.isfinite(answer)
            low = np.where(finite, np.minimum(low, answer), low)
            high = np.where(finite, np.maximum(high, answer), high)
    return low, high


def run_graph(
    model: onnx.ModelProto,
    samples: np.ndarray,
    parameters: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Execute an emitted graph over ``samples``.

    ``parameters`` binds live inputs (§spec:dynamic-properties). One left
    unbound reads the default the graph carries, which is what makes a sweep a
    statement about one artifact rather than about several.

    It cannot bind the image. A caller that named it there would run the graph
    on one array while `compare` held the answer against a reference computed
    from another, and at a matching shape that reports agreement — a graph
    certified on evidence it never produced, which is the one failure this
    module exists to prevent (§spec:verification).
    """
    # Executing a graph is the one thing here that needs the runtime; a
    # caller verifying a different executor (`verify_kernel`) compares against
    # the same reference without it.
    import onnxruntime as ort

    inputs = graph_inputs(samples, parameters)
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    return session.run(None, inputs)[0]


def graph_inputs(
    samples: np.ndarray, parameters: Mapping[str, Any] | None = None
) -> dict[str, np.ndarray]:
    """Returns the inputs a run of an emitted graph is fed: the image, and
    each live parameter ``parameters`` binds. Raises `ValueError` where
    ``parameters`` names the image (see `run_graph`)."""
    bound = dict(parameters or {})
    if INPUT in bound:
        raise ValueError(f"{INPUT!r} is the image, not a live parameter")
    inputs = {
        name: np.asarray(value, dtype=np.float32) for name, value in bound.items()
    }
    inputs[INPUT] = np.ascontiguousarray(samples, dtype=np.float32)
    return inputs


def compare(
    want: np.ndarray,
    got: np.ndarray,
    samples: np.ndarray | None = None,
    *,
    tolerance: Tolerance = TOLERANCE,
    band: tuple[np.ndarray, np.ndarray] | None = None,
) -> Comparison:
    """Hold the graph's output against the reference (§spec:verification).

    ``band`` is `reference_band`'s answer for the same samples. Given, a
    finite answer is measured by its distance from that interval rather than
    from the reference alone, so an answer OCIO itself gives within one ulp of
    the input agrees. The tolerance is still the reference's, and the class
    match and the worst sample still read the reference.

    No sample is dropped (§spec:evidence-floor). Where both sides are finite
    the tolerance decides. Where either is not — some transforms overflow
    float32 at 65504 — there is no magnitude to measure, so the graph shall
    return the class the reference returned: a reference falling to ``-inf``
    where the graph climbs to ``+inf`` is a direction inverted, not agreement.

    Agreement also needs one finite comparison. A reference that is non-finite
    across the whole lattice otherwise certifies a graph on no evidence.

    ``tolerance`` defaults to the graph's bound; an executor whose arithmetic
    is legitimately different hands over its own (`GPU_TOLERANCE`).
    """
    want = np.asarray(want, dtype=np.float64)
    got = np.asarray(got, dtype=np.float64)
    if want.shape != got.shape:
        raise ValueError(f"reference is {want.shape}, graph output is {got.shape}")
    if samples is not None and np.shape(samples) != want.shape:
        # Only the two report paths read it, so a mismatch would otherwise
        # surface as an IndexError on the way to explaining a failure.
        raise ValueError(f"reference is {want.shape}, samples are {np.shape(samples)}")

    want_class = classify(want)
    agree = want_class == classify(got)
    usable = np.flatnonzero(agree & (want_class == FINITE))

    w = want.ravel()[usable]
    g = got.ravel()[usable]
    if band is None:
        deviation = np.abs(g - w)
    else:
        low = np.asarray(band[0], dtype=np.float64).ravel()[usable]
        high = np.asarray(band[1], dtype=np.float64).ravel()[usable]
        deviation = np.maximum(np.maximum(low - g, g - high), 0.0)
    relative = np.divide(deviation, np.abs(w), out=np.zeros_like(w), where=w != 0)
    bound = tolerance.bound(w)
    over = deviation > bound

    def input_at(index):
        return float(samples.ravel()[index]) if samples is not None else np.nan

    worst = None
    if over.any():
        k = int(np.argmax(deviation / bound))
        worst = Worst(
            channel=channel_of(usable[k], want.shape),
            index=int(usable[k]),
            value=input_at(usable[k]),
            want=float(w[k]),
            got=float(g[k]),
            absolute=float(deviation[k]),
            relative=float(relative[k]),
        )

    inverted = None
    disagreeing = np.flatnonzero(~agree)
    if disagreeing.size:
        first = int(disagreeing[0])
        inverted = Inverted(
            channel=channel_of(first, want.shape),
            index=first,
            value=input_at(first),
            want=float(want.ravel()[first]),
            got=float(got.ravel()[first]),
        )

    return Comparison(
        compared=usable.size,
        failures=int(over.sum()),
        matched=int((agree & (want_class != FINITE)).sum()),
        disagreed=disagreeing.size,
        max_abs=float(deviation.max()) if deviation.size else 0.0,
        max_rel=float(relative.max()) if relative.size else 0.0,
        worst=worst,
        inverted=inverted,
    )


def verify(resolved: Resolved, model: onnx.ModelProto | None = None) -> Comparison:
    """Hold a graph against the oracle, compiling one if none is given.

    A caller holding the model it is about to write hands it over, so what is
    verified is the artifact rather than a second compilation of the request.
    """
    reference = resolved.processor
    samples = lattice(reference)
    cpu = cpu_processor(reference)
    return compare(
        cpu_reference(reference, samples, cpu=cpu),
        run_graph(compile_processor(resolved) if model is None else model, samples),
        samples,
        band=reference_band(reference, samples, cpu=cpu),
    )


#: The settings each kind of live step is held at beside the one it authors
#: (§spec:chain): a gain and a cut either side of the identity, and grades
#: with every channel different, a lift and a crush, a power either side of
#: one, and saturation both ways. "Verified" then covers the knob rather than
#: its default.
SETTING_CHECKS: dict[type, tuple] = {
    CDL: (
        Grade(
            slope=(1.1, 0.95, 0.8),
            offset=(0.02, 0.0, -0.03),
            power=(1.2, 1.0, 0.85),
            saturation=1.25,
        ),
        Grade(slope=(0.8, 0.9, 1.2), offset=(-0.01, 0.0, 0.01), saturation=0.7),
    ),
    Exposure: (2.5, -2.5),
}


def checked_settings(chain: Chain) -> list[tuple | None]:
    """Returns the settings a chain's kernel is held at: ``None`` for the
    settings its steps author, then each of `SETTING_CHECKS` across every
    live step at once. A chain with no live step is held once."""
    if not chain.live:
        return [None]
    count = max(len(SETTING_CHECKS[type(step)]) for step in chain.live)
    return [None] + [
        tuple(_cycled(SETTING_CHECKS[type(step)], k) for step in chain.live)
        for k in range(count)
    ]


#: The settings each config property is held at beside the config's value
#: (§spec:dynamic-properties): two stops either way, contrast and gamma either
#: side of one, and a grade moving every knob a style reads. A grading
#: property's setting depends on the op's style, so it is built from it.
PROPERTY_CHECKS: dict[str, tuple] = {
    "EXPOSURE": (2.0, -2.0),
    "CONTRAST": (1.25, 0.8),
    "GAMMA": (1.2, 0.85),
    "GRADING_PRIMARY": (
        lambda style: _primary(style, contrast=1.1, gamma=0.9, saturation=1.2),
        lambda style: _primary(style, contrast=0.9, gamma=1.15, saturation=0.8),
    ),
    "GRADING_TONE": (
        lambda style: _tone(style, midtones=1.2, contrast=1.1),
        lambda style: _tone(style, midtones=0.85, contrast=0.9),
    ),
}


def _primary(style, *, contrast: float, gamma: float, saturation: float):
    """Returns a `GradingPrimary` in ``style`` off its identity, with every
    channel different."""
    value = OCIO.GradingPrimary(style)
    value.contrast = OCIO.GradingRGBM(contrast, 1.0, 1.0 / contrast, 1.0)
    value.gamma = OCIO.GradingRGBM(gamma, 1.0, 1.0 / gamma, 1.0)
    value.saturation = saturation
    return value


def _tone(style, *, midtones: float, contrast: float):
    """Returns a `GradingTone` in ``style`` with its midtones moved per
    channel and its s-contrast off one."""
    value = OCIO.GradingTone(style)
    middle = value.midtones
    value.midtones = OCIO.GradingRGBMSW(
        midtones, 1.0, 2.0 - midtones, 1.0, middle.start, middle.width
    )
    value.scontrast = contrast
    return value


def _cycled(values: Sequence, k: int):
    """Returns the ``k``-th of ``values``, cycling, so a knob with fewer
    checks than another repeats its own rather than running out."""
    return values[k % len(values)]


def checks(resolved: Resolved, kernel: transpiler.Kernel) -> list[tuple | None]:
    """Returns the settings a kernel is held at, as `verify_kernel` takes
    them. The first, ``None``, holds the live steps and the properties where
    the chain and the config author them. Each after it holds one setting per
    argument of ``kernel``, moving every live step, as `checked_settings`
    does, and every property the processor carries dynamic off it at once; a
    property no op carries dynamic stays at the config's value, ``None``."""
    steps = checked_settings(resolved.chain)
    held = {}
    for kind in dict.fromkeys(a.step for a in kernel.arguments if a.from_config):
        carrier = dynamic_transform(resolved.processor, kind)
        if carrier is not None:
            held[kind] = [
                value(carrier.getStyle()) if callable(value) else value
                for value in PROPERTY_CHECKS[kind]
            ]
    # `checked_settings` lists a live step's setting at its place among the
    # chain's live steps, which is its argument's among the steps' arguments.
    slot = {
        a.position: index
        for index, a in enumerate(a for a in kernel.arguments if not a.from_config)
    }

    def setting(argument: transpiler.Argument, k: int) -> Any:
        if not argument.from_config:
            return _cycled(steps[1:], k)[slot[argument.position]]
        if argument.step in held:
            return _cycled(held[argument.step], k)
        return None

    count = max(len(steps) - 1, *(len(values) for values in held.values()), 0)
    return [None] + [
        tuple(setting(a, k) for a in kernel.arguments) for k in range(count)
    ]


def verify_kernel(
    resolved: Resolved,
    kernel: transpiler.Kernel | None = None,
    *,
    settings: Sequence | None = None,
    properties: Mapping[str, Any] | None = None,
) -> Comparison:
    """Hold a kernel against the oracle at `GPU_TOLERANCE`, on device zero.

    The same lattice and the same reference as the graph's verification
    (§spec:verification); only the tolerance differs, for the reason it
    documents. A caller holding the kernel it is about to write hands it
    over, so what is verified is the artifact.

    ``settings`` holds one setting per argument of ``kernel``, as `checks`
    gives them: a live step's (§spec:chain), or a property's value, either
    ``None`` where the chain or the config authors it. ``properties`` sets
    each property it names by kind, over ``settings``. The reference is
    OCIO's processor for the whole chain at those settings, and the kernel
    runs at the same ones, each property argument at the value OCIO's shader
    for the reference passes. ``None`` and no ``properties`` hold every
    argument where the chain and the config author it.
    """
    kernel = transpiler.transpile(resolved) if kernel is None else kernel
    if properties:
        settings = [
            properties.get(a.step, setting) if a.from_config else setting
            for a, setting in zip(
                kernel.arguments,
                [None] * len(kernel.arguments) if settings is None else settings,
                strict=True,
            )
        ]
    if settings is None:
        reference = resolved.processor
        arguments = None
    else:
        reference = resolved.reference(*transpiler.split_settings(kernel, settings))
        arguments = transpiler.launch_settings(kernel, settings, reference)
    # Per setting, not per chain: a CDL's breakpoints move with its grade
    # (`emitters.cdl_breakpoints`), so the lattice does too.
    samples = lattice(reference)
    cpu = cpu_processor(reference)
    return compare(
        cpu_reference(reference, samples, cpu=cpu),
        cuda.run_kernel(kernel, samples, settings=arguments),
        samples,
        tolerance=GPU_TOLERANCE,
        band=reference_band(reference, samples, cpu=cpu),
    )
