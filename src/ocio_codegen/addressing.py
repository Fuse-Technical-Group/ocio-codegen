"""Resolve a compile request to an OCIO processor (§spec:cuda-kernel).

A request names a config plus either a source and target color space or a
display and a view. Every name is checked against the config that was
actually loaded, so an unresolvable request fails naming both the offender
and the database it was checked against (§spec:cuda-kernel).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from typing import Any

import PyOpenColorIO as OCIO

from ocio_codegen import __version__

#: The config the specification's numbers were measured against. Versioned
#: deliberately: ``ocio://default`` moves between releases, so an artifact
#: built against it cannot say what produced it (§spec:cuda-kernel).
DEFAULT_CONFIG = "ocio://studio-config-v4.0.0_aces-v2.0_ocio-v2.5"

#: The URI this module refuses, for the reason above.
FLOATING_CONFIG = "ocio://default"

#: The reference space to assume when a config declares no reference role.
#: The pinned config leaves ``ROLE_REFERENCE`` empty.
FALLBACK_REFERENCE = "ACES2065-1"

#: Namespace for the keys stamped onto an emitted model's ``metadata_props``.
#: It keeps the package's former name deliberately. The prefix is an artifact
#: format, not an import: a consumer reads these keys off a stored model,
#: so renaming it would make every model emitted before the rename
#: unreadable. It changes only with a format version.
METADATA_PREFIX = "ocio2onnx."

#: What OCIO raises when it refuses. ``ExceptionMissingFile`` does **not**
#: derive from ``OCIO.Exception`` — the bindings hang both off the builtin —
#: so catching the latter alone lets a config naming an absent LUT through.
OCIO_ERRORS = (OCIO.Exception, OCIO.ExceptionMissingFile)

#: The optimization level every processor this module hands out is resolved at.
#:
#: It lives here, rather than beside the oracle that measures against it,
#: because the compiler and the oracle have to read **one** op list. A
#: processor reports the ops as the config declares them; OCIO's CPU renderer
#: runs an optimized rewrite of that list, and the two are the same transform
#: but not the same arithmetic. A display view holds two adjacent matrices that
#: compose to an identity — OCIO folds them and the compiler used to emit both,
#: which round-trips a near-black channel to about 1e-10 instead of to zero. A
#: mirrored gamma downstream turns that into 6e-5, past tolerance, on a value
#: the reference reports as exactly black.
#:
#: ``OPTIMIZATION_FAST_LOG_EXP_POW`` is cleared. It is an approximate ``pow``,
#: ``log``, and ``exp`` whose error exceeds the verification tolerance, so
#: leaving it on would measure a math library rather than this compiler's
#: reading of the config: across the pinned config 110 of the 111 closed-form
#: transforms verify against OCIO's fast path and 111 of 111 against its
#: accurate one. Which flags are set is a correctness decision, not a tuning
#: knob (§spec:verification); ``tests/test_oracle.py`` pins it.
#:
#: ``OPTIMIZATION_LUT_INV_FAST`` stays set, which is the same decision read the
#: other way: cleared, OCIO's inverse ``Lut1D`` renderer parts company with its
#: own fast path at 5 samples, and the fast path is the one that agrees with
#: the encoding.
#:
#: ``OPTIMIZATION_SIMPLIFY_OPS`` is cleared because it decides which parameters
#: stay live (§spec:dynamic-properties). It rewrites a graded op whose values it
#: can express another way — a CDL at a unit power becomes a matrix, and the
#: grade arrives as coefficients no consumer can turn. That is the primary, the
#: commonest CDL there is. The rewrite is also not value-preserving, and OCIO
#: applies it at ``OPTIMIZATION_LOSSLESS``: an inverse clamping CDL answers 1.0
#: for an input of 1 on a lifted channel as an op, and 1.111 once rewritten,
#: because the rewrite drops the style's output clamp. So the op is the correct
#: reading of the two, and clearing the flag costs nothing: it folds only graded
#: ops, so across the pinned config, which carries none, no op count moves.
#: ``tests/test_cdl.py`` pins the clamp and ``tests/test_oracle.py`` the cost.
OPTIMIZATION_FLAGS = OCIO.OptimizationFlags(
    OCIO.OPTIMIZATION_DEFAULT.value
    & ~OCIO.OPTIMIZATION_FAST_LOG_EXP_POW.value
    & ~OCIO.OPTIMIZATION_SIMPLIFY_OPS.value
)


#: The ASC CDL styles a graded render may lead with (§spec:graded-render), by
#: the name a request spells and the OCIO style it selects. ``ASC`` alone: the
#: unclamped style hands the render values past its finite range, where the
#: graph and OCIO part company (§road:unclamped-grade).
GRADE_STYLES = {"ASC": OCIO.CDL_ASC}

#: Where a graded artifact records the style of the grade it leads with. A
#: consumer reads it to know the artifact takes a grade at all.
GRADE_KEY = f"{METADATA_PREFIX}grade"

#: The ``ExposureContrast`` style an exposed request leads with
#: (§spec:exposed-render), by the name its artifact records. Linear alone: it
#: multiplies scene-linear light by ``2 ** stops`` with no curve, which is what
#: exposure means photometrically.
EXPOSURE_STYLE = "linear"

#: Where an exposed artifact records the style of the exposure it leads with. A
#: consumer reads it to know the artifact takes the ``EXPOSURE`` input.
EXPOSURE_KEY = f"{METADATA_PREFIX}exposure"

#: Where an artifact records its target's OCIO ``encoding``, such as
#: ``scene-linear``, ``display-linear`` or ``sdr-video``: whether the values it
#: produces are a quantity of light or an encoded signal, which a consumer
#: holding no config cannot tell from the space's name. Empty when the config
#: declares none.
TARGET_ENCODING_KEY = f"{METADATA_PREFIX}target.encoding"


class AddressError(ValueError):
    """A compile request that the loaded config cannot resolve."""


@dataclasses.dataclass(frozen=True)
class Grade:
    """One setting of a live ASC CDL: the ten numbers a colourist turns.

    The identity is the default, so ``Grade()`` is the grade nobody has touched.
    """

    slope: tuple[float, float, float] = (1.0, 1.0, 1.0)
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    power: tuple[float, float, float] = (1.0, 1.0, 1.0)
    saturation: float = 1.0

    def transform(self, style: str) -> OCIO.CDLTransform:
        """The OCIO transform for this setting, in ``style``."""
        transform = OCIO.CDLTransform()
        transform.setStyle(GRADE_STYLES[style])
        transform.setSlope(list(self.slope))
        transform.setOffset(list(self.offset))
        transform.setPower(list(self.power))
        transform.setSat(self.saturation)
        return transform


#: The grade an artifact's live parameters default to.
IDENTITY_GRADE = Grade()


def exposure_transform(stops: float = 0.0) -> OCIO.ExposureContrastTransform:
    """Returns OCIO's linear ``ExposureContrast`` at ``stops``, its contrast and
    gamma at their identity: the op an exposed request leads with."""
    transform = OCIO.ExposureContrastTransform()
    transform.setStyle(OCIO.EXPOSURE_CONTRAST_LINEAR)
    transform.setExposure(stops)
    return transform


@dataclasses.dataclass(frozen=True)
class Resolved:
    """A compile request bound to a processor, with its provenance.

    ``grade`` names the style of a live CDL leading the processor, or ``None``
    for a request with no grade (§spec:graded-render). ``exposure`` says a live
    linear exposure leads everything, the grade included
    (§spec:exposed-render). The processor itself never carries either: the
    artifact leads with them as live parameters.
    """

    processor: OCIO.Processor
    config_name: str
    config_uri: str
    #: The color space the transform starts in.
    source: str
    #: The color space, or the display, the transform ends in.
    target: str
    #: The view rendered on ``target``, ``None`` for a conversion.
    view: str | None = None
    grade: str | None = None
    exposure: bool = False
    #: The target's OCIO ``encoding``, ``""`` when the config declares none.
    target_encoding: str = ""

    def __post_init__(self) -> None:
        """Refuses an exposure ahead of a transform holding its own
        ``ExposureContrast``: the two would contend for the one ``EXPOSURE``
        input, and the config's own would move to a name its consumer never
        binds (§spec:exposed-render)."""
        if self.exposure and any(
            isinstance(op, OCIO.ExposureContrastTransform)
            for op in self.processor.createGroupTransform()
        ):
            raise AddressError(
                f"{self.endpoints!r} already carries an ExposureContrast, so it "
                "takes no leading exposure; drive the config's own instead"
            )

    @property
    def endpoints(self) -> str:
        """Returns the source and target as one line of text, for a message or
        a label a person reads."""
        target = self.target if self.view is None else f"{self.target} / {self.view}"
        return f"{self.source} -> {target}"

    @property
    def metadata(self) -> dict[str, str]:
        """The provenance an emitted model carries in ``metadata_props``.

        Records the resolved config name beside the URI the caller typed, so
        an artifact says which database produced it rather than which alias
        was used to reach it.
        """
        metadata = {
            f"{METADATA_PREFIX}version": __version__,
            f"{METADATA_PREFIX}ocio.version": OCIO.GetVersion(),
            f"{METADATA_PREFIX}config.name": self.config_name,
            f"{METADATA_PREFIX}config.uri": self.config_uri,
            f"{METADATA_PREFIX}endpoints": self.endpoints,
            TARGET_ENCODING_KEY: self.target_encoding,
        }
        if self.grade is not None:
            metadata[GRADE_KEY] = self.grade
        if self.exposure:
            metadata[EXPOSURE_KEY] = EXPOSURE_STYLE
        return metadata

    def graded(self, grade: Grade) -> OCIO.Processor:
        """The processor led by ``grade`` in this request's style: what a graded
        artifact computes at that setting, and so what it is verified against.
        """
        return self.led(grade=grade)

    def settings(
        self, *, grade: Grade | None = None, exposure: float | None = None
    ) -> tuple[Grade | None, float | None]:
        """Returns the setting of each live op this request carries, each at its
        identity when not given, and ``None`` for an op it does not carry.

        Raises ``ValueError`` for a setting the request carries no op for, so a
        caller binding a knob the artifact lacks hears so rather than
        verifying a different transform from the one it asked about.
        """
        if grade is not None and self.grade is None:
            raise ValueError(f"{self.endpoints!r} carries no grade")
        if exposure is not None and not self.exposure:
            raise ValueError(f"{self.endpoints!r} carries no exposure")
        if self.grade is not None and grade is None:
            grade = IDENTITY_GRADE
        if self.exposure and exposure is None:
            exposure = 0.0
        return grade, exposure

    def leading(
        self, *, grade: Grade | None = None, exposure: float | None = None
    ) -> list[OCIO.Transform]:
        """Returns the live ops that lead the processor, in the order the
        artifact applies them, at the given settings (see `settings`): the
        exposure, then the grade. The compiler emits these and `led` builds its
        reference from them, so the two read one order."""
        grade, exposure = self.settings(grade=grade, exposure=exposure)
        ops: list[OCIO.Transform] = []
        if exposure is not None:
            ops.append(exposure_transform(exposure))
        if grade is not None:
            assert self.grade is not None  # settings returns a grade only then
            ops.append(grade.transform(self.grade))
        return ops

    def led(
        self, *, grade: Grade | None = None, exposure: float | None = None
    ) -> OCIO.Processor:
        """Returns the processor led by every live op this request carries, at
        ``grade`` and ``exposure``, each at its identity when not given, and
        the resolved processor itself when the request carries none.

        Raises ``ValueError`` for a setting the request carries no op for, so a
        caller binding a knob the artifact lacks hears so rather than
        verifying a different transform from the one it asked about.

        Built from the resolved op list rather than from the config, which the
        list already answers for. Optimized at `OPTIMIZATION_FLAGS` like every
        processor this module hands out, so a live op at its identity reduces
        the way OCIO's own renderer reduces it.
        """
        leading = self.leading(grade=grade, exposure=exposure)
        if not leading:
            return self.processor
        group = OCIO.GroupTransform()
        for transform in leading:
            group.appendTransform(transform)
        for transform in self.processor.createGroupTransform():
            group.appendTransform(transform)
        return (
            OCIO.Config.CreateRaw()
            .getProcessor(group)
            .getOptimizedProcessor(OPTIMIZATION_FLAGS)
        )


def load_config(uri: str = DEFAULT_CONFIG) -> OCIO.Config:
    """Load a config by built-in URI (``ocio://…``) or filesystem path.

    Refuses ``ocio://default``: it points at a different config from one OCIO
    release to the next, so a graph built through it cannot record what
    produced it.
    """
    if uri == FLOATING_CONFIG:
        raise AddressError(
            f"{FLOATING_CONFIG} moves between OCIO releases, so an artifact "
            "built against it cannot say which database produced it; name a "
            f"versioned config such as {DEFAULT_CONFIG}"
        )
    try:
        return OCIO.Config.CreateFromFile(uri)
    except OCIO_ERRORS as exc:
        raise AddressError(f"cannot load config {uri!r}: {exc}") from exc


def reference_space(config: OCIO.Config) -> str:
    """The config's reference space.

    ``ROLE_REFERENCE`` is empty in the ACES studio configs, which reference
    ACES2065-1 without declaring the role.
    """
    return config.getCanonicalName(OCIO.ROLE_REFERENCE) or FALLBACK_REFERENCE


def resolve_colorspaces(
    config: OCIO.Config, src: str, dst: str, *, uri: str, exposure: bool = False
) -> Resolved:
    """Resolve a source and target color space to a processor.

    Both names may be color spaces, aliases, or roles, and may name the same
    space. ``exposure`` leads the transform with a live linear exposure
    (§spec:exposed-render).
    """
    _require_colorspace(config, src, uri=uri, role="source")
    _require_colorspace(config, dst, uri=uri, role="target")
    return Resolved(
        processor=_processor(config, src, dst, uri=uri),
        config_name=config.getName(),
        config_uri=uri,
        source=src,
        target=dst,
        exposure=exposure,
        target_encoding=_encoding(config, dst),
    )


def resolve_display_view(
    config: OCIO.Config,
    display: str,
    view: str,
    *,
    src: str | None = None,
    uri: str,
    grade: str | None = None,
    exposure: bool = False,
) -> Resolved:
    """Resolve a display and view to a processor.

    ``src`` defaults to the config's reference space. ``grade`` names a style
    in `GRADE_STYLES` for a render led by a live ASC CDL in ``src``
    (§spec:graded-render), or ``None`` for none. ``exposure`` leads the render,
    and any grade, with a live linear exposure (§spec:exposed-render).
    """
    if grade is not None and grade not in GRADE_STYLES:
        raise AddressError(
            f"grade style {grade!r} has no path in this compiler; "
            f"name one of {', '.join(sorted(GRADE_STYLES))}"
        )
    src = src if src is not None else reference_space(config)
    _require_colorspace(config, src, uri=uri, role="source")

    if display not in set(config.getDisplays()):
        raise AddressError(f"display {display!r} is not in {_label(config, uri)}")
    views = list(config.getViews(display))
    if view not in views:
        raise AddressError(
            f"{view!r} is not a view of display {display!r} in "
            f"{_label(config, uri)}; views are {', '.join(repr(v) for v in views)}"
        )

    return _view_request(
        config, src, display, view, uri=uri, grade=grade, exposure=exposure
    )


def _view_request(
    config: OCIO.Config,
    src: str,
    display: str,
    view: str,
    *,
    uri: str,
    grade: str | None = None,
    exposure: bool = False,
) -> Resolved:
    """Binds a display and view, already checked against ``config``, to a
    processor."""
    transform = OCIO.DisplayViewTransform()
    transform.setSrc(src)
    transform.setDisplay(display)
    transform.setView(view)
    return Resolved(
        processor=_processor(config, transform, uri=uri),
        config_name=config.getName(),
        config_uri=uri,
        source=src,
        target=display,
        view=view,
        grade=grade,
        exposure=exposure,
        target_encoding=_encoding(config, _view_colorspace(config, display, view)),
    )


def _view_colorspace(config: OCIO.Config, display: str, view: str) -> str:
    """The color space a view renders into. A view may name it with OCIO's
    `OCIO_VIEW_USE_DISPLAY_NAME` token, which stands for the display's own
    name, as every view in the studio configs does."""
    name = config.getDisplayViewColorSpaceName(display, view)
    return display if name in ("", OCIO.OCIO_VIEW_USE_DISPLAY_NAME) else name


def _encoding(config: OCIO.Config, name: str) -> str:
    """The OCIO ``encoding`` of the space ``name`` names, ``""`` when the
    config declares none or defines no such space."""
    space = config.getColorSpace(name)
    return space.getEncoding() if space is not None else ""


def enumerate_requests(
    config: OCIO.Config, reference: str | None = None, *, uri: str = ""
) -> Iterator[tuple[str, Resolved]]:
    """Yields every transform worth measuring, resolved, under a short label:
    each color space both ways against the reference, then each display
    view."""
    reference = reference if reference is not None else reference_space(config)

    def conversion(src: str, dst: str) -> Resolved:
        return Resolved(
            processor=_processor(config, src, dst, uri=uri),
            config_name=config.getName(),
            config_uri=uri,
            source=src,
            target=dst,
            target_encoding=_encoding(config, dst),
        )

    for space in config.getColorSpaces():
        name = space.getName()
        if name == reference:
            continue
        yield f"{name} -> ref", conversion(name, reference)
        yield f"ref -> {name}", conversion(reference, name)

    for display in config.getDisplays():
        for view in config.getViews(display):
            yield (
                f"view {display}/{view}",
                _view_request(config, reference, display, view, uri=uri),
            )


def enumerate_transforms(
    config: OCIO.Config, reference: str | None = None, *, uri: str = ""
) -> Iterator[tuple[str, OCIO.Processor]]:
    """Yields the processor of each of `enumerate_requests`' transforms, under
    the same label."""
    for label, resolved in enumerate_requests(config, reference, uri=uri):
        yield label, resolved.processor


def _processor(config: OCIO.Config, *request: Any, uri: str) -> OCIO.Processor:
    """Build a processor, reporting OCIO's own refusal as an ``AddressError``.

    Optimized at `OPTIMIZATION_FLAGS` before it leaves, so every caller — the
    compiler, the census, the oracle — walks the op list OCIO's own renderer
    runs rather than the one the config declares.

    A config parses long before its `FileTransform` references resolve, so a
    config naming a LUT that is missing or unreadable fails here rather than
    at load. That is still a request the loaded config cannot serve, so the
    caller sees the one error type it already handles.
    """
    try:
        return config.getProcessor(*request).getOptimizedProcessor(OPTIMIZATION_FLAGS)
    except OCIO_ERRORS as exc:
        raise AddressError(
            f"{_label(config, uri)} cannot build a processor: {exc}"
        ) from exc


def _require_colorspace(config: OCIO.Config, name: str, *, uri: str, role: str) -> None:
    """Reject a name the loaded config does not carry."""
    if config.getColorSpace(name) is None:
        raise AddressError(
            f"{role} color space {name!r} is not in {_label(config, uri)}"
        )


def _label(config: OCIO.Config, uri: str) -> str:
    """How an error message names the config a check was made against."""
    name = config.getName()
    if name and uri:
        return f"config {name!r} ({uri})"
    return f"config {name or uri}"
