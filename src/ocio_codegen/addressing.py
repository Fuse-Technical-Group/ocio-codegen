"""Resolve a chain of steps to OCIO processors (§spec:chain).

A request names a config and an ordered chain of steps: conversions between
two color spaces, display views, and grading steps that stay live in the
kernel. Every name is checked against the config that was actually loaded,
so an unresolvable request fails naming both the offender and the database it
was checked against (§spec:cuda-kernel).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, ClassVar, get_args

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


#: The ASC CDL styles a CDL step may take (§spec:graded-render), by the name a
#: request spells and the OCIO style it selects. ``ASC`` alone: unclamped, a
#: grade hands the render values past its finite range, where the kernel and
#: OCIO part company (§road:unclamped-grade).
GRADE_STYLES = {"ASC": OCIO.CDL_ASC}

#: The ``ExposureContrast`` styles an exposure step may take
#: (§spec:exposed-render), by the name a step spells and the OCIO style it
#: selects. Linear alone: it multiplies scene-linear light by ``2 ** stops``
#: with no curve, which is what exposure means photometrically.
EXPOSURE_STYLES = {"linear": OCIO.EXPOSURE_CONTRAST_LINEAR}


@dataclasses.dataclass(frozen=True)
class ConfigProperty:
    """A property a config may declare dynamic, which the kernel takes as
    arguments (§spec:dynamic-properties).

    ``transform`` carries it, ``dynamic`` names the method asking whether it
    is dynamic there, and ``setter`` the one setting it. ``tag`` is what it
    adds to a kernel's entry point names, and ``uniform`` the start of its
    uniforms' names after the resource prefix, which is how a uniform is
    told to belong to it. ``checks`` are the settings verification holds it
    at beside the config's value, each a value or, where the setting depends
    on the op's style, a function of the style. ``read_back`` says whether
    a setting reaches the kernel only as OCIO lays it out across its
    uniforms, read back off the shader: a grading value is an object, where
    an exposure, contrast or gamma is the one number its uniform carries.
    """

    transform: type
    dynamic: str
    setter: str
    tag: str
    uniform: str
    checks: tuple
    read_back: bool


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


#: The dynamic properties the kernel takes, by OCIO's ``DynamicPropertyType``
#: name. The two curve families are absent: OCIO passes them as arrays, which
#: the kernel refuses (§spec:op-coverage). Each is checked two stops either
#: way, contrast and gamma either side of one, and a grade moving every knob
#: a style reads.
CONFIG_PROPERTIES = {
    "EXPOSURE": ConfigProperty(
        OCIO.ExposureContrastTransform,
        "isExposureDynamic",
        "setExposure",
        tag="exposure",
        uniform="exposure_contrast_exposureVal",
        checks=(2.0, -2.0),
        read_back=False,
    ),
    "CONTRAST": ConfigProperty(
        OCIO.ExposureContrastTransform,
        "isContrastDynamic",
        "setContrast",
        tag="contrast",
        uniform="exposure_contrast_contrastVal",
        checks=(1.25, 0.8),
        read_back=False,
    ),
    "GAMMA": ConfigProperty(
        OCIO.ExposureContrastTransform,
        "isGammaDynamic",
        "setGamma",
        tag="gamma",
        uniform="exposure_contrast_gammaVal",
        checks=(1.2, 0.85),
        read_back=False,
    ),
    "GRADING_PRIMARY": ConfigProperty(
        OCIO.GradingPrimaryTransform,
        "isDynamic",
        "setValue",
        tag="primary",
        uniform="grading_primary_",
        checks=(
            lambda style: _primary(style, contrast=1.1, gamma=0.9, saturation=1.2),
            lambda style: _primary(style, contrast=0.9, gamma=1.15, saturation=0.8),
        ),
        read_back=True,
    ),
    "GRADING_TONE": ConfigProperty(
        OCIO.GradingToneTransform,
        "isDynamic",
        "setValue",
        tag="tone",
        uniform="grading_tone_",
        checks=(
            lambda style: _tone(style, midtones=1.2, contrast=1.1),
            lambda style: _tone(style, midtones=0.85, contrast=0.9),
        ),
        read_back=True,
    ),
}


def dynamic_transform(processor: OCIO.Processor, kind: str) -> OCIO.Transform | None:
    """Returns the op in ``processor`` carrying the dynamic property ``kind``,
    as a transform, or ``None`` where no op carries it dynamic. OCIO keeps one
    of each kind per processor, so the first is the one."""
    return carrier(processor.createGroupTransform(), kind)


def carrier(transforms: Iterable[OCIO.Transform], kind: str) -> OCIO.Transform | None:
    """Returns the first of ``transforms`` carrying ``kind`` dynamic, such as
    the ops of one ``createGroupTransform`` asked for several kinds."""
    recipe = CONFIG_PROPERTIES[kind]
    for transform in transforms:
        if (
            isinstance(transform, recipe.transform)
            and getattr(transform, recipe.dynamic)()
        ):
            return transform
    return None


def enum_member(value: Any, prefix: str) -> str:
    """Returns an OCIO enum member's bare name. ``str`` gives
    ``Class.MEMBER``, and the member repeats its class in the prefix callers
    drop here."""
    return str(value).rsplit(".", 1)[-1].removeprefix(prefix)


def op_name(transform: OCIO.Transform) -> str:
    """Returns one op's bare type name, without whatever distinguishes it."""
    return type(transform).__name__.removesuffix("Transform")


#: Op types whose behaviour is set by an attribute rather than by the type
#: alone, and the reading that names it. ``FixedFunction`` is two unrelated
#: transforms sharing a class — ``REC2100_SURROUND`` and
#: ``ACES_OUTPUT_TRANSFORM_20`` differ by an order of magnitude in cost and in
#: risk — so the class alone cannot say which one a report counts.
DISTINGUISHING: dict[str, Callable[[OCIO.Transform], str]] = {
    "FixedFunction": lambda transform: enum_member(
        transform.getStyle(), "FIXED_FUNCTION_"
    ),
}


def op_label(transform: OCIO.Transform) -> str:
    """Returns how this compiler names one op, everywhere it names one: the
    census's count and the graph's emitter key.

    An op type with a ``DISTINGUISHING`` attribute names it; one without names
    the type alone.
    """
    op = op_name(transform)
    attribute = DISTINGUISHING.get(op)
    return f"{op}[{attribute(transform)}]" if attribute is not None else op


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
        """Returns the OCIO transform for this setting, in ``style``."""
        transform = OCIO.CDLTransform()
        transform.setStyle(GRADE_STYLES[style])
        transform.setSlope(list(self.slope))
        transform.setOffset(list(self.offset))
        transform.setPower(list(self.power))
        transform.setSat(self.saturation)
        return transform


#: The grade a CDL step authors unless it names another.
IDENTITY_GRADE = Grade()


@dataclasses.dataclass(frozen=True)
class Conversion:
    """A chain step converting from one color space to another, as the config
    defines the two."""

    #: A conversion ends in a color space, which has no view.
    view: ClassVar[str | None] = None

    src: str
    dst: str

    def __str__(self) -> str:
        return f"{self.src} -> {self.dst}"

    @property
    def end(self) -> str:
        """Returns the space the step ends in."""
        return self.dst

    def written(self, config: OCIO.Config) -> str:
        """Returns the color space the step writes in ``config``."""
        return self.dst

    def require_end(self, config: OCIO.Config, *, uri: str, where: str) -> None:
        """Raises ``AddressError`` when ``config`` lacks the step's target."""
        _require_colorspace(config, self.dst, uri=uri, role=f"{where}target")

    def transform(self) -> OCIO.ColorSpaceTransform:
        """Returns the step as an OCIO transform, for a config to bind."""
        transform = OCIO.ColorSpaceTransform()
        transform.setSrc(self.src)
        transform.setDst(self.dst)
        return transform


@dataclasses.dataclass(frozen=True)
class DisplayView:
    """A chain step rendering a color space to a display through one of its
    views, as the config defines them."""

    src: str
    display: str
    view: str

    def __str__(self) -> str:
        return f"{self.src} -> {self.display} / {self.view}"

    @property
    def end(self) -> str:
        """Returns the display the step ends on."""
        return self.display

    def written(self, config: OCIO.Config) -> str:
        """Returns the color space the step's view renders into in ``config``."""
        return _view_colorspace(config, self.display, self.view)

    def require_end(self, config: OCIO.Config, *, uri: str, where: str) -> None:
        """Raises ``AddressError`` when ``config`` lacks the display or its
        view. Takes ``where`` as a conversion does, and ignores it because
        the display's message names no step role."""
        _require_display_view(config, self.display, self.view, uri=uri)

    def transform(self) -> OCIO.DisplayViewTransform:
        """Returns the step as an OCIO transform, for a config to bind."""
        transform = OCIO.DisplayViewTransform()
        transform.setSrc(self.src)
        transform.setDisplay(self.display)
        transform.setView(self.view)
        return transform


@dataclasses.dataclass(frozen=True)
class CDL:
    """A live ASC CDL step (§spec:graded-render). ``grade`` is the setting the
    step authors, which the kernel takes as its argument's default."""

    #: The kind of live step this is, as `transpiler.Argument.step` names it.
    kind: ClassVar[str] = "cdl"

    grade: Grade = IDENTITY_GRADE
    style: str = "ASC"

    def __post_init__(self) -> None:
        """Refuses a style the compiler has no path for."""
        if self.style not in GRADE_STYLES:
            raise AddressError(
                f"grade style {self.style!r} has no path in this compiler; "
                f"name one of {', '.join(sorted(GRADE_STYLES))}"
            )

    def __str__(self) -> str:
        return f"CDL {self.style}"

    @property
    def setting(self) -> Grade:
        """Returns the setting the step authors."""
        return self.grade

    def transform(self, grade: Grade | None = None) -> OCIO.CDLTransform:
        """Returns OCIO's CDL at ``grade``, the authored grade when not given."""
        return (self.grade if grade is None else grade).transform(self.style)


@dataclasses.dataclass(frozen=True)
class Exposure:
    """A live exposure step in stops (§spec:exposed-render): OCIO's linear
    ``ExposureContrast`` with its contrast and gamma at their identity.
    ``stops`` is the setting the step authors."""

    #: The kind of live step this is, as `transpiler.Argument.step` names it.
    kind: ClassVar[str] = "exposure"

    #: The one style in `EXPOSURE_STYLES`, so the step reads as a CDL does.
    style: ClassVar[str] = "linear"

    stops: float = 0.0

    def __str__(self) -> str:
        return f"exposure {self.style}"

    @property
    def setting(self) -> float:
        """Returns the setting the step authors."""
        return self.stops

    def transform(self, stops: float | None = None) -> OCIO.ExposureContrastTransform:
        """Returns OCIO's linear ``ExposureContrast`` at ``stops``, the authored
        stops when not given."""
        transform = OCIO.ExposureContrastTransform()
        transform.setStyle(EXPOSURE_STYLES[self.style])
        transform.setExposure(self.stops if stops is None else stops)
        return transform


#: A step the config defines, which OCIO optimizes within its segment.
Definition = Conversion | DisplayView

#: A grading step, which the kernel holds apart from OCIO's optimizer and
#: takes as a launch argument (§spec:dynamic-properties).
LiveStep = CDL | Exposure

#: Any step a chain carries.
Step = Definition | LiveStep

#: The step types a chain holds apart as live.
LIVE_STEPS: tuple[type[LiveStep], ...] = get_args(LiveStep)


@dataclasses.dataclass(frozen=True)
class Chain:
    """An ordered chain of steps, compiled into one kernel (§spec:chain).

    Refuses a chain with no conversion or view, which places it in no color
    space. Whether the steps meet in one space is a question for the config,
    which knows aliases and roles, so `resolve_chain` answers it.
    """

    steps: tuple[Step, ...]

    def __post_init__(self) -> None:
        """Holds the steps as a tuple, and refuses a chain in no space."""
        object.__setattr__(self, "steps", tuple(self.steps))
        if not self.definitions:
            raise AddressError(
                "a chain needs a conversion or a view to place it in a color space"
            )

    @property
    def definitions(self) -> tuple[Definition, ...]:
        """Returns the conversions and views, in order."""
        return tuple(s for s in self.steps if not isinstance(s, LIVE_STEPS))

    @property
    def live(self) -> tuple[LiveStep, ...]:
        """Returns the grading steps, in the order the kernel takes them."""
        return tuple(s for s in self.steps if isinstance(s, LIVE_STEPS))

    @property
    def source(self) -> str:
        """Returns the space the chain starts in: its first space."""
        return self.definitions[0].src

    @property
    def target(self) -> str:
        """Returns the space or display the chain ends in."""
        return self.definitions[-1].end

    @property
    def view(self) -> str | None:
        """Returns the view the chain ends with, ``None`` when it ends in a
        color space."""
        return self.definitions[-1].view


@dataclasses.dataclass(frozen=True)
class Resolved:
    """A chain bound to the config that defines its steps.

    Built by `resolve_chain`, which checks every name and where the steps
    meet, so a `Resolved` holds a chain the config can serve.

    ``optimization`` is the level its processors are built at. Only a test
    reading an op list as the config declares it lowers it from
    `OPTIMIZATION_FLAGS`.
    """

    chain: Chain
    config: OCIO.Config
    config_uri: str
    optimization: OCIO.OptimizationFlags = OPTIMIZATION_FLAGS

    @property
    def config_name(self) -> str:
        """Returns the name the loaded config declares."""
        return self.config.getName()

    @property
    def source(self) -> str:
        """Returns the space the chain starts in."""
        return self.chain.source

    @property
    def target(self) -> str:
        """Returns the space or display the chain ends in."""
        return self.chain.target

    @property
    def view(self) -> str | None:
        """Returns the view rendered on ``target``, ``None`` for a space."""
        return self.chain.view

    @property
    def target_encoding(self) -> str:
        """Returns the target's OCIO ``encoding``, ``""`` when the config
        declares none."""
        return _encoding(self.config, self.chain.definitions[-1].written(self.config))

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
        return {
            f"{METADATA_PREFIX}version": __version__,
            f"{METADATA_PREFIX}ocio.version": OCIO.GetVersion(),
            f"{METADATA_PREFIX}config.name": self.config_name,
            f"{METADATA_PREFIX}config.uri": self.config_uri,
            f"{METADATA_PREFIX}endpoints": self.endpoints,
            TARGET_ENCODING_KEY: self.target_encoding,
        }

    @functools.cached_property
    def processor(self) -> OCIO.Processor:
        """Returns OCIO's processor for the whole chain, each live step at the
        setting it authors."""
        return self._at_settings(None)

    def reference(
        self,
        settings: Sequence[Any] | None = None,
        properties: Mapping[str, Any] | None = None,
    ) -> OCIO.Processor:
        """Returns OCIO's processor for the whole chain as one group transform,
        each live step at its entry of ``settings``, in chain order, or at the
        setting it authors when ``settings`` is ``None`` (§spec:chain).

        ``properties`` sets each dynamic property it names, by
        `CONFIG_PROPERTIES` kind, on the op carrying it; a kind no op carries
        dynamic changes nothing, and one left out stays at the config's value.

        The whole chain rather than its segments, so OCIO optimizes across
        every step, and a mistake in where the kernel cuts it is a difference
        verification sees. Raises ``ValueError`` when ``settings`` does not
        hold one setting per live step.
        """
        # The group is a copy of the processor's ops, so setting a property
        # on it leaves the cached processor as the config authors it.
        processor = self.processor if settings is None else self._at_settings(settings)
        if not properties:
            return processor
        group = processor.createGroupTransform()
        for kind, value in properties.items():
            transform = carrier(group, kind)
            if transform is not None:
                getattr(transform, CONFIG_PROPERTIES[kind].setter)(value)
        return _processor(
            self._uncached, [group], uri=self.config_uri, flags=self.optimization
        )

    @functools.cached_property
    def _uncached(self) -> OCIO.Config:
        """Returns an empty config that caches no processor, which `reference`
        builds a processor with a property set in. OCIO's processor cache
        keys a dynamic op without its value, so a caching config would answer
        with the processor at the config's value."""
        uncached = OCIO.Config.CreateRaw()
        uncached.setProcessorCacheFlags(OCIO.PROCESSOR_CACHE_OFF)
        return uncached

    def _at_settings(self, settings: Sequence[Any] | None) -> OCIO.Processor:
        """Returns `reference`'s processor before any property is set."""
        live = self.chain.live
        if settings is None:
            settings = [step.setting for step in live]
        if len(settings) != len(live):
            raise ValueError(
                f"{self.endpoints!r} has {len(live)} live steps, "
                f"given {len(settings)} settings"
            )
        given = iter(settings)
        transforms = [
            step.transform(next(given))
            if isinstance(step, LIVE_STEPS)
            else step.transform()
            for step in self.chain.steps
        ]
        return _processor(
            self.config, transforms, uri=self.config_uri, flags=self.optimization
        )

    def _run(self, transforms: list[OCIO.Transform]) -> OCIO.Processor:
        """Returns the processor for one run of definitions."""
        return _processor(
            self.config, transforms, uri=self.config_uri, flags=self.optimization
        )

    def segments(self) -> tuple[OCIO.Processor | LiveStep, ...]:
        """Returns the chain cut at each live step: OCIO's processor for each
        run of definitions between them, and the live steps themselves, in
        chain order (§spec:chain). OCIO optimizes within a segment and never
        across a live step."""
        return tuple(segment for _, segment in self._segments)

    def segment_starts(self) -> tuple[int, ...]:
        """Returns the index in the chain's steps of each segment's first
        step, in `segments`' order."""
        return tuple(start for start, _ in self._segments)

    @functools.cached_property
    def _segments(self) -> tuple[tuple[int, OCIO.Processor | LiveStep], ...]:
        """Returns `segments`' answer, each beside its first step's index,
        built once per chain."""
        if not self.chain.live:
            # One run covering the whole chain is the processor already built.
            return ((0, self.processor),)
        segments: list[tuple[int, OCIO.Processor | LiveStep]] = []
        run: list[OCIO.Transform] = []
        for position, step in enumerate(self.chain.steps):
            if isinstance(step, LIVE_STEPS):
                if run:
                    segments.append((position - len(run), self._run(run)))
                    run = []
                segments.append((position, step))
            else:
                run.append(step.transform())
        if run:
            segments.append((len(self.chain.steps) - len(run), self._run(run)))
        return tuple(segments)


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


def resolve_chain(config: OCIO.Config, chain: Chain, *, uri: str) -> Resolved:
    """Binds ``chain`` to ``config``, or refuses naming what the config lacks.

    Each conversion and view starts in the space the chain is in where it
    stands, compared by the config's canonical names so an alias or a role
    meets the space it names; one that starts elsewhere is refused naming
    both (§spec:chain).
    """
    here: str | None = None
    written = ""
    for number, step in enumerate(chain.steps, start=1):
        if isinstance(step, LIVE_STEPS):
            continue
        where = f"step {number}'s " if len(chain.steps) > 1 else ""
        _require_colorspace(config, step.src, uri=uri, role=f"{where}source")
        if here is not None and config.getCanonicalName(step.src) != here:
            raise AddressError(
                f"step {number} ({step}) starts in {step.src!r}, but the chain is "
                f"in {written!r} there; start it in {written!r}"
            )
        step.require_end(config, uri=uri, where=where)
        written = step.written(config)
        here = config.getCanonicalName(written) or written
    resolved = Resolved(chain=chain, config=config, config_uri=uri)
    # Built here, so a config naming a LUT it cannot read refuses at resolve
    # time, the way a missing name does.
    _ = resolved.processor
    return resolved


def resolve_colorspaces(
    config: OCIO.Config, src: str, dst: str, *, uri: str
) -> Resolved:
    """Resolve a source and target color space: a one-step chain.

    Both names may be color spaces, aliases, or roles, and may name the same
    space.
    """
    return resolve_chain(config, Chain((Conversion(src, dst),)), uri=uri)


def resolve_display_view(
    config: OCIO.Config,
    display: str,
    view: str,
    *,
    src: str | None = None,
    uri: str,
) -> Resolved:
    """Resolve a display and view: a one-step chain. ``src`` defaults to the
    config's reference space."""
    src = src if src is not None else reference_space(config)
    return resolve_chain(config, Chain((DisplayView(src, display, view),)), uri=uri)


def _require_display_view(
    config: OCIO.Config, display: str, view: str, *, uri: str
) -> None:
    """Reject a display, or a view of it, the loaded config does not carry."""
    if display not in set(config.getDisplays()):
        raise AddressError(f"display {display!r} is not in {_label(config, uri)}")
    views = list(config.getViews(display))
    if view not in views:
        raise AddressError(
            f"{view!r} is not a view of display {display!r} in "
            f"{_label(config, uri)}; views are {', '.join(repr(v) for v in views)}"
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

    for space in config.getColorSpaces():
        name = space.getName()
        if name == reference:
            continue
        yield f"{name} -> ref", resolve_colorspaces(config, name, reference, uri=uri)
        yield f"ref -> {name}", resolve_colorspaces(config, reference, name, uri=uri)

    for display in config.getDisplays():
        for view in config.getViews(display):
            yield (
                f"view {display}/{view}",
                resolve_display_view(config, display, view, src=reference, uri=uri),
            )


def enumerate_transforms(
    config: OCIO.Config, reference: str | None = None, *, uri: str = ""
) -> Iterator[tuple[str, OCIO.Processor]]:
    """Yields the processor of each of `enumerate_requests`' transforms, under
    the same label."""
    for label, resolved in enumerate_requests(config, reference, uri=uri):
        yield label, resolved.processor


def _processor(
    config: OCIO.Config,
    transforms: Sequence[OCIO.Transform],
    *,
    uri: str,
    flags: OCIO.OptimizationFlags = OPTIMIZATION_FLAGS,
) -> OCIO.Processor:
    """Build the processor for ``transforms`` in order, reporting OCIO's own
    refusal as an ``AddressError``.

    Optimized at ``flags``, `OPTIMIZATION_FLAGS` by default, before it
    leaves, so every caller — the compiler, the census, the oracle — walks
    the op list OCIO's own renderer runs rather than the one the config
    declares. One transform is handed over bare, and several as one group,
    so OCIO optimizes across them.

    A config parses long before its `FileTransform` references resolve, so a
    config naming a LUT that is missing or unreadable fails here rather than
    at load. That is still a request the loaded config cannot serve, so the
    caller sees the one error type it already handles.
    """
    if len(transforms) == 1:
        (transform,) = transforms
    else:
        transform = OCIO.GroupTransform()
        for each in transforms:
            transform.appendTransform(each)
    try:
        return config.getProcessor(transform).getOptimizedProcessor(flags)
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
