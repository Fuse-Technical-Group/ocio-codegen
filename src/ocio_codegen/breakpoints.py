"""Where each op switches branches (§spec:verification).

The oracle's lattice asks every op in a processor for the input values at
which it switches branches, and samples either side of each, because a
breakpoint read onto the wrong side of a comparison is the misreading
verification exists to catch. Every value is read off the op's own
parameters, as OCIO reports them, so this module holds no opinion the config
does not already state (§spec:non-goals).

An op with no entry here evaluates one expression everywhere, or branches
somewhere no input value places, and widens the lattice by nothing.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from typing import Any

import PyOpenColorIO as OCIO

from ocio_codegen.ops import enum_member, op_label
from ocio_codegen.transpiler import CHANNELS, LANGUAGE

__all__ = ["BREAKPOINTS", "breakpoints"]

#: The domain a uniform ``Lut1D`` spans and clamps outside.
LUT1D_DOMAIN = (0.0, 1.0)

#: The smallest normal half, ``2**-14``, where a half-domain table's index
#: joins its denormal reading to its normal one.
HALF_NORMAL_MIN = 2.0**-14

#: The luminance OCIO floors the forward ``REC2100_SURROUND`` op at.
REC2100_MIN_LUM = 1e-4

#: What a value of 1.0 means in nits to the ACES 2.0 ops.
ACES_REFERENCE_LUMINANCE = 100.0

#: The early return of OCIO's gamut-compressor shader: a lightness above the
#: limit passes uncompressed, and OCIO inlines the limit as a literal.
_LIMIT_TEST = re.compile(r"\|\| J > ([-+0-9.eE]+)[fF]?\)")

#: The styles named below, as their enums spell them without the prefix.
EC_LOGARITHMIC = "LOGARITHMIC"
CDL_ASC = "ASC"

#: The interval a clamping CDL holds its graded value in, and the value an
#: unclamped one switches its power's sign handling at.
CDL_CLAMP = (0.0, 1.0)
CDL_SIGN_BRANCH = 0.0


def _is_inverse(transform: Any) -> bool:
    """Returns whether OCIO hands this op over to be run backwards."""
    return str(transform.getDirection()).endswith("INVERSE")


def _channels(values: Any) -> list[float]:
    """Returns the first three of an OCIO per-channel parameter: OCIO reports
    four, and alpha bypasses the kernel (§spec:execution-model)."""
    return [float(value) for value in values][:CHANNELS]


def _range_bounds(transform: Any) -> tuple[float, float, float, float]:
    """Returns ``(min_in, max_in, min_out, max_out)``, with the direction
    applied: an inverse ``Range`` maps its output interval back onto its
    input one, so the two pairs swap. A bound the config left unset is NaN.
    """
    bounds = (
        float(transform.getMinInValue()),
        float(transform.getMaxInValue()),
        float(transform.getMinOutValue()),
        float(transform.getMaxOutValue()),
    )
    if _is_inverse(transform):
        return bounds[2], bounds[3], bounds[0], bounds[1]
    return bounds


def _range(transform: Any) -> list[float]:
    """Returns the clamp bounds, in the input domain."""
    min_in, max_in, _, _ = _range_bounds(transform)
    return [value for value in (min_in, max_in) if not math.isnan(value)]


def _zero(transform: Any) -> list[float]:
    """Returns zero, where an exponent's negative-value handling switches."""
    return [0.0]


def _exponent_with_linear(transform: Any) -> list[float]:
    """Returns zero, plus each channel's break, which lies in the encoded
    domain when the op arrives inverse and in the linear one when it does not.

    Above the break the curve is ``((x + offset) / (1 + offset)) ** gamma``,
    which meets its linear segment at ``offset / (gamma - 1)``. A zero offset
    leaves a plain power with no break to place.
    """
    inverse = _is_inverse(transform)
    points = [0.0]
    for gamma, offset in zip(
        _channels(transform.getGamma()), _channels(transform.getOffset()), strict=True
    ):
        if offset == 0.0:
            continue
        x_break = offset / (gamma - 1.0)
        y_break = ((x_break + offset) / (1.0 + offset)) ** gamma
        points.append(y_break if inverse else x_break)
    return points


def _log(transform: Any) -> list[float]:
    """Returns zero, where the forward clamp engages. The inverse evaluates
    one expression over the whole line."""
    return [] if _is_inverse(transform) else [0.0]


def _log_camera(transform: Any) -> list[float]:
    """Returns each channel's break: the linear side's, or where the log
    curve lands it when the op arrives inverse."""
    lin_break = _channels(transform.getLinSideBreakValue())
    if not _is_inverse(transform):
        return lin_break
    ln_base = math.log(float(transform.getBase()))
    return [
        slope * math.log(lin_slope * at + lin_offset) / ln_base + offset
        for slope, offset, lin_slope, lin_offset, at in zip(
            _channels(transform.getLogSideSlopeValue()),
            _channels(transform.getLogSideOffsetValue()),
            _channels(transform.getLinSideSlopeValue()),
            _channels(transform.getLinSideOffsetValue()),
            lin_break,
            strict=True,
        )
    ]


def _lut1d(transform: Any) -> list[float]:
    """Returns where the table's index switches branches.

    A uniform table's are its domain edges, where the clamp engages. A half
    domain spans the float16 line and branches at zero, where the sign
    switches, and at ``±2**-14``, where the denormal reading joins the normal
    one. An inverse table is read through the half index whatever domain it
    was written over, because `addressing.OPTIMIZATION_FLAGS` keeps
    ``OPTIMIZATION_LUT_INV_FAST``, which renders it as a forward table on the
    half domain. The slot boundaries are not branches: the interpolation is
    continuous across each.
    """
    if transform.getInputHalfDomain() or _is_inverse(transform):
        return [0.0, HALF_NORMAL_MIN, -HALF_NORMAL_MIN]
    return list(LUT1D_DOMAIN)


def _rec2100_surround(transform: Any) -> list[float]:
    """Returns zero, where the fold onto ``|Y|`` switches, and the luminance
    floor either side of it, stated on the diagonal: the luminance weights sum
    to one, so a neutral pixel's luminance is its own value. The inverse
    floors at the forward floor's image, ``1e-4 ** gamma``."""
    gamma = float(transform.getParams()[0])
    floor = REC2100_MIN_LUM**gamma if _is_inverse(transform) else REC2100_MIN_LUM
    return [0.0, floor, -floor]


def _aces_output_transform(transform: Any) -> list[float]:
    """Returns black and the peak, stated on the diagonal.

    The op branches in lightness: at a non-positive achromatic response, and
    above the lightness the tone scale tops out at. A neutral pixel crosses
    the first at black and reaches the second at ``peak / 100``.
    """
    return [0.0, float(transform.getParams()[0]) / ACES_REFERENCE_LUMINANCE]


def _aces_gamut_compress(transform: Any) -> list[float]:
    """Returns black and the limiting lightness, where the compressor stops
    compressing; its input is lightness, so both are input values.

    The limit follows from the peak through the appearance model, whose
    constants OCIO holds privately. OCIO's shader for the op states the
    limit it computed, so the reading comes from there.
    """
    desc = OCIO.GpuShaderDesc.CreateShaderDesc(language=LANGUAGE)
    processor = OCIO.Config.CreateRaw().getProcessor(transform)
    processor.getDefaultGPUProcessor().extractGpuShaderInfo(desc)
    return [0.0, _inlined_limit(desc.getShaderText())]


def _inlined_limit(text: str) -> float:
    """Returns the limiting lightness a gamut-compressor shader compares
    against. Raises ``RuntimeError`` when ``text`` holds no such comparison,
    which means OCIO changed the shader it writes for the op."""
    match = _LIMIT_TEST.search(text)
    if match is None:
        raise RuntimeError(
            "OCIO's ACES 2.0 gamut compressor shader states no lightness limit"
        )
    return float(match.group(1))


def _exposure_contrast(transform: Any) -> list[float]:
    """Returns zero, where the pivoted power floors its base. The ``log``
    style is an affine over the whole line. The breakpoint stays put as the
    exposure moves, because the gain multiplies the value the floor holds."""
    style = enum_member(transform.getStyle(), "EXPOSURE_CONTRAST_")
    return [] if style == EC_LOGARITHMIC else [0.0]


def _cdl(transform: Any) -> list[float]:
    """Returns where the CDL branches.

    Forward, ``ASC`` clamps the graded value to the unit interval and
    ``NO_CLAMP`` switches its power's sign handling at zero, so the branches
    are those bounds read back through each channel's slope and offset.
    Inverse, ``ASC``'s first clamp is on the input itself, and ``NO_CLAMP``'s
    sign branch sits behind the saturation, which crosses channels, so it is
    stated on the diagonal, where the saturation is the identity. A collapsed
    channel, a slope of zero, places its bound at infinity and offers nothing.
    """
    clamps = enum_member(transform.getStyle(), "CDL_") == CDL_ASC
    if _is_inverse(transform):
        return list(CDL_CLAMP) if clamps else [CDL_SIGN_BRANCH]
    graded = [
        (bound - offset) / slope
        for bound in (CDL_CLAMP if clamps else (CDL_SIGN_BRANCH,))
        for slope, offset in zip(
            _channels(transform.getSlope()),
            _channels(transform.getOffset()),
            strict=True,
        )
        if slope
    ]
    return sorted(value for value in graded if math.isfinite(value))


#: Op label, as `ops.op_label` names it, to the reading of its breakpoints.
BREAKPOINTS: dict[str, Callable[[Any], list[float]]] = {
    "Range": _range,
    "Exponent": _zero,
    "ExponentWithLinear": _exponent_with_linear,
    "Log": _log,
    "LogCamera": _log_camera,
    "Lut1D": _lut1d,
    "FixedFunction[REC2100_SURROUND]": _rec2100_surround,
    "FixedFunction[ACES_OUTPUT_TRANSFORM_20]": _aces_output_transform,
    "FixedFunction[ACES_RGB_TO_JMH_20]": _zero,
    "FixedFunction[ACES_GAMUT_COMPRESS_20]": _aces_gamut_compress,
    "ExposureContrast": _exposure_contrast,
    "CDL": _cdl,
}


def breakpoints(transform: Any) -> list[float]:
    """Returns where ``transform`` switches branches, or nothing for an op
    `BREAKPOINTS` has no entry for."""
    reading = BREAKPOINTS.get(op_label(transform))
    return reading(transform) if reading is not None else []
