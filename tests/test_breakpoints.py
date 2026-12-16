"""Where each op switches branches, which the oracle's lattice straddles
(§spec:verification).

A breakpoint is stated in the op's input domain. Where a test can hold one
against OCIO's own CPU processor, it does: the op is run at the breakpoint,
and the answer is the value the other side of the branch meets.
"""

import math

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import breakpoints
from ocio_codegen.oracle import lattice
from ocio_codegen.transpiler import CHANNELS


def run(transform, value):
    """OCIO's CPU answer for one transform at a neutral pixel."""
    config = OCIO.Config.CreateRaw()
    pixel = np.full((1, CHANNELS), value, dtype=np.float32)
    config.getProcessor(transform).getDefaultCPUProcessor().applyRGB(pixel)
    return pixel[0]


def inverse(transform):
    """``transform``, run backwards."""
    transform.setDirection(OCIO.TRANSFORM_DIR_INVERSE)
    return transform


def lattice_values(processor):
    """The lattice's base vector, as it reaches the first channel."""
    return lattice(processor)[0, 0, 0, :]


class TestMatrix:
    def test_declares_none(self):
        assert breakpoints.breakpoints(OCIO.MatrixTransform()) == []

    def test_leaves_the_lattice_alone(self, config):
        processor = config.getProcessor("ACEScg", "ACES2065-1")
        assert lattice_values(processor).size == lattice_values(None).size


def test_an_op_with_no_entry_declares_none():
    """A style of a class the table does carry: it keys on ``op_label``, so
    ``FixedFunction`` being present for one style says nothing of another."""
    transform = OCIO.FixedFunctionTransform(OCIO.FIXED_FUNCTION_ACES_RED_MOD_03)
    assert breakpoints.breakpoints(transform) == []


def range_transform(min_in, max_in, min_out, max_out):
    """A bare ``RangeTransform``. OCIO reports an unset bound as NaN, which
    is how a half-open clamp arrives."""
    transform = OCIO.RangeTransform()
    transform.setMinInValue(min_in)
    transform.setMaxInValue(max_in)
    transform.setMinOutValue(min_out)
    transform.setMaxOutValue(max_out)
    return transform


SCALING = (-0.36, 1.5, 0.0, 1.0)


class TestRange:
    def test_the_breakpoints_are_the_clamp_bounds(self):
        assert breakpoints.breakpoints(range_transform(*SCALING)) == [-0.36, 1.5]
        assert breakpoints.breakpoints(inverse(range_transform(*SCALING))) == [
            0.0,
            1.0,
        ]

    def test_an_unset_bound_declares_none(self):
        transform = range_transform(0.0, math.nan, 0.0, math.nan)
        assert breakpoints.breakpoints(transform) == [0.0]

    def test_an_inverse_reads_its_bounds_off_the_output_pair(self):
        """An inverse maps the output interval back onto the input one, so
        its clamp sits at the output bounds, and an unset one still declares
        none."""
        transform = inverse(range_transform(0.0, math.nan, 0.25, math.nan))
        assert breakpoints.breakpoints(transform) == [0.25]

    def test_the_clamp_engages_at_the_bounds(self):
        transform = range_transform(*SCALING)
        low, high = breakpoints.breakpoints(transform)
        assert run(transform, low - 0.05)[0] == pytest.approx(0.0, abs=1e-6)
        assert run(transform, low + 0.05)[0] > 0.0
        assert run(transform, high + 0.05)[0] == pytest.approx(1.0, abs=1e-6)
        assert run(transform, high - 0.05)[0] < 1.0

    def test_the_lattice_widens_at_the_bounds(self, config):
        values = lattice_values(config.getProcessor(range_transform(*SCALING)))
        assert (values == np.float32(-0.36)).any()
        assert (values == np.float32(1.5)).any()


def exponent_transform(value, style):
    transform = OCIO.ExponentTransform()
    transform.setValue([value] * 3 + [1.0])
    transform.setNegativeStyle(style)
    return transform


@pytest.mark.parametrize(
    "style", (OCIO.NEGATIVE_MIRROR, OCIO.NEGATIVE_PASS_THRU, OCIO.NEGATIVE_CLAMP)
)
@pytest.mark.parametrize("backwards", (False, True))
def test_an_exponent_switches_its_sign_handling_at_zero(style, backwards):
    transform = exponent_transform(2.4, style)
    if backwards:
        inverse(transform)
    assert breakpoints.breakpoints(transform) == [0.0]


#: The sRGB monitor curve: gamma and offset.
SRGB = (2.4, 0.055)


def moncurve_transform(gamma, offset, style=OCIO.NEGATIVE_MIRROR):
    transform = OCIO.ExponentWithLinearTransform()
    transform.setGamma([gamma] * 3 + [1.0])
    transform.setOffset([offset] * 3 + [0.0])
    transform.setNegativeStyle(style)
    return transform


class TestExponentWithLinear:
    @pytest.mark.parametrize("style", (OCIO.NEGATIVE_MIRROR, OCIO.NEGATIVE_LINEAR))
    def test_forward_declares_zero_and_the_input_break(self, style):
        """The break sits at ``offset / (gamma - 1)`` on the input side."""
        points = breakpoints.breakpoints(moncurve_transform(*SRGB, style))
        assert points[0] == 0.0
        assert points[1:] == pytest.approx([0.03928571] * CHANNELS, rel=1e-6)

    def test_inverse_declares_zero_and_the_output_break(self):
        """An inverse op's break lies in the other domain, where OCIO's
        forward curve lands the input break."""
        forward = moncurve_transform(*SRGB)
        (x_break,) = set(breakpoints.breakpoints(forward)[1:])
        points = breakpoints.breakpoints(inverse(moncurve_transform(*SRGB)))
        assert points[0] == 0.0
        assert points[1:] == pytest.approx([run(forward, x_break)[0]] * 3, rel=1e-5)
        assert points[1] != pytest.approx(x_break)

    def test_a_channel_with_no_offset_declares_no_break(self):
        """A zero offset leaves the curve a plain power, with no linear
        segment to meet."""
        assert breakpoints.breakpoints(moncurve_transform(2.4, 0.0)) == [0.0]


def log_transform(base):
    transform = OCIO.LogTransform()
    transform.setBase(base)
    return transform


class TestLog:
    def test_forward_declares_zero(self):
        assert breakpoints.breakpoints(log_transform(10.0)) == [0.0]

    def test_inverse_declares_none(self):
        """``base ** x`` is one expression over the whole line."""
        assert breakpoints.breakpoints(inverse(log_transform(10.0))) == []


#: A curve whose linear slope the config leaves unset, and one it declares.
DERIVED = "Log3G10 REDWideGamutRGB"
DECLARED = "S-Log3 S-Gamut3"
REFERENCE = "ACES2065-1"


class TestLogCamera:
    @pytest.mark.parametrize("space", (DERIVED, DECLARED))
    def test_forward_declares_the_linear_side_break(self, space, op_in):
        transform = op_in("LogCamera", REFERENCE, space)
        expected = [float(v) for v in transform.getLinSideBreakValue()][:CHANNELS]
        assert breakpoints.breakpoints(transform) == expected

    @pytest.mark.parametrize("space", (DERIVED, DECLARED))
    def test_inverse_declares_where_the_curve_lands_the_break(self, space, op_in):
        """An inverse op's break lies in the encoded domain: OCIO's forward
        curve evaluated at the linear side's break."""
        transform = op_in("LogCamera", space, REFERENCE)
        forward = op_in("LogCamera", REFERENCE, space)
        (lin_break,) = set(breakpoints.breakpoints(forward))
        points = breakpoints.breakpoints(transform)
        assert points == pytest.approx([run(forward, lin_break)[0]] * 3, rel=1e-5)
        assert points[0] != pytest.approx(lin_break)


def synthetic_lut(length=17, **kwargs):
    """An identity ``Lut1DTransform``."""
    lut = OCIO.Lut1DTransform(length=length, **kwargs)
    for i in range(length):
        lut.setValue(i, *[i / (length - 1)] * 3)
    return lut


#: Where a half-domain index switches branches: the sign, and the join of the
#: denormal and the normal readings.
HALF_BRANCHES = [0.0, 2.0**-14, -(2.0**-14)]


class TestLut1D:
    def test_a_uniform_table_declares_its_domain_edges(self):
        assert breakpoints.breakpoints(synthetic_lut()) == [0.0, 1.0]

    def test_a_half_domain_table_declares_its_index_branches(self):
        lut = synthetic_lut(65536, inputHalfDomain=True)
        assert breakpoints.breakpoints(lut) == HALF_BRANCHES

    def test_an_inverse_table_declares_the_half_index_branches(self):
        """OCIO renders an inverse table as a forward one on the half domain
        at the oracle's optimization flags, whatever domain it was written
        over."""
        assert breakpoints.breakpoints(inverse(synthetic_lut())) == HALF_BRANCHES

    def test_the_lattice_widens_at_a_uniform_tables_edges(self, config):
        values = lattice_values(config.getProcessor(synthetic_lut()))
        for edge in (0.0, 1.0):
            assert (values < np.float32(edge)).any()
            assert (values > np.float32(edge)).any()
            assert (values == np.float32(edge)).any()


#: OCIO's luminance floor on the forward surround op.
REC2100_MIN_LUM = 1e-4


@pytest.mark.parametrize("backwards", (False, True))
def test_a_surround_declares_zero_and_its_floor(backwards):
    """Stated on the diagonal: the three weights sum to one, so a grey pixel's
    luminance is its own value. The inverse floors at the forward floor's
    image."""
    transform = OCIO.FixedFunctionTransform(
        OCIO.FIXED_FUNCTION_REC2100_SURROUND, params=[1.2]
    )
    if backwards:
        inverse(transform)
    floor = REC2100_MIN_LUM**1.2 if backwards else REC2100_MIN_LUM
    assert breakpoints.breakpoints(transform) == pytest.approx([0.0, floor, -floor])


REC709_SDR = (100.0, 0.64, 0.33, 0.3, 0.6, 0.15, 0.06, 0.3127, 0.329)
P3_HDR = (1000.0, 0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329)


def fixed_function(style, params):
    return OCIO.FixedFunctionTransform(style, params=list(params))


class TestAces2:
    def test_the_output_transform_declares_black_and_the_peak(self):
        """Stated on the diagonal, where 1.0 is 100 nits."""
        style = OCIO.FIXED_FUNCTION_ACES_OUTPUT_TRANSFORM_20
        assert breakpoints.breakpoints(
            fixed_function(style, REC709_SDR)
        ) == pytest.approx([0.0, 1.0])
        assert breakpoints.breakpoints(fixed_function(style, P3_HDR)) == pytest.approx(
            [0.0, 10.0]
        )

    def test_the_jmh_conversion_declares_black(self):
        style = OCIO.FIXED_FUNCTION_ACES_RGB_TO_JMH_20
        ap0 = (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767)
        assert breakpoints.breakpoints(fixed_function(style, ap0)) == [0.0]

    @pytest.mark.parametrize(
        ("params", "limit"),
        # The limiting lightness OCIO 2.5's shader inlines for each peak,
        # stated so that a misread literal has nothing to agree with.
        ((REC709_SDR, 100.0), (P3_HDR, 283.249878)),
    )
    def test_the_gamut_compressor_declares_black_and_its_limit(self, params, limit):
        style = OCIO.FIXED_FUNCTION_ACES_GAMUT_COMPRESS_20
        assert breakpoints.breakpoints(fixed_function(style, params)) == pytest.approx(
            [0.0, limit], rel=1e-6
        )


@pytest.mark.parametrize(
    ("style", "expected"),
    (
        (OCIO.EXPOSURE_CONTRAST_LINEAR, [0.0]),
        (OCIO.EXPOSURE_CONTRAST_VIDEO, [0.0]),
        (OCIO.EXPOSURE_CONTRAST_LOGARITHMIC, []),
    ),
)
@pytest.mark.parametrize("backwards", (False, True))
def test_exposure_contrast_declares_where_its_pivot_floor_engages(
    style, expected, backwards
):
    transform = OCIO.ExposureContrastTransform()
    transform.setStyle(style)
    transform.setExposure(0.4)
    transform.setContrast(1.3)
    if backwards:
        inverse(transform)
    assert breakpoints.breakpoints(transform) == expected


def cdl(style, slope=(1.1, 0.95, 0.8), offset=(0.02, 0.0, -0.03)):
    transform = OCIO.CDLTransform()
    transform.setStyle(style)
    transform.setSlope(list(slope))
    transform.setOffset(list(offset))
    transform.setPower([1.2, 1.0, 0.85])
    transform.setSat(1.25)
    return transform


#: Where the graded value crosses 0 and 1 for the grade above, stated rather
#: than re-derived, so a sign error in the formula has nothing to agree with.
SIGN_BRANCH = [-0.0181818, 0.0, 0.0375]
UNIT_CLAMP = [0.8909091, 1.0526316, 1.2875]


class TestCDL:
    def test_the_clamping_style_reads_the_unit_interval_back_through_the_grade(
        self,
    ):
        assert breakpoints.breakpoints(cdl(OCIO.CDL_ASC)) == pytest.approx(
            sorted(SIGN_BRANCH + UNIT_CLAMP), abs=1e-6
        )

    def test_the_clamping_inverse_declares_the_unit_interval(self):
        assert breakpoints.breakpoints(inverse(cdl(OCIO.CDL_ASC))) == [0.0, 1.0]

    def test_the_unclamped_style_declares_its_sign_branch(self):
        assert breakpoints.breakpoints(cdl(OCIO.CDL_NO_CLAMP)) == pytest.approx(
            SIGN_BRANCH, abs=1e-6
        )

    def test_the_unclamped_inverse_states_its_branch_on_the_diagonal(self):
        assert breakpoints.breakpoints(inverse(cdl(OCIO.CDL_NO_CLAMP))) == [0.0]

    def test_a_collapsed_channel_places_nothing(self):
        """A slope of zero puts the branch at infinity, which the lattice
        cannot straddle, while the channels beside it still place theirs."""
        transform = cdl(
            OCIO.CDL_NO_CLAMP, slope=(0.0, 1.0, 2.0), offset=(0.5, 0.25, -0.5)
        )
        assert breakpoints.breakpoints(transform) == pytest.approx([-0.25, 0.25])


def test_a_shader_with_no_lightness_limit_is_an_error():
    """The limit is read off OCIO's shader, so a shader that no longer
    states it fails loudly rather than placing no breakpoint."""
    with pytest.raises(RuntimeError, match="limit"):
        breakpoints._inlined_limit("vec3 ocio_gamut_compress0(vec3 JMh) {}")


def test_the_compressor_limit_reads_a_suffixed_literal():
    """A shading language that spells its float literals with a suffix still
    states the same limit."""
    assert breakpoints._inlined_limit("if (J <= 0.0 || J > 283.249878f)") == 283.249878
