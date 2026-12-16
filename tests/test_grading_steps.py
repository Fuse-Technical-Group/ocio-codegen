"""GradingPrimary and GradingTone as chain steps (§spec:dynamic-properties,
§spec:chain).

A grading step is OCIO's own op, made dynamic and cut out as a segment of its
own, so OCIO's shader passes its properties as uniforms and the kernel takes
each as a launch argument at the value the step authors. The two curve
families pass arrays, which the kernel refuses naming the uniform. Each kernel
is held against OCIO's processor for the whole chain, with the property at the
step's value and at settings moving every knob the style reads.
"""

import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import (
    CDL,
    AddressError,
    Conversion,
    DisplayView,
    Exposure,
    HueCurve,
    Primary,
    RGBCurve,
    Tone,
    compile_chain,
    cuda,
    transpiler,
)
from ocio_codegen.addressing import (
    DYNAMIC_PROPERTIES,
    GRADING_STYLES,
    Chain,
    resolve_chain,
)
from ocio_codegen.oracle import checks, verify

#: A log space a grade is placed in, and the linear one the chain leaves to.
LOG = "ACEScct"
LINEAR = "ACEScg"
DISPLAY = "sRGB - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: The space each grading style belongs in: its arithmetic assumes it.
SPACE = {"log": LOG, "linear": LINEAR, "video": "sRGB Encoded Rec.709 (sRGB)"}


def graded(step, style="log"):
    """Returns a chain placing ``step`` in the space its style belongs in,
    then leaving it for scene-linear AP1.

    AP1 rather than the reference's AP0: a log grade's float32 error grows
    twelvefold through the decode, and the AP1-to-AP0 matrix subtracts a
    channel tens of thousands of times larger from a small one, which no
    tolerance this side of the arithmetic covers (§spec:dynamic-properties).
    """
    return (step, Conversion(SPACE[style], LINEAR))


@pytest.fixture(scope="module")
def resolve(config, config_uri):
    def resolve_(steps):
        return resolve_chain(config, Chain(tuple(steps)), uri=config_uri)

    return resolve_


class TestSteps:
    def test_a_step_reads_as_its_op_and_style(self):
        assert str(Primary()) == "GradingPrimary log"
        assert str(Tone("linear")) == "GradingTone linear"
        assert str(RGBCurve()) == "GradingRGBCurve log"
        assert str(HueCurve("video")) == "GradingHueCurve video"

    def test_the_styles_are_ocios(self):
        assert GRADING_STYLES == {
            "log": OCIO.GRADING_LOG,
            "linear": OCIO.GRADING_LIN,
            "video": OCIO.GRADING_VIDEO,
        }

    def test_a_style_with_no_path_is_refused(self):
        with pytest.raises(AddressError, match="'cineon'"):
            Primary("cineon")

    def test_a_knob_of_the_wrong_width_is_refused_naming_it(self):
        with pytest.raises(AddressError, match="brightness"):
            Primary(brightness=(0.1, 0.0, 0.0))

    @pytest.mark.parametrize(
        "make",
        [
            lambda: Tone(midtones=(5.0, 1.0, 1.0, 1.0, 0.4, 0.6)),
            lambda: Primary(clamp_black=1.0, clamp_white=0.0),
        ],
    )
    def test_a_knob_outside_ocios_range_is_refused_when_built(self, make):
        with pytest.raises(AddressError):
            make()

    def test_a_knob_left_out_is_ocios_default_for_the_style(self):
        for style, constant in GRADING_STYLES.items():
            assert str(Tone(style).value()) == str(OCIO.GradingTone(constant))

    def test_the_step_is_ocios_op_made_dynamic(self):
        transform = Primary(saturation=1.2).transform()
        assert isinstance(transform, OCIO.GradingPrimaryTransform)
        assert transform.isDynamic()
        assert transform.getValue().saturation == pytest.approx(1.2)

    def test_a_grading_step_places_the_chain_in_no_space(self):
        with pytest.raises(AddressError, match="conversion or a view"):
            Chain((Primary(), Tone()))


class TestRecord:
    def test_a_primary_lists_its_knobs_as_arguments(self, resolve):
        """The section's Verify: brightness, contrast, gamma and saturation
        are arguments of the step's kernel."""
        kernel = transpiler.transpile(resolve(graded(Primary())))
        knobs = {a.name.rsplit("_", 1)[-1] for a in kernel.arguments}
        assert {"brightness", "contrast", "gamma", "saturation"} <= knobs
        assert {(a.step, a.position) for a in kernel.arguments} == {
            ("GRADING_PRIMARY", 0)
        }
        assert kernel.entry("f32") == "apply_primary_f32"

    def test_an_argument_defaults_to_the_value_the_step_authors(self, resolve):
        kernel = transpiler.transpile(resolve(graded(Primary(saturation=1.3))))
        (saturation,) = [a for a in kernel.arguments if a.name.endswith("saturation")]
        assert saturation.default == pytest.approx((1.3,))

    def test_a_step_at_its_identity_stays_live(self, resolve):
        """OCIO folds a static grade at its identity into nothing; the step is
        dynamic, so its knobs survive."""
        assert transpiler.transpile(resolve(graded(Tone()))).arguments

    def test_the_step_is_its_own_segment(self, resolve):
        steps = (Conversion(LINEAR, LOG), Primary(), Conversion(LOG, LINEAR))
        kernel = transpiler.transpile(resolve(steps))
        assert {a.position for a in kernel.arguments} == {1}
        assert "ocio_segment1_grading_primary_saturation" in {
            a.name for a in kernel.arguments
        }

    def test_a_grading_step_sits_beside_the_transpilers_own(self, resolve):
        steps = (CDL(), Conversion(LOG, LINEAR), Exposure(), Tone("linear"))
        kernel = transpiler.transpile(resolve(steps))
        assert kernel.entry("f32") == "apply_cdl_exp_tone_f32"
        assert [a.name for a in kernel.arguments][:2] == ["g", "stops"]

    def test_two_steps_of_one_kind_are_refused(self, resolve):
        """OCIO drives one property of each kind per processor, so the whole
        chain's reference could hold only one of the two."""
        steps = (Primary(), Conversion(LOG, LINEAR), Primary("linear"))
        with pytest.raises(transpiler.UnsupportedOpError, match="GRADING_PRIMARY"):
            transpiler.transpile(resolve(steps))

    @pytest.mark.parametrize(
        ("step", "uniform"),
        [
            (RGBCurve(), "grading_rgbcurve_knots"),
            (HueCurve(), "grading_huecurve_knots"),
        ],
    )
    def test_a_curve_step_is_refused_naming_its_array_uniform(
        self, resolve, step, uniform
    ):
        """The section's Verify: a curve passes its control points as arrays,
        which the kernel does not take."""
        with pytest.raises(transpiler.UnsupportedShaderError, match=uniform) as no:
            transpiler.transpile(resolve(graded(step)))
        assert "array" in str(no.value)

    def test_the_public_entry_point_takes_a_grading_step(self):
        kernel = compile_chain(graded(Primary()))
        assert kernel.steps[0] == Primary()
        assert "GradingPrimary log" in kernel.code


class TestChecks:
    @pytest.mark.parametrize("style", list(GRADING_STYLES))
    @pytest.mark.parametrize("kind", ["GRADING_PRIMARY", "GRADING_TONE"])
    def test_each_check_moves_every_knob_the_style_reads(self, kind, style):
        """Verification covers each property's range, so every uniform but a
        pivot, a clamp, and the bypass flag is off its identity."""
        recipe = DYNAMIC_PROPERTIES[kind]
        constant = GRADING_STYLES[style]

        def uniforms(value):
            """Returns the shader's uniforms for ``value``, a tonal zone's
            channels gathered under the zone's name."""
            transform = recipe.transform(constant)
            transform.setValue(value)
            transform.makeDynamic()
            processor = OCIO.Config.CreateRaw().getProcessor(transform)
            desc = OCIO.GpuShaderDesc.CreateShaderDesc(language=transpiler.LANGUAGE)
            processor.getDefaultGPUProcessor().extractGpuShaderInfo(desc)
            gathered = {}
            for name, uniform in desc.getUniforms():
                if uniform.type == OCIO.UNIFORM_BOOL or any(
                    fixed in name for fixed in ("pivot", "clamp", "Start", "Width")
                ):
                    continue
                values = (
                    (uniform.getDouble(),)
                    if uniform.type == OCIO.UNIFORM_DOUBLE
                    else tuple(uniform.getFloat3())
                )
                gathered.setdefault(name.rstrip("RGBM"), []).extend(values)
            return gathered

        identity = uniforms(transform_value(recipe, constant))
        for check in recipe.checks:
            moved = uniforms(check(constant))
            assert [n for n in identity if moved[n] == identity[n]] == []

    def test_a_step_is_held_at_its_value_and_off_it(self, resolve):
        resolved = resolve(graded(Primary()))
        held = checks(resolved, transpiler.transpile(resolved))
        assert held[0] is None
        assert len(held) == 1 + len(DYNAMIC_PROPERTIES["GRADING_PRIMARY"].checks)


def transform_value(recipe, constant):
    """Returns the identity value of ``recipe``'s op in style ``constant``."""
    return recipe.transform(constant).getValue()


@pytest.mark.parametrize(
    "step", [Primary(), Tone(), Primary("linear"), Tone("video")], ids=str
)
def test_the_source_compiles_under_nvrtc(step, resolve):
    pytest.importorskip("cuda.bindings.nvrtc")
    kernel = transpiler.transpile(resolve(graded(step, step.style)))
    cuda.compile_ptx(kernel.code, "compute_75")


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    @pytest.mark.parametrize(
        "step",
        [
            Primary(),
            Primary("linear"),
            Primary("video"),
            Tone(),
            Tone("linear"),
            Tone("video"),
            Primary(brightness=(0.05, 0.0, -0.05, 0.0), saturation=1.2),
        ],
        ids=str,
    )
    def test_the_kernel_agrees_across_each_knob(self, resolve, step):
        resolved = resolve(graded(step, step.style))
        kernel = transpiler.transpile(resolved)
        for settings in checks(resolved, kernel):
            result = verify(resolved, kernel, settings=settings)
            assert result.ok, f"{settings}: {result}"

    def test_a_grade_ahead_of_a_view_agrees(self, resolve):
        """The section's Verify: a chain with a GradingPrimary step compiles
        and verifies, here graded in log ahead of the conversion and the
        render, beside an exposure in scene-linear light."""
        steps = (
            Primary(),
            Conversion(LOG, LINEAR),
            Exposure(),
            DisplayView(LINEAR, DISPLAY, VIEW),
        )
        resolved = resolve(steps)
        kernel = transpiler.transpile(resolved)
        for settings in checks(resolved, kernel):
            result = verify(resolved, kernel, settings=settings)
            assert result.ok, f"{settings}: {result}"
