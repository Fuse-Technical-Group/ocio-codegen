"""A property the config declares dynamic, taken as a launch argument
(§spec:dynamic-properties).

OCIO passes a dynamic property to its shader as a uniform. The kernel takes
each scalar, three-component and flag uniform as a by-value argument at the
config's value, listed in the record beside the property it belongs to, and
refuses an array by name (§spec:op-coverage). Verification holds the kernel
against OCIO's processor with the property at the same setting, at the
config's value and off it.

``conftest.dynamic_config`` declares one exposure dynamic in a CTF, at a
value off OCIO's default, and one in YAML, by omitting it.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import compile_chain, compile_colorspaces, cuda, transpiler
from ocio_codegen.addressing import (
    CDL,
    Chain,
    Conversion,
    Exposure,
    dynamic_transform,
    load_config,
)
from ocio_codegen.oracle import checks, lattice, verify_kernel

#: The criterion's setting off the config's value, in stops.
BRIGHTER = 2.0


#: The exposure a transform built here authors, in stops.
STOPS = 0.5


@pytest.fixture(scope="module")
def config_path(dynamic_config):
    return dynamic_config


@pytest.fixture(scope="module")
def authored(config_path):
    """The exposure the config authors, as OCIO reads it."""
    processor = load_config(config_path).getProcessor("linear", "exposed")
    return dynamic_transform(processor, "EXPOSURE").getExposure()


@pytest.fixture(scope="module")
def exposed(config_path):
    return compile_colorspaces("linear", "exposed", config=config_path)


def dynamic_exposure(stops=STOPS):
    return OCIO.ExposureContrastTransform(
        style=OCIO.EXPOSURE_CONTRAST_LINEAR, exposure=stops, dynamicExposure=True
    )


def dynamic_primary():
    transform = OCIO.GradingPrimaryTransform(OCIO.GRADING_LOG)
    value = transform.getValue()
    value.saturation = 1.1
    transform.setValue(value)
    transform.makeDynamic()
    return transform


def dynamic_tone():
    transform = OCIO.GradingToneTransform(OCIO.GRADING_LOG)
    transform.makeDynamic()
    return transform


class TestRecord:
    def test_the_record_lists_the_property_at_the_configs_value(
        self, exposed, authored
    ):
        (argument,) = exposed.arguments
        assert argument.step == "EXPOSURE"
        assert argument.type == "float"
        assert argument.default == pytest.approx((authored,))
        assert argument.position == 0

    def test_a_property_the_yaml_declares_is_listed_at_its_default(self, config_path):
        kernel = compile_colorspaces("linear", "neutral", config=config_path)
        (argument,) = kernel.arguments
        assert (argument.step, argument.default) == ("EXPOSURE", (0.0,))

    def test_the_entry_points_are_named_apart(self, exposed):
        assert exposed.entry("f32") == "apply_exposure_f32"
        assert f"void {exposed.entry('f16')}(" in exposed.code
        assert "uniform" not in exposed.code

    def test_the_header_lists_the_argument(self, exposed, authored):
        assert (
            "// ocio_codegen.arguments: float ocio_exposure_contrast_exposureVal "
            f"= {authored:g} (EXPOSURE)\n"
        ) in exposed.code

    def test_each_uniform_becomes_an_argument_of_its_own_type(self, built):
        kernel = transpiler.transpile(built(dynamic_primary()))
        assert {a.step for a in kernel.arguments} == {"GRADING_PRIMARY"}
        assert {a.type for a in kernel.arguments} == {"float", "vec3", "bool"}
        assert kernel.entry("f32") == "apply_primary_f32"
        saturation = [a for a in kernel.arguments if a.name.endswith("_saturation")]
        assert saturation[0].default == pytest.approx((1.1,))

    def test_a_flag_defaults_to_zero_or_one(self, built):
        kernel = transpiler.transpile(built(dynamic_tone()))
        (bypass,) = [a for a in kernel.arguments if a.type == "bool"]
        assert bypass.default in ((0.0,), (1.0,))

    def test_an_array_uniform_is_refused_by_name(self, config_path):
        with pytest.raises(
            transpiler.UnsupportedShaderError, match="ocio_grading_rgbcurve_knots"
        ) as refusal:
            compile_colorspaces("linear", "curved", config=config_path)
        assert "array" in str(refusal.value)

    def test_names_stay_apart_across_segments(self, config_path):
        steps = [
            Conversion("linear", "exposed"),
            Exposure(1.0),
            Conversion("exposed", "exposed"),
        ]
        kernel = compile_chain(steps, config=config_path)
        names = [a.name for a in kernel.arguments]
        assert names == ["ocio_segment0_exposure_contrast_exposureVal", "stops"]
        assert kernel.entry("f32") == "apply_exposure_exp_f32"

    def test_a_property_in_two_segments_is_refused(self, config_path):
        """OCIO holds one property of each type per processor, so the whole
        chain's reference could drive only one of the two."""
        steps = [
            Conversion("linear", "exposed"),
            CDL(),
            Conversion("exposed", "linear"),
        ]
        with pytest.raises(transpiler.UnsupportedOpError, match="EXPOSURE"):
            compile_chain(steps, config=config_path)

    def test_a_setting_is_laid_out_by_type(self, built):
        kernel = transpiler.transpile(built(dynamic_primary()))
        settings = [a.default for a in kernel.arguments]
        assert kernel.values(settings) == [a.default for a in kernel.arguments]


class TestChecks:
    def test_the_property_is_held_at_the_configs_value_and_off_it(self, built):
        resolved = built(dynamic_exposure())
        held = checks(resolved, transpiler.transpile(resolved))
        assert held[0] is None
        assert any(settings == (BRIGHTER,) for settings in held)

    def test_a_kernel_with_no_property_is_held_once(self, built):
        resolved = built(OCIO.MatrixTransform(offset=[0.1, 0.0, 0.0, 0.0]))
        assert checks(resolved, transpiler.transpile(resolved)) == [None]

    def test_a_live_step_beside_a_property_is_held_off_its_setting(
        self, config_path, exposed
    ):
        from ocio_codegen.addressing import load_config, resolve_chain

        chain = Chain((Conversion("linear", "exposed"), Exposure(0.0)))
        resolved = resolve_chain(load_config(config_path), chain, uri=config_path)
        held = checks(resolved, transpiler.transpile(resolved))
        assert held[0] is None
        assert all(None not in settings for settings in held[1:])


@pytest.mark.parametrize(
    "transform",
    [dynamic_exposure, dynamic_primary, dynamic_tone],
    ids=lambda f: f.__name__,
)
def test_the_source_compiles_under_nvrtc(transform, built):
    pytest.importorskip("cuda.bindings.nvrtc")
    cuda.compile_ptx(transpiler.transpile(built(transform())).code, "compute_75")


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    def test_the_kernel_agrees_at_the_configs_value(self, config_path, exposed):
        from ocio_codegen.addressing import load_config, resolve_colorspaces

        resolved = resolve_colorspaces(
            load_config(config_path), "linear", "exposed", uri=config_path
        )
        result = verify_kernel(resolved, exposed)
        assert result.ok, str(result)

    def test_the_kernel_agrees_at_plus_two_stops(self, config_path, exposed):
        """The section's Verify: launched at +2 stops, the kernel agrees with
        OCIO's processor at the same setting."""
        from ocio_codegen.addressing import load_config, resolve_colorspaces

        resolved = resolve_colorspaces(
            load_config(config_path), "linear", "exposed", uri=config_path
        )
        result = verify_kernel(resolved, exposed, properties={"EXPOSURE": BRIGHTER})
        assert result.ok, str(result)
        assert result.compared > 0

    def test_the_argument_moves_the_picture(self, exposed, authored):
        samples = lattice()
        at_config = cuda.run_kernel(exposed, samples)
        brighter = cuda.run_kernel(exposed, samples, settings=(BRIGHTER,))
        np.testing.assert_allclose(
            brighter, at_config * 2 ** (BRIGHTER - authored), rtol=1e-5, atol=1e-6
        )

    @pytest.mark.parametrize(
        "transform", [dynamic_primary, dynamic_tone], ids=lambda f: f.__name__
    )
    def test_a_grading_property_agrees(self, transform, built):
        resolved = built(transform())
        kernel = transpiler.transpile(resolved)
        for settings in checks(resolved, kernel):
            result = verify_kernel(resolved, kernel, settings=settings)
            assert result.ok, f"{settings}: {result}"


def test_a_property_left_unset_launches_at_its_default(built):
    """``checks`` leaves a property at the config's value as ``None``, and a
    launch handed that must not lay ``None`` out as a number: a float would
    run as NaN and a flag as set."""
    kernel = transpiler.transpile(built(dynamic_primary()))
    unset = [None] * len(kernel.arguments)
    assert kernel.values(unset) == [a.default for a in kernel.arguments]


def test_a_read_back_missing_from_the_reference_is_refused_by_name(built):
    """The reference's shader is extracted apart from the kernel's segments,
    so a uniform it lacks is named rather than raised as a bare key."""
    kernel = transpiler.transpile(built(dynamic_primary()))
    plain = OCIO.Config.CreateRaw().getProcessor(OCIO.MatrixTransform())
    with pytest.raises(transpiler.UnsupportedShaderError, match="grading_primary"):
        transpiler.launch_settings(kernel, [None] * len(kernel.arguments), plain)
