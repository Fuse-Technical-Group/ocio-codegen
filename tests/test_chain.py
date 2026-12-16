"""A request is an ordered chain of steps, compiled into one kernel cut at
each live step (§spec:chain).

The chain the specification draws: a CDL in the camera's log encoding, the
conversion out of it, an exposure in scene-linear light, and a view. The
kernel calls OCIO's shader for each run of definitions and the live steps
between them, and is held against OCIO's processor for the whole chain as one
group transform, at each step's setting.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import compile_chain, cuda, transpiler
from ocio_codegen.addressing import (
    CDL,
    IDENTITY_GRADE,
    AddressError,
    Chain,
    Conversion,
    DisplayView,
    Exposure,
    Grade,
    resolve_chain,
)
from ocio_codegen.compiler import compile_processor
from ocio_codegen.ops import op_names
from ocio_codegen.oracle import checked_settings, verify_kernel

CAMERA = "Log3G10 REDWideGamutRGB"
WORKING = "ACEScg"
DISPLAY = "sRGB - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: The chain §spec:chain draws.
STEPS = (
    CDL(),
    Conversion(CAMERA, WORKING),
    Exposure(),
    DisplayView(WORKING, DISPLAY, VIEW),
)

#: A grade off its identity, every channel different.
GRADE = Grade(
    slope=(1.1, 0.95, 0.8),
    offset=(0.02, 0.0, -0.03),
    power=(1.2, 1.0, 0.85),
    saturation=1.25,
)


@pytest.fixture(scope="module")
def resolved(config, config_uri):
    return resolve_chain(config, Chain(STEPS), uri=config_uri)


@pytest.fixture(scope="module")
def kernel(resolved):
    return transpiler.transpile(resolved)


class TestChain:
    def test_the_source_is_the_first_space_and_the_target_the_last(self):
        chain = Chain(STEPS)
        assert (chain.source, chain.target, chain.view) == (CAMERA, DISPLAY, VIEW)

    def test_the_live_steps_are_the_grading_steps_in_order(self):
        assert Chain(STEPS).live == (STEPS[0], STEPS[2])

    def test_a_chain_of_grading_steps_alone_is_in_no_space(self):
        with pytest.raises(AddressError, match="conversion or a view"):
            Chain((CDL(), Exposure()))

    def test_an_empty_chain_is_refused(self):
        with pytest.raises(AddressError, match="conversion or a view"):
            Chain(())

    def test_a_cdl_style_with_no_path_is_refused(self):
        with pytest.raises(AddressError, match="NO_CLAMP"):
            CDL(style="NO_CLAMP")

    def test_a_step_reads_as_its_endpoints(self):
        assert str(STEPS[1]) == f"{CAMERA} -> {WORKING}"
        assert str(STEPS[3]) == f"{WORKING} -> {DISPLAY} / {VIEW}"
        assert str(STEPS[0]) == "CDL ASC"
        assert str(STEPS[2]) == "exposure linear"


class TestResolve:
    def test_steps_meeting_in_different_spaces_are_refused_naming_both(
        self, config, config_uri
    ):
        chain = Chain(
            (Conversion(CAMERA, WORKING), DisplayView("ACES2065-1", DISPLAY, VIEW))
        )
        with pytest.raises(AddressError, match=f"'ACES2065-1'.*'{WORKING}'"):
            resolve_chain(config, chain, uri=config_uri)

    def test_steps_meet_through_an_alias(self, config, config_uri):
        """A role names the same space as its color space, so the two meet."""
        alias = config.getCanonicalName(OCIO.ROLE_SCENE_LINEAR)
        assert alias == WORKING
        chain = Chain(
            (
                Conversion(CAMERA, WORKING),
                DisplayView(OCIO.ROLE_SCENE_LINEAR, DISPLAY, VIEW),
            )
        )
        resolve_chain(config, chain, uri=config_uri)

    def test_an_unknown_space_in_a_step_is_refused(self, config, config_uri):
        chain = Chain((Conversion(CAMERA, "Not A Space"),))
        with pytest.raises(AddressError, match="Not A Space"):
            resolve_chain(config, chain, uri=config_uri)

    def test_the_processor_is_the_whole_chain(self, resolved):
        """At the authored settings, a CDL off its identity leads the ops."""
        assert "CDL" not in op_names(resolved.processor)  # identity folds away
        graded = resolved.reference((GRADE, 1.0))
        assert op_names(graded)[0] == "CDL"
        assert "ExposureContrast" in op_names(graded)

    def test_the_reference_takes_one_setting_per_live_step(self, resolved):
        with pytest.raises(ValueError, match="2 live steps"):
            resolved.reference((GRADE,))

    def test_the_segments_cut_the_chain_at_each_live_step(self, resolved):
        segments = resolved.segments()
        assert [type(s) for s in segments] == [
            CDL,
            OCIO.Processor,
            Exposure,
            OCIO.Processor,
        ]

    def test_consecutive_definitions_run_as_one_segment(self, config, config_uri):
        chain = Chain(
            (
                Conversion(CAMERA, WORKING),
                Conversion(WORKING, "ACES2065-1"),
                Exposure(),
            )
        )
        segments = resolve_chain(config, chain, uri=config_uri).segments()
        assert [type(s) for s in segments] == [OCIO.Processor, Exposure]


class TestRecord:
    def test_the_record_carries_the_chains_steps(self, kernel):
        assert kernel.steps == STEPS
        assert (kernel.source, kernel.target) == (CAMERA, DISPLAY)

    def test_live_arguments_follow_the_chain_in_launch_order(self, kernel):
        """The CDL's ten floats, then the exposure's stops, each naming the
        step it drives (§spec:dynamic-properties)."""
        grade, stops = kernel.arguments
        assert (grade.step, grade.name, grade.type, grade.position) == (
            "cdl",
            "g",
            "Grade",
            0,
        )
        assert grade.default == (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
        assert (stops.step, stops.name, stops.type, stops.position) == (
            "exposure",
            "stops",
            "float",
            2,
        )
        assert stops.default == (0.0,)
        assert kernel.entry("f32") == "apply_cdl_exp_f32"

    def test_a_step_authors_its_argument_default(self, config, config_uri):
        chain = Chain(
            (
                CDL(GRADE),
                Conversion(CAMERA, WORKING),
                Exposure(1.5),
            )
        )
        record = transpiler.transpile(resolve_chain(config, chain, uri=config_uri))
        grade, stops = record.arguments
        assert grade.default == transpiler.argument_values(grade, GRADE)
        assert stops.default == (1.5,)

    def test_a_repeated_step_kind_takes_a_name_of_its_own(self, config, config_uri):
        chain = Chain((Exposure(), Conversion(WORKING, WORKING), Exposure()))
        record = transpiler.transpile(resolve_chain(config, chain, uri=config_uri))
        assert [a.name for a in record.arguments] == ["stops", "stops2"]
        assert record.entry("f32") == "apply_exp_exp_f32"
        cuda.compile_ptx(record.code, "compute_75")

    def test_the_header_lists_the_steps(self, kernel):
        line = "// ocio_codegen.steps: " + "; ".join(str(s) for s in STEPS) + "\n"
        assert line in kernel.code
        assert "ocio_codegen.view" not in kernel.code

    def test_the_source_compiles_without_a_device(self, kernel):
        cuda.compile_ptx(kernel.code, "compute_75")

    def test_the_public_entry_point_returns_the_record(self, kernel):
        assert compile_chain(STEPS) == kernel


def test_the_graph_refuses_a_chain_with_a_live_step(resolved):
    """The ONNX graph carries no live step, so a chain needing one is refused by
    name rather than approximated (§spec:execution-model)."""
    from ocio_codegen.transpiler import UnsupportedOpError

    with pytest.raises(UnsupportedOpError, match="CDL ASC, exposure linear"):
        compile_processor(resolved)


def test_the_checked_settings_cover_each_knob(resolved):
    """Held at the authored settings and at settings off them."""
    settings = checked_settings(resolved.chain)
    assert settings[0] is None
    assert len(settings) > 1
    for setting in settings[1:]:
        assert len(setting) == 2
        assert setting[0] != IDENTITY_GRADE
        assert setting[1] != 0.0


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    @pytest.mark.parametrize(
        "settings",
        [None, (GRADE, 1.5), (Grade(slope=(0.8, 0.9, 1.2), saturation=0.7), -2.0)],
    )
    def test_the_kernel_tracks_the_whole_chain(self, resolved, kernel, settings):
        result = verify_kernel(resolved, kernel, settings=settings)
        assert result.ok, str(result)

    def test_a_kernel_takes_one_setting_per_argument(self, kernel):
        from ocio_codegen.oracle import lattice

        with pytest.raises(ValueError, match="g, stops"):
            cuda.run_kernel(kernel, lattice(), settings=(GRADE,))

    def test_unset_arguments_run_at_their_defaults(self, kernel):
        from ocio_codegen.oracle import lattice

        samples = lattice()
        np.testing.assert_array_equal(
            cuda.run_kernel(kernel, samples),
            cuda.run_kernel(kernel, samples, settings=(IDENTITY_GRADE, 0.0)),
        )
