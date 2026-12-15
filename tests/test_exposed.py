"""A transform led by a live exposure (§spec:exposed-render).

An operator scales scene-linear light ahead of a render while the picture
plays, so the gain cannot be part of the processor OCIO resolves: at its
identity OCIO folds it away, and at any other value it bakes the number in.
The request names an exposure instead, and the graph leads with OCIO's linear
``ExposureContrast`` as a live ``EXPOSURE`` input. Each graph is held against
OCIO's own CPU processor led by the same exposure, at several settings, so the
claim is about one artifact across the knob's range rather than one setting.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import compile_colorspaces, compile_display_view, cuda
from ocio_codegen.addressing import (
    EXPOSURE_KEY,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.builder import parameters
from ocio_codegen.compiler import compile_processor, op_names
from ocio_codegen.emitters import CONTRAST, EXPOSURE, GAMMA
from ocio_codegen.oracle import cpu_reference, lattice, run_graph, verify

#: Scene-linear into the ACES 2.0 SDR render: the transform an exposed picture
#: is put on a monitor with.
SOURCE = "ACES2065-1"
DISPLAY = "Rec.1886 Rec.709 - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: A scene-linear working space, for the same-space request and the conversion.
LINEAR = "ACEScg"

#: Stops either side of the identity, fractional and whole.
SETTINGS = (0.0, 1.0, -1.0, 2.5, -3.25)


@pytest.fixture(scope="module", params=["view", "pair", "same"])
def exposed(request, config, config_uri):
    """An exposed request for a display view, a pair, and a same-space pair."""
    if request.param == "view":
        return resolve_display_view(
            config, DISPLAY, VIEW, src=SOURCE, uri=config_uri, exposure=True
        )
    src, dst = {"pair": (SOURCE, LINEAR), "same": (LINEAR, LINEAR)}[request.param]
    return resolve_colorspaces(config, src, dst, uri=config_uri, exposure=True)


@pytest.fixture(scope="module")
def graph(exposed):
    """The exposed request's graph, compiled once."""
    return compile_processor(exposed)


@pytest.fixture(scope="module")
def exposed_pair(config, config_uri):
    return resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri, exposure=True)


@pytest.fixture(scope="module")
def exposed_same(config, config_uri):
    return resolve_colorspaces(config, LINEAR, LINEAR, uri=config_uri, exposure=True)


def test_the_processor_carries_no_exposure(exposed):
    """The transform is resolved alone; the exposure leads it in the artifact."""
    assert "ExposureContrast" not in op_names(exposed.processor)


def test_the_graph_declares_the_exposure_alone_at_its_identity(graph):
    """Only the exposure is live: the leading op's contrast and gamma are its
    identity, not knobs a consumer could turn unverified."""
    knobs = parameters(graph)
    assert EXPOSURE in knobs
    np.testing.assert_array_equal(knobs[EXPOSURE], [0.0])
    assert CONTRAST not in knobs
    assert GAMMA not in knobs


def test_a_transform_with_its_own_exposure_refuses_another():
    """Two exposures would contend for one ``EXPOSURE`` input, and the
    config's own would move to a name its consumer never binds."""
    config = OCIO.Config.CreateRaw()
    linear = OCIO.ColorSpace(OCIO.REFERENCE_SPACE_SCENE)
    linear.setName("linear")
    config.addColorSpace(linear)
    own = OCIO.ColorSpace(OCIO.REFERENCE_SPACE_SCENE)
    own.setName("graded linear")
    graded = OCIO.ExposureContrastTransform()
    graded.setStyle(OCIO.EXPOSURE_CONTRAST_LINEAR)
    graded.makeExposureDynamic()
    own.setTransform(graded, OCIO.COLORSPACE_DIR_FROM_REFERENCE)
    config.addColorSpace(own)
    with pytest.raises(ValueError, match="ExposureContrast"):
        resolve_colorspaces(config, "linear", "graded linear", uri="raw", exposure=True)


def test_the_artifact_records_its_exposure(graph):
    metadata = {e.key: e.value for e in graph.metadata_props}
    assert metadata[EXPOSURE_KEY] == "linear"


def test_an_unexposed_request_records_no_exposure(config, config_uri):
    plain = resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri)
    model = compile_processor(plain)
    assert EXPOSURE_KEY not in {e.key: e.value for e in model.metadata_props}
    assert EXPOSURE not in parameters(model)


def test_the_reference_leads_with_the_linear_exposure(exposed):
    """Off its identity the reference runs OCIO's linear ``ExposureContrast``
    first, at the requested stops."""
    first = exposed.led(exposure=1.5).createGroupTransform()[0]
    assert isinstance(first, OCIO.ExposureContrastTransform)
    assert first.getStyle() == OCIO.EXPOSURE_CONTRAST_LINEAR
    assert first.getExposure() == 1.5


@pytest.mark.parametrize("stops", SETTINGS)
def test_the_graph_tracks_ocio_across_exposures(exposed, graph, stops):
    result = verify(exposed, graph, exposure=stops)
    assert result.ok, str(result)


def test_at_zero_the_graph_agrees_with_the_unexposed_transform(exposed, graph):
    samples = lattice(exposed.processor)
    result = verify(exposed, graph, exposure=0.0)
    assert result.ok, str(result)
    np.testing.assert_array_equal(
        run_graph(graph, samples, {EXPOSURE: [0.0]}), run_graph(graph, samples)
    )


@pytest.mark.parametrize("stops", [s for s in SETTINGS if s])
def test_an_exposure_moves_the_picture(exposed_pair, stops):
    """The knob is wired: the reference off the identity differs from the
    identity's, so a graph ignoring its input could not track it."""
    samples = lattice(exposed_pair.processor)
    assert not np.allclose(
        cpu_reference(exposed_pair.led(exposure=stops), samples),
        cpu_reference(exposed_pair.led(exposure=0.0), samples),
    )


def test_scene_linear_above_one_passes_unclamped(exposed_same, row):
    """The same-space graph is the gain alone, so a highlight above scene white
    comes out multiplied rather than clipped."""
    samples = row(1.5, 8.0, 100.0)
    got = run_graph(compile_processor(exposed_same), samples, {EXPOSURE: [1.0]})
    np.testing.assert_allclose(got, samples * 2.0, rtol=1e-6)


def test_the_public_entry_points_take_the_exposure():
    assert EXPOSURE in parameters(compile_colorspaces(LINEAR, LINEAR, exposure=True))
    assert EXPOSURE in parameters(
        compile_display_view(DISPLAY, VIEW, src=SOURCE, exposure=True)
    )


def test_an_exposure_and_a_grade_lead_together(config, config_uri):
    """A graded render takes an exposure too, and verifies with both live."""
    from ocio_codegen.addressing import Grade

    both = resolve_display_view(
        config,
        DISPLAY,
        VIEW,
        src="Log3G10 REDWideGamutRGB",
        uri=config_uri,
        grade="ASC",
        exposure=True,
    )
    result = verify(both, grade=Grade(slope=(1.1, 1.0, 0.9)), exposure=-0.5)
    assert result.ok, str(result)


def test_a_request_without_an_exposure_takes_no_setting(config, config_uri):
    plain = resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri)
    with pytest.raises(ValueError, match="exposure"):
        verify(plain, exposure=1.0)
    with pytest.raises(ValueError, match="exposure"):
        plain.led(exposure=1.0)


class TestKernelSource:
    def test_exposed_entry_points_replace_the_plain_ones(self, exposed):
        """The exposure arrives by value, so a consumer launching the plain
        entry on an exposed kernel fails to find it rather than running it
        with an argument missing."""
        source = cuda.kernel_source(exposed)
        assert "apply_exp_f32" in source
        assert "apply_exp_f16" in source
        assert "void apply_f32(" not in source

    def test_the_exposure_is_in_the_header(self, exposed):
        assert f"// {EXPOSURE_KEY}: " in cuda.kernel_source(exposed)

    def test_an_exposed_grade_takes_both_arguments(self, config, config_uri):
        """The exposure leads the grade, so the kernel names both."""
        both = resolve_display_view(
            config,
            DISPLAY,
            VIEW,
            src=SOURCE,
            uri=config_uri,
            grade="ASC",
            exposure=True,
        )
        source = cuda.kernel_source(both)
        assert "apply_exp_cdl_f32" in source
        assert "void apply_cdl_f32(" not in source

    def test_compiles_without_a_device(self, exposed):
        cuda.compile_ptx(cuda.kernel_source(exposed), "compute_75")


@pytest.fixture(scope="module")
def cuda_runtime():
    pytest.importorskip("cuda.bindings")
    try:
        cuda.device_arch()
    except Exception as exc:  # any miss means "no GPU here", not a failure
        pytest.skip(f"no usable CUDA runtime: {exc}")


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    @pytest.mark.parametrize("stops", SETTINGS)
    def test_the_kernel_tracks_ocio_across_the_exposure(self, exposed, stops):
        result = cuda.verify(exposed, exposure=stops)
        assert result.ok, str(result)

    def test_an_exposure_moves_the_picture(self, exposed_pair):
        source = cuda.kernel_source(exposed_pair)
        samples = lattice(exposed_pair.processor)
        identity = cuda.run_kernel(source, samples, exposure=0.0)
        brighter = cuda.run_kernel(source, samples, exposure=1.0)
        np.testing.assert_allclose(brighter, identity * 2.0, rtol=1e-4, atol=1e-6)

    def test_an_exposed_grade_tracks_ocio(self, config, config_uri):
        from ocio_codegen.addressing import Grade

        both = resolve_display_view(
            config,
            DISPLAY,
            VIEW,
            src=SOURCE,
            uri=config_uri,
            grade="ASC",
            exposure=True,
        )
        grade = Grade(
            slope=(1.1, 1.0, 0.9), offset=(0.01, 0.0, -0.01), power=(1.0, 1.0, 1.0)
        )
        result = cuda.verify(both, grade=grade, exposure=-1.5)
        assert result.ok, str(result)

    def test_the_half_entry_tracks_the_float_one(self, config, config_uri):
        """Through the view, whose output is bounded, so the half edges hold
        what the float ones do; a scene-linear output past 65504 is not a
        half value at all."""
        view = resolve_display_view(
            config, DISPLAY, VIEW, src=SOURCE, uri=config_uri, exposure=True
        )
        source = cuda.kernel_source(view)
        samples = lattice(view.processor)
        f32 = cuda.run_kernel(source, samples, exposure=1.0)
        f16 = cuda.run_kernel(source, samples, precision="f16", exposure=1.0)
        assert np.isfinite(f16).all()
        assert np.abs(f16 - f32).max() < 1e-2

    def test_an_exposed_kernel_needs_its_exposure(self, exposed_pair):
        with pytest.raises(ValueError, match="exposure"):
            cuda.run_kernel(
                cuda.kernel_source(exposed_pair), lattice(exposed_pair.processor)
            )

    def test_a_plain_kernel_takes_no_exposure(self, config, config_uri):
        plain = resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri)
        with pytest.raises(ValueError, match="exposure"):
            cuda.run_kernel(
                cuda.kernel_source(plain), lattice(plain.processor), exposure=1.0
            )
