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
from ocio_codegen.compiler import UnsupportedOpError, compile_processor, op_names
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


@pytest.fixture(scope="module")
def exposed_view(config, config_uri):
    return resolve_display_view(
        config, DISPLAY, VIEW, src=SOURCE, uri=config_uri, exposure=True
    )


@pytest.fixture(scope="module")
def exposed_pair(config, config_uri):
    return resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri, exposure=True)


@pytest.fixture(scope="module")
def exposed_same(config, config_uri):
    return resolve_colorspaces(config, LINEAR, LINEAR, uri=config_uri, exposure=True)


@pytest.fixture(scope="module", params=["view", "pair", "same"])
def exposed(request, exposed_view, exposed_pair, exposed_same):
    return {"view": exposed_view, "pair": exposed_pair, "same": exposed_same}[
        request.param
    ]


def test_the_processor_carries_no_exposure(exposed):
    """The transform is resolved alone; the exposure leads it in the artifact."""
    assert "ExposureContrast" not in op_names(exposed.processor)


def test_the_graph_declares_the_exposure_at_its_identity(exposed):
    knobs = parameters(compile_processor(exposed))
    assert list(knobs)[:3] == [EXPOSURE, CONTRAST, GAMMA]
    np.testing.assert_array_equal(knobs[EXPOSURE], [0.0])
    np.testing.assert_array_equal(knobs[CONTRAST], [1.0])
    np.testing.assert_array_equal(knobs[GAMMA], [1.0])


def test_the_artifact_records_its_exposure(exposed):
    metadata = {e.key: e.value for e in compile_processor(exposed).metadata_props}
    assert metadata[EXPOSURE_KEY] == "linear"


def test_an_unexposed_request_records_no_exposure(config, config_uri):
    plain = resolve_colorspaces(config, SOURCE, LINEAR, uri=config_uri)
    metadata = {e.key: e.value for e in compile_processor(plain).metadata_props}
    assert EXPOSURE_KEY not in metadata
    assert EXPOSURE not in parameters(compile_processor(plain))


def test_the_reference_leads_with_the_linear_exposure(exposed):
    """Off its identity the reference runs OCIO's linear ``ExposureContrast``
    first, at the requested stops."""
    first = exposed.exposed(1.5).createGroupTransform()[0]
    assert isinstance(first, OCIO.ExposureContrastTransform)
    assert first.getStyle() == OCIO.EXPOSURE_CONTRAST_LINEAR
    assert first.getExposure() == 1.5


@pytest.mark.parametrize("stops", SETTINGS)
def test_the_graph_tracks_ocio_across_exposures(exposed, stops):
    result = verify(exposed, exposure=stops)
    assert result.ok, str(result)


def test_at_zero_the_graph_agrees_with_the_unexposed_transform(exposed):
    samples = lattice(exposed.processor)
    result = verify(exposed, exposure=0.0)
    assert result.ok, str(result)
    np.testing.assert_array_equal(
        run_graph(compile_processor(exposed), samples, {EXPOSURE: [0.0]}),
        run_graph(compile_processor(exposed), samples),
    )


@pytest.mark.parametrize("stops", [s for s in SETTINGS if s])
def test_an_exposure_moves_the_picture(exposed_pair, stops):
    """The knob is wired: the reference off the identity differs from the
    identity's, so a graph ignoring its input could not track it."""
    samples = lattice(exposed_pair.processor)
    assert not np.allclose(
        cpu_reference(exposed_pair.exposed(stops), samples),
        cpu_reference(exposed_pair.exposed(0.0), samples),
    )


def test_scene_linear_above_one_passes_unclamped(exposed_same):
    """The same-space graph is the gain alone, so a highlight above scene white
    comes out multiplied rather than clipped."""
    highlights = np.array([1.5, 8.0, 100.0], dtype=np.float32)
    samples = np.ascontiguousarray(
        np.broadcast_to(highlights, (1, 3, 1, highlights.size))
    )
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
        plain.exposed(1.0)


def test_the_kernel_refuses_an_exposure_by_name(exposed_view):
    with pytest.raises(UnsupportedOpError, match="exposure"):
        cuda.kernel_source(exposed_view)
