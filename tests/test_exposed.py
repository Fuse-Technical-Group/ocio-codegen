"""An exposure step in scene-linear light (§spec:exposed-render).

An operator scales scene-linear light ahead of a render while the picture
plays, so the gain cannot be part of a processor OCIO optimizes: at its
identity OCIO folds it away, and at any other value it bakes the number in. A
chain places the exposure as a step instead, and the kernel takes its stops as
a by-value argument. Each kernel is held against OCIO's own CPU processor for
the whole chain at several settings, so the claim is about one artifact across
the knob's range rather than one setting.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import compile_chain, cuda, transpiler
from ocio_codegen.addressing import (
    Chain,
    Conversion,
    DisplayView,
    Exposure,
    resolve_chain,
)
from ocio_codegen.oracle import cpu_reference, lattice, verify_kernel

#: Scene-linear into the ACES 2.0 SDR render: the transform an exposed picture
#: is put on a monitor with.
SOURCE = "ACES2065-1"
DISPLAY = "Rec.1886 Rec.709 - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: A scene-linear working space, for the same-space chain and the conversion.
LINEAR = "ACEScg"

#: Stops either side of the identity, fractional and whole.
SETTINGS = (0.0, 1.0, -1.0, 2.5, -3.25)

#: An exposure ahead of a view, ahead of a conversion, and ahead of a
#: conversion from a space to itself.
CHAINS = {
    "view": (Exposure(), DisplayView(SOURCE, DISPLAY, VIEW)),
    "pair": (Exposure(), Conversion(SOURCE, LINEAR)),
    "same": (Exposure(), Conversion(LINEAR, LINEAR)),
}


@pytest.fixture(scope="module", params=list(CHAINS))
def exposed(request, config, config_uri):
    return resolve_chain(config, Chain(CHAINS[request.param]), uri=config_uri)


@pytest.fixture(scope="module")
def exposed_pair(config, config_uri):
    return resolve_chain(config, Chain(CHAINS["pair"]), uri=config_uri)


def test_the_reference_runs_the_linear_exposure(exposed_pair):
    """Off its identity the reference runs OCIO's linear ``ExposureContrast``
    at the requested stops."""
    (step,) = [
        t
        for t in exposed_pair.reference((1.5,)).createGroupTransform()
        if isinstance(t, OCIO.ExposureContrastTransform)
    ]
    assert step.getStyle() == OCIO.EXPOSURE_CONTRAST_LINEAR
    assert step.getExposure() == 1.5


@pytest.mark.parametrize("stops", [s for s in SETTINGS if s])
def test_an_exposure_moves_the_picture(exposed_pair, stops):
    """The knob is wired: the reference off the identity differs from the
    identity's, so a kernel ignoring its argument could not track it."""
    samples = lattice(exposed_pair.processor)
    assert not np.allclose(
        cpu_reference(exposed_pair.reference((stops,)), samples),
        cpu_reference(exposed_pair.reference((0.0,)), samples),
    )


def test_the_public_entry_point_takes_the_exposure():
    for steps in CHAINS.values():
        assert [a.name for a in compile_chain(steps).arguments] == ["stops"]


class TestKernelSource:
    def test_exposed_entry_points_replace_the_plain_ones(self, exposed):
        """The exposure arrives by value, so a consumer launching the plain
        entry on an exposed kernel fails to find it rather than running it
        with an argument missing."""
        source = transpiler.transpile(exposed).code
        assert "apply_exp_f32" in source
        assert "apply_exp_f16" in source
        assert "void apply_f32(" not in source

    def test_the_exposure_is_in_the_header(self, exposed):
        header = "// ocio_codegen.arguments: float stops = 0 (exposure linear)\n"
        assert header in transpiler.transpile(exposed).code

    def test_compiles_without_a_device(self, exposed):
        cuda.compile_ptx(transpiler.transpile(exposed).code, "compute_75")


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    @pytest.mark.parametrize("stops", SETTINGS)
    def test_the_kernel_tracks_ocio_across_the_exposure(self, exposed, stops):
        result = verify_kernel(exposed, settings=(stops,))
        assert result.ok, str(result)

    def test_an_exposure_moves_the_picture(self, exposed_pair):
        kernel = transpiler.transpile(exposed_pair)
        samples = lattice(exposed_pair.processor)
        identity = cuda.run_kernel(kernel, samples, settings=(0.0,))
        brighter = cuda.run_kernel(kernel, samples, settings=(1.0,))
        np.testing.assert_allclose(brighter, identity * 2.0, rtol=1e-4, atol=1e-6)

    def test_scene_linear_above_one_passes_unclamped(self, config, config_uri, row):
        """The same-space kernel is the gain alone, so a highlight above scene
        white comes out multiplied rather than clipped."""
        same = resolve_chain(config, Chain(CHAINS["same"]), uri=config_uri)
        samples = row(1.5, 8.0, 100.0)
        got = cuda.run_kernel(transpiler.transpile(same), samples, settings=(1.0,))
        np.testing.assert_allclose(got, samples * 2.0, rtol=1e-6)

    def test_the_half_entry_tracks_the_float_one(self, config, config_uri):
        """Through the view, whose output is bounded, so the half edges hold
        what the float ones do; a scene-linear output past 65504 is not a
        half value at all."""
        view = resolve_chain(config, Chain(CHAINS["view"]), uri=config_uri)
        kernel = transpiler.transpile(view)
        samples = lattice(view.processor)
        f32 = cuda.run_kernel(kernel, samples, settings=(1.0,))
        f16 = cuda.run_kernel(kernel, samples, precision="f16", settings=(1.0,))
        assert np.isfinite(f16).all()
        assert np.abs(f16 - f32).max() < 1e-2
