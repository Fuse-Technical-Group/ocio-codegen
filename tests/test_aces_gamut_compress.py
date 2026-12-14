"""The ACES 2.0 colour appearance model and gamut compressor as standalone ops.

A display config that keeps light radiometric inside a display's gamut and
compresses only at its edge carries the output transform's gamut compressor
without its tone scale: ``ACES_RGB_TO_JMH_20`` into JMh, the compressor, and
the same model inverted back out. Each op is held against the oracle bare, and
the three together, which is the shape such a view resolves to.

The compressor reads lightness, colourfulness and hue, so the RGB lattice
reaches little of its domain run bare: lightness there spans hundreds and
colourfulness tens. A JMh grid spanning the limiting lightness, the reach
boundary and every hue is held against the oracle beside it.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import aces2, emitters
from ocio_codegen.compiler import UnsupportedOpError
from ocio_codegen.oracle import compare, cpu_reference, reference_band, run_graph

#: How the registry, the census, and a refusal spell each op.
JMH = "FixedFunction[ACES_RGB_TO_JMH_20]"
GAMUT_COMPRESS = "FixedFunction[ACES_GAMUT_COMPRESS_20]"

#: The model's input space as OCIO's own views parameterise it: AP0.
AP0 = (0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767)

#: A measured display's limiting gamut and peak: wider than Rec.709 in green,
#: white off D65, and a peak no preset carries.
MEASURED = (1483.0, 0.683076, 0.30967, 0.190832, 0.706708, 0.140588, 0.0693371,
            0.319846, 0.331508)  # fmt: skip
#: A preset's parameterisation, so nothing passes by holding one peak.
P3_HDR = (1000.0, 0.68, 0.32, 0.265, 0.69, 0.15, 0.06, 0.3127, 0.329)


def jmh(primaries=AP0, *, inverse=False):
    """A bare ``ACES_RGB_TO_JMH_20`` for one RGB space."""
    transform = OCIO.FixedFunctionTransform(
        OCIO.FIXED_FUNCTION_ACES_RGB_TO_JMH_20, params=list(primaries)
    )
    if inverse:
        transform.setDirection(OCIO.TRANSFORM_DIR_INVERSE)
    return transform


def gamut_compress(params=MEASURED, *, inverse=False):
    """A bare ``ACES_GAMUT_COMPRESS_20`` at one peak and limiting gamut."""
    transform = OCIO.FixedFunctionTransform(
        OCIO.FIXED_FUNCTION_ACES_GAMUT_COMPRESS_20, params=list(params)
    )
    if inverse:
        transform.setDirection(OCIO.TRANSFORM_DIR_INVERSE)
    return transform


def compressed_view(params=MEASURED):
    """Into JMh, compressed, and back out: the shape a radiometric view takes."""
    group = OCIO.GroupTransform()
    group.appendTransform(jmh())
    group.appendTransform(gamut_compress(params))
    group.appendTransform(jmh(inverse=True))
    return group


def jmh_grid(params):
    """Lightness to past the limit, colourfulness to past the reach boundary,
    and hue around the circle and either side of it, as one lattice row."""
    limit = float(aces2.output_transform(gamut_compress(params)).limit_lightness)
    lightness = np.concatenate([[-1.0, 0.0], np.linspace(0.5, limit * 1.1, 23)])
    colourfulness = np.concatenate([[-1.0, 0.0], np.geomspace(0.1, 400.0, 19)])
    hue = np.concatenate([[-30.0, 0.0, 359.5, 360.0, 400.0], np.arange(1.0, 360, 13)])
    grid = np.stack(np.meshgrid(lightness, colourfulness, hue, indexing="ij"))
    return np.ascontiguousarray(
        grid.reshape(1, 3, 1, -1).astype(np.float32), dtype=np.float32
    )


@pytest.mark.parametrize("label", (JMH, GAMUT_COMPRESS))
def test_the_registry_carries_the_op(label):
    assert label in emitters.REGISTRY


@pytest.mark.parametrize("primaries", (AP0, MEASURED[1:]))
@pytest.mark.parametrize("inverse", (False, True))
def test_a_bare_appearance_model_verifies(primaries, inverse, check_transform):
    result = check_transform(jmh(primaries, inverse=inverse))
    assert result.ok, str(result)


@pytest.mark.parametrize("params", (MEASURED, P3_HDR))
def test_a_bare_gamut_compressor_verifies(params, check_transform):
    result = check_transform(gamut_compress(params))
    assert result.ok, str(result)


@pytest.mark.parametrize("params", (MEASURED, P3_HDR))
def test_the_compressor_verifies_across_its_own_domain(params, config, compile_bare):
    processor = config.getProcessor(gamut_compress(params))
    samples = jmh_grid(params)
    result = compare(
        cpu_reference(processor, samples),
        run_graph(compile_bare(processor), samples),
        samples,
        band=reference_band(processor, samples),
    )
    assert result.ok, str(result)


@pytest.mark.parametrize("params", (MEASURED, P3_HDR))
def test_a_compressed_view_verifies(params, check_transform):
    result = check_transform(compressed_view(params))
    assert result.ok, str(result)


def test_the_compressor_wraps_hue_as_ocio_does(config, compile_bare):
    """Hue leaves wrapped into one turn, so 400 leaves as 40 and -30 as 330."""
    processor = config.getProcessor(gamut_compress())
    samples = np.array([[[[50.0, 50.0]], [[10.0, 10.0]], [[400.0, -30.0]]]],
                       dtype=np.float32)  # fmt: skip
    got = run_graph(compile_bare(processor), samples)
    assert got[0, 2, 0] == pytest.approx([40.0, 330.0], abs=1e-4)


def test_an_inverse_gamut_compressor_is_refused_by_name(config, compile_bare):
    """OCIO inverts the compressor by solving its approximation twice; running
    the forward path for it would approximate a display rendering."""
    with pytest.raises(UnsupportedOpError, match="inverse"):
        compile_bare(config.getProcessor(gamut_compress(inverse=True)))
