"""Fixtures shared across the suite.

Loading a built-in config costs enough to be worth doing once per session.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    OPTIMIZATION_FLAGS,
    Chain,
    Conversion,
    Resolved,
    load_config,
)
from ocio_codegen.ops import op_label
from ocio_codegen.transpiler import CHANNELS

#: A CTF holding a linear exposure of 0.5 stops whose exposure is dynamic. A
#: config's YAML declares a property dynamic by omitting it, which holds it at
#: OCIO's default; a CTF it names declares one at any value.
EXPOSURE_CTF = """<?xml version="1.0" encoding="UTF-8"?>
<ProcessList id="exposure" version="2">
    <ExposureContrast inBitDepth="32f" outBitDepth="32f" style="linear">
        <ECParams exposure="0.5" contrast="1" pivot="0.18" />
        <DynamicParameter param="EXPOSURE" />
    </ExposureContrast>
</ProcessList>
"""

#: A CTF holding a dynamic RGB curve, which OCIO passes as arrays.
CURVE_CTF = """<?xml version="1.0" encoding="UTF-8"?>
<ProcessList id="curve" version="2">
    <GradingRGBCurve inBitDepth="32f" outBitDepth="32f" style="log">
        <Red>
            <ControlPoints>0 0 0.5 0.6 1 1</ControlPoints>
        </Red>
        <DynamicParameter param="RGB_CURVE" />
    </GradingRGBCurve>
</ProcessList>
"""

#: A config whose ``exposed`` space carries the CTF's dynamic exposure,
#: ``neutral`` one declared in YAML, and ``curved`` the dynamic curve.
DYNAMIC_CONFIG = """ocio_profile_version: 2
search_path: .
roles: {default: linear, reference: linear}
displays: {sRGB: [!<View> {name: Raw, colorspace: linear}]}
colorspaces:
  - !<ColorSpace> {name: linear}
  - !<ColorSpace>
    name: exposed
    from_scene_reference: !<FileTransform> {src: exposure.ctf}
  - !<ColorSpace>
    name: neutral
    from_scene_reference:
      !<ExposureContrastTransform> {style: linear, contrast: 1, gamma: 1}
  - !<ColorSpace>
    name: curved
    from_scene_reference: !<FileTransform> {src: curve.ctf}
"""


@pytest.fixture(scope="session")
def dynamic_config(tmp_path_factory):
    """Writes a config declaring two exposures and an RGB curve dynamic, and
    the CTFs it names, and returns its path."""
    root = tmp_path_factory.mktemp("dynamic")
    (root / "exposure.ctf").write_text(EXPOSURE_CTF)
    (root / "curve.ctf").write_text(CURVE_CTF)
    path = root / "config.ocio"
    path.write_text(DYNAMIC_CONFIG)
    return str(path)


@pytest.fixture(scope="session")
def config_uri() -> str:
    """The URI of the config the specification's numbers were measured against."""
    return DEFAULT_CONFIG


@pytest.fixture(scope="session")
def config(config_uri):
    """The pinned config, loaded once."""
    return load_config(config_uri)


def resolve_built(built, source="bare", target=None, *, optimize=True, uri=""):
    """Resolves a transform or processor a test built rather than a config
    supplied, as a one-step conversion.

    A raw config carries ``source`` as a reference space and ``target`` as
    the space ``built`` reaches from it, so the chain names two spaces the
    config defines and the transpiler cuts it as it cuts any other. Its
    processors are built at ``OPTIMIZATION_FLAGS``, or unoptimized when
    ``optimize`` is false, so a test reaches an op the optimizer would
    rewrite.
    """
    processor = built if isinstance(built, OCIO.Processor) else None
    transform = built if processor is None else processor.createGroupTransform()
    target = target if target not in (None, source) else f"{source} (built)"
    config = OCIO.Config.CreateRaw()
    config.setName("bare")
    for name, defined in ((source, None), (target, transform)):
        space = OCIO.ColorSpace(OCIO.REFERENCE_SPACE_SCENE)
        space.setName(name)
        if defined is not None:
            space.setTransform(defined, OCIO.COLORSPACE_DIR_FROM_REFERENCE)
        config.addColorSpace(space)
    return Resolved(
        Chain((Conversion(source, target),)),
        config,
        uri,
        OPTIMIZATION_FLAGS if optimize else OCIO.OPTIMIZATION_NONE,
    )


@pytest.fixture(scope="session")
def built(config_uri):
    """`resolve_built`, against the pinned config's URI."""

    def built_(transform, source="bare", target=None, *, optimize=True):
        return resolve_built(
            transform, source, target, optimize=optimize, uri=config_uri
        )

    return built_


@pytest.fixture(scope="session")
def op_in(config):
    """The one op under a label inside a single config transform."""

    def op_in(label, src, dst):
        ops = [
            transform
            for transform in config.getProcessor(src, dst).createGroupTransform()
            if op_label(transform) == label
        ]
        assert len(ops) == 1
        return ops[0]

    return op_in


@pytest.fixture
def row():
    """A lattice-shaped sample carrying its arguments in every channel."""

    def row(*values):
        return np.array([[[list(values)]] * CHANNELS], dtype=np.float32)

    return row


@pytest.fixture(scope="session")
def cuda_runtime():
    """Skip where the NVRTC library or a CUDA device is absent, so the
    execution tests fail only on answers, never on machinery."""
    pytest.importorskip("cuda.bindings")
    from ocio_codegen import cuda

    try:
        cuda.device_arch()
    except Exception as exc:  # any miss means "no GPU here", not a failure
        pytest.skip(f"no usable CUDA runtime: {exc}")
