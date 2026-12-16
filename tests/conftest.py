"""Fixtures shared across the suite.

Loading a built-in config costs enough to be worth doing once per session.
The oracle wrappers live here too: every emitter test asks the same question —
does this processor's emitted graph agree with OCIO's CPU processor — and only
the processor changes.
"""

import os

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    OPTIMIZATION_FLAGS,
    Chain,
    Conversion,
    Resolved,
    enumerate_transforms,
    load_config,
)
from ocio_codegen.compiler import compile_processor
from ocio_codegen.emitters import op_label
from ocio_codegen.oracle import (
    compare,
    cpu_reference,
    lattice,
    reference_band,
    run_graph,
)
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
def compile_bare(config_uri):
    """Compile a processor a test discovered rather than resolved.

    Optimized at ``OPTIMIZATION_FLAGS`` first, which is what ``resolve`` hands
    the compiler. A test that compiled the unoptimized op list would exercise
    ops no caller reaches and measure them against an oracle that optimizes
    (``oracle.cpu_reference``) — two different transforms, agreeing only where
    the optimizer happens to be value-preserving.
    """

    def compile(processor, label="bare"):
        return compile_processor(resolve_built(processor, label, uri=config_uri))

    return compile


@pytest.fixture(scope="session")
def built(config_uri):
    """`resolve_built`, against the pinned config's URI."""

    def built_(transform, source="bare", target=None, *, optimize=True):
        return resolve_built(
            transform, source, target, optimize=optimize, uri=config_uri
        )

    return built_


@pytest.fixture(scope="session")
def emitted_ops():
    """The ops a processor compiles from, which is not the list it reports.

    A test that reads an op's own table or coefficients has to read them off
    the op the compiler emitted. ``OPTIMIZATION_LUT_INV_FAST`` turns an inverse
    ``Lut1D`` into a forward one carrying a different table, so the reported
    transform and the emitted one answer the same pixel from different numbers.
    """

    def emitted_ops(processor, label=None):
        transforms = processor.getOptimizedProcessor(
            OPTIMIZATION_FLAGS
        ).createGroupTransform()
        return [t for t in transforms if label is None or op_label(t) == label]

    return emitted_ops


@pytest.fixture(scope="session")
def check(compile_bare):
    """Hold one processor's emitted graph against the oracle.

    Compiles one unless the caller hands over the model it already holds, as
    ``oracle.verify`` does — so a test of the public API verifies the artifact
    that API returned rather than a second compilation of the same request.

    ``parameters`` binds the graph's live inputs (§spec:dynamic-properties).
    A sweep hands over one graph and a processor OCIO built at the swept value,
    which is the claim a live parameter makes: the same artifact, not a
    recompilation.
    """

    def check(processor, label="bare", model=None, parameters=None):
        samples = lattice(processor)
        return compare(
            cpu_reference(processor, samples),
            run_graph(
                compile_bare(processor, label) if model is None else model,
                samples,
                parameters,
            ),
            samples,
            band=reference_band(processor, samples),
        )

    return check


@pytest.fixture(scope="session")
def check_transform(config, check):
    """Hold one bare transform's emitted graph against the oracle.

    Where the pinned config supplies an op in only one direction, the other is
    reached by handing OCIO a transform object and comparing against the
    processor OCIO builds from it.
    """

    def check_transform(transform):
        return check(config.getProcessor(transform), type(transform).__name__)

    return check_transform


@pytest.fixture(scope="session")
def config_ops(config):
    """Every op the pinned config carries under one ``op_label``.

    Walking all 159 transforms is the expensive part, so each label is walked
    once per session and the answer kept.
    """
    found: dict[str, list] = {}

    def config_ops(label):
        if label not in found:
            found[label] = [
                transform
                for _, processor in enumerate_transforms(config)
                for transform in processor.createGroupTransform()
                if op_label(transform) == label
            ]
        return found[label]

    return config_ops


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


#: Names the one GPU execution provider the GPU tests run on. Unset, they run
#: on the environment's preferred provider; the gpu workflow sets it to reach
#: the CUDA provider on a runner whose TensorRT loads.
GPU_PROVIDER_VARIABLE = "OCIO_CODEGEN_GPU_PROVIDER"


@pytest.fixture(scope="session")
def gpu_graph():
    """Hold one processor's emitted graph against the oracle on the
    environment's GPU execution provider, at the GPU tolerance; skip where the
    environment has no GPU provider or no device.

    The graph's arithmetic on a GPU is the device's, as the kernel's is, so it
    is held to the band the kernel is (§spec:verification). Every node runs on
    the provider, or the session raises `gpu_runtime.CpuFallbackError`.
    """
    from ocio_codegen import gpu_runtime
    from ocio_codegen.oracle import GPU_TOLERANCE

    provider = os.environ.get(GPU_PROVIDER_VARIABLE) or None
    try:
        runtime = gpu_runtime.GpuRuntime(provider=provider)
    except (ImportError, OSError, RuntimeError) as exc:
        if provider is not None:
            # A run that named its provider asked for that provider's answer;
            # skipping would report it as given.
            raise
        # Any miss means "no GPU provider here", not a failure: the tests
        # fail only on answers, never on machinery.
        pytest.skip(f"no GPU execution provider here: {exc}")

    def check(processor, model, parameters=None):
        samples = lattice(processor)
        return compare(
            cpu_reference(processor, samples),
            runtime.run(model, samples, parameters),
            samples,
            tolerance=GPU_TOLERANCE,
            band=reference_band(processor, samples),
        )

    check.runtime = runtime
    return check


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
