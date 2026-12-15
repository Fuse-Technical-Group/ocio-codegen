"""Every graph in the pinned config, executed on a GPU execution provider,
against the oracle (§spec:verification).

The CPU sweeps hold each graph under ONNX Runtime's CPU provider. A consumer
runs it under TensorRT, TensorRT-RTX or CUDA, which compile and fuse the same
graph each its own way, so the answer on the consumer's executor is a separate
claim. The provider is the one the environment carries: TensorRT-RTX with the
bench-rtx extra; TensorRT where its libraries load, then CUDA, with the bench
extra. Without one, every test here skips; the gpu workflow runs them on
every pull request.

Every node runs on the provider, or the session is refused: a node left on
the CPU would make agreement a statement about the CPU.
"""

import PyOpenColorIO as OCIO
import pytest

from ocio_codegen.addressing import enumerate_transforms
from ocio_codegen.gpu_runtime import CpuFallbackError

#: The pinned config's transforms (§spec:op-coverage).
TOTAL_TRANSFORMS = 159

#: The op each provider has no kernel for, and how many of the pinned config's
#: graphs carry it: the CUDA provider has no ``Atan``, the hue angle of every
#: ACES 2.0 view (§road:cuda-atan). Pinned, so a release that adds the kernel,
#: or a graph that reaches the op in a new transform, moves the count rather
#: than passing unnoticed.
UNPLACED = {"CUDAExecutionProvider": ("Atan", 24)}

#: The providers that run a live parameter at the default the graph stores
#: for it, whatever value the session binds: both TensorRT compilers take a
#: graph input that also carries an initializer as a constant (issue #46).
IGNORES_BOUND_DEFAULTS = frozenset(
    {"TensorrtExecutionProvider", "NvTensorRTRTXExecutionProvider"}
)


def test_every_transform_agrees_on_the_gpu(config, compile_bare, gpu_graph):
    """159 of 159, none skipped: each graph agrees, or the provider refuses
    it for the op it pins. A failure names the provider, the transform, the
    input, and both values."""
    failures = []
    refused = []
    carrying = {}
    for label, processor in enumerate_transforms(config):
        model = compile_bare(processor, label)
        carrying[label] = {node.op_type for node in model.graph.node}
        try:
            result = gpu_graph(processor, model)
        except CpuFallbackError:
            refused.append(label)
            continue
        if not result.ok:
            failures.append(f"{label}: {result}")

    provider = gpu_graph.runtime.provider_name
    assert not failures, f"on {provider}:\n" + "\n".join(failures)
    assert len(carrying) == TOTAL_TRANSFORMS
    op, count = UNPLACED.get(provider, (None, 0))
    assert refused == [label for label, ops in carrying.items() if op in ops]
    assert len(refused) == count


def test_a_live_parameter_binds_on_the_gpu(config, compile_bare, gpu_graph):
    """A graph input is bound per run (§spec:dynamic-properties), and the
    value reaches the device: one graph, swept, agrees with OCIO built at the
    swept value."""
    dynamic = OCIO.ExposureContrastTransform(style=OCIO.EXPOSURE_CONTRAST_LINEAR)
    dynamic.makeExposureDynamic()
    model = compile_bare(config.getProcessor(dynamic))

    swept = 2.5
    fixed = OCIO.ExposureContrastTransform(
        style=OCIO.EXPOSURE_CONTRAST_LINEAR, exposure=swept
    )
    result = gpu_graph(
        config.getProcessor(fixed), model, parameters={"EXPOSURE": [swept]}
    )
    provider = gpu_graph.runtime.provider_name
    if provider in IGNORES_BOUND_DEFAULTS:
        # Held strictly: a release that binds the value fails here, so the
        # exemption is removed rather than left to hide a regression.
        assert not result.ok, f"{provider} binds a live parameter; drop the exemption"
        pytest.xfail(f"issue #46: {provider} runs a live parameter at its default")
    assert result.ok, str(result)
