"""Every graph in the pinned config, executed on a GPU execution provider,
against the oracle (§spec:verification).

The CPU sweeps hold each graph under ONNX Runtime's CPU provider. A consumer
runs it under TensorRT, TensorRT-RTX or CUDA, which compile and fuse the same
graph each its own way, so the answer on the consumer's executor is a separate
claim. The provider is the one the environment carries: TensorRT-RTX with the
bench-rtx extra; TensorRT where its libraries load, then CUDA, with the bench
extra; Core ML on macOS, with the verify extra. Without one, every test here
skips.
"""

from ocio_codegen.addressing import enumerate_transforms

#: The pinned config's transforms (§spec:op-coverage).
TOTAL_TRANSFORMS = 159


def test_every_graph_takes_the_shapes_core_ml_parses(config, compile_bare):
    """Core ML's MLProgram parser rejects two spellings ONNX Runtime's other
    providers accept: a Clip bound that is not a scalar, and a Conv that
    leaves its pads implicit while the spatial dimensions are free. Neither
    needs a Mac to check."""
    offenders = []
    for label, processor in enumerate_transforms(config):
        model = compile_bare(processor, label)
        shapes = {t.name: tuple(t.dims) for t in model.graph.initializer}
        for node in model.graph.node:
            if node.op_type == "Clip" and any(
                shapes.get(bound, ()) != () for bound in node.input[1:] if bound
            ):
                offenders.append(f"{label}: {node.name} has a bound that is not rank 0")
            if node.op_type == "Conv" and not any(
                a.name == "pads" for a in node.attribute
            ):
                offenders.append(f"{label}: {node.name} leaves its pads implicit")
    assert not offenders, "\n".join(offenders)


def test_every_transform_agrees_on_the_gpu(config, compile_bare, gpu_graph):
    """159 of 159, none skipped. A failure names the provider, the transform,
    the input, and both values."""
    failures = []
    checked = 0
    for label, processor in enumerate_transforms(config):
        result = gpu_graph(processor, compile_bare(processor, label))
        checked += 1
        if not result.ok:
            failures.append(f"{label}: {result}")

    assert not failures, f"on {gpu_graph.runtime.provider_name}:\n" + "\n".join(
        failures
    )
    assert checked == TOTAL_TRANSFORMS
