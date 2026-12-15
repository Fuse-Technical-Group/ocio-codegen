"""Every graph in the pinned config, executed on a GPU execution provider,
against the oracle (§spec:verification).

The CPU sweeps hold each graph under ONNX Runtime's CPU provider. A consumer
runs it under TensorRT, TensorRT-RTX or CUDA, which compile and fuse the same
graph each its own way, so the answer on the consumer's executor is a separate
claim. The provider is the one the environment carries: TensorRT-RTX with the
bench-rtx extra; TensorRT where its libraries load, then CUDA, with the bench
extra. Without one, every test here skips.
"""

from ocio_codegen.addressing import enumerate_transforms

#: The pinned config's transforms (§spec:op-coverage).
TOTAL_TRANSFORMS = 159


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
