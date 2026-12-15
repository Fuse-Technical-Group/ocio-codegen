"""A display view rendered from each log-encoded space, against the oracle
(§spec:verification).

The whole-config sweep renders every view from the reference space, so a
view fed from a camera's log encoding is never in it. Decoding a log value
far above the camera's range overflows float32, and the render then meets
an infinite pixel the reference-space sweep never hands it. Each of the
config's log-encoded spaces is rendered here through one ACES 2.0 view, by
every implementation: the graph on the CPU, the graph on a GPU execution
provider, and the kernel.

For eleven of them the graph answers 1, an overflowed highlight rendered
white, where OCIO answers 0 (issue #44). OCIO's answer is an artifact of its
4x4 matrices: the alpha row multiplies an infinite channel by zero, alpha
becomes NaN, the next matrix carries the NaN into RGB, and the final clamp
turns it into 0 (OpenColorIO issue #166). The kernel is OCIO's own shader,
so it inherits the artifact and agrees. One sample in six of those spaces
also overflows two channels at once, a matrix row computes inf - inf, and
the graph's clamp passes the NaN where OCIO's answers 0. Those are expected
failures, strictly, so a change in either implementation shows up as a pass
that has to be acknowledged rather than as silence.
"""

import pytest

from ocio_codegen import cuda
from ocio_codegen.addressing import resolve_display_view
from ocio_codegen.compiler import compile_processor
from ocio_codegen.gpu_runtime import CpuFallbackError
from ocio_codegen.oracle import verify

VIEW = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")

#: Every color space the pinned config encodes as log.
LOG_SPACES = (
    "ACEScc",
    "ACEScct",
    "ADX10",
    "ADX16",
    "Apple Log",
    "ARRI LogC3 (EI800)",
    "ARRI LogC4",
    "BMDFilm WideGamut Gen5",
    "DaVinci Intermediate WideGamut",
    "CanonLog2 CinemaGamut D55",
    "CanonLog3 CinemaGamut D55",
    "D-Log D-Gamut",
    "V-Log V-Gamut",
    "Log3G10 REDWideGamutRGB",
    "S-Log3 S-Gamut3",
    "S-Log3 S-Gamut3.Cine",
    "S-Log3 Venice S-Gamut3",
    "S-Log3 Venice S-Gamut3.Cine",
)

#: The spaces whose rendered graph answers 1, or NaN, where OCIO answers 0.
GRAPH_DISAGREES = frozenset(
    {
        "ARRI LogC3 (EI800)",
        "ARRI LogC4",
        "BMDFilm WideGamut Gen5",
        "DaVinci Intermediate WideGamut",
        "D-Log D-Gamut",
        "V-Log V-Gamut",
        "Log3G10 REDWideGamutRGB",
        "S-Log3 S-Gamut3",
        "S-Log3 S-Gamut3.Cine",
        "S-Log3 Venice S-Gamut3",
        "S-Log3 Venice S-Gamut3.Cine",
    }
)

#: Each space, with the graph's known disagreement marked.
GRAPH_CASES = [
    pytest.param(
        space,
        marks=pytest.mark.xfail(
            strict=True,
            reason="issue #44: OCIO answers 0 for an overflowed decode (OCIO #166)",
        ),
    )
    if space in GRAPH_DISAGREES
    else space
    for space in LOG_SPACES
]


@pytest.fixture(scope="module")
def rendered(config, config_uri):
    """The view rendered from a named space."""

    def render(space):
        return resolve_display_view(config, *VIEW, src=space, uri=config_uri)

    return render


def test_the_list_is_every_log_space_in_the_config(config):
    """A space added to or dropped from the config moves this list, so the
    sweep below cannot silently miss one."""
    spaces = {
        cs.getName() for cs in config.getColorSpaces() if cs.getEncoding() == "log"
    }
    assert spaces == set(LOG_SPACES)


@pytest.mark.parametrize("space", GRAPH_CASES)
def test_the_graph_agrees_on_the_cpu(space, rendered):
    result = verify(rendered(space))
    assert result.ok, str(result)


@pytest.mark.parametrize("space", GRAPH_CASES)
def test_the_graph_agrees_on_the_gpu(space, rendered, gpu_graph):
    resolved = rendered(space)
    try:
        result = gpu_graph(resolved.processor, compile_processor(resolved))
    except CpuFallbackError:
        # Every ACES 2.0 view carries an op the CUDA provider has no kernel
        # for, and test_gpu_graph pins that refusal.
        pytest.skip(f"{gpu_graph.runtime.provider_name} cannot place this view")
    assert result.ok, f"on {gpu_graph.runtime.provider_name}: {result}"


@pytest.mark.usefixtures("cuda_runtime")
@pytest.mark.parametrize("space", LOG_SPACES)
def test_the_kernel_agrees(space, rendered):
    result = cuda.verify(rendered(space))
    assert result.ok, str(result)
