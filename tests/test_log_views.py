"""A display view rendered from each log-encoded space, against the oracle
(§spec:verification).

The whole-config sweep renders every view from the reference space, so a
view fed from a camera's log encoding is never in it. Decoding a log value
far above the camera's range overflows float32, and the render then meets
an infinite pixel the reference-space sweep never hands it. Each of the
config's log-encoded spaces is rendered here through one ACES 2.0 view.

For eleven of them OCIO answers 0 for that overflowed highlight, an artifact
of its 4x4 matrices: the alpha row multiplies an infinite channel by zero,
alpha becomes NaN, the next matrix carries the NaN into RGB, and the final
clamp turns it into 0 (issue #44, OpenColorIO issue #166). The kernel is
OCIO's own shader, so it inherits the artifact and agrees.
"""

import pytest

from ocio_codegen.addressing import resolve_display_view
from ocio_codegen.oracle import verify_kernel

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


def test_the_list_is_every_log_space_in_the_config(config):
    """A space added to or dropped from the config moves this list, so the
    sweep below cannot silently miss one."""
    spaces = {
        cs.getName() for cs in config.getColorSpaces() if cs.getEncoding() == "log"
    }
    assert spaces == set(LOG_SPACES)


@pytest.mark.usefixtures("cuda_runtime")
@pytest.mark.parametrize("space", LOG_SPACES)
def test_the_kernel_agrees(space, config, config_uri):
    resolved = resolve_display_view(config, *VIEW, src=space, uri=config_uri)
    result = verify_kernel(resolved)
    assert result.ok, str(result)
