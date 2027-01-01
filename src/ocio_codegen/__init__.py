"""Compile an OpenColorIO transform, or a chain of them, into a fused CUDA
kernel.

OCIO stays the authority for what a transform is; this package only changes
what can execute it (§spec:problem-statement).

The three entry points here are the whole compiling surface. Each loads a
config, resolves a chain of steps against it, and transpiles the chain into
the kernel record (§spec:cuda-kernel); the CLI wraps them rather than
duplicating them. A conversion and a display view are each a one-step chain
(§spec:chain). They hold no logic of their own, so what a kernel is worth is
settled by the modules they compose and by the oracle (§spec:verification),
not here.

``verify`` holds a kernel against OCIO's CPU processor on a CUDA device
(§spec:verification).
"""

from __future__ import annotations

from collections.abc import Iterable

from ocio_codegen._version import __version__
from ocio_codegen.addressing import (
    CDL,
    DEFAULT_CONFIG,
    AddressError,
    Chain,
    Conversion,
    DisplayView,
    Exposure,
    Grade,
    HueCurve,
    Primary,
    RGBCurve,
    Step,
    Tone,
    load_config,
    resolve_chain,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.oracle import verify
from ocio_codegen.transpiler import Kernel, UnsupportedOpError, transpile

__all__ = [
    "CDL",
    "DEFAULT_CONFIG",
    "AddressError",
    "Conversion",
    "DisplayView",
    "Exposure",
    "Grade",
    "HueCurve",
    "Kernel",
    "Primary",
    "RGBCurve",
    "Tone",
    "UnsupportedOpError",
    "__version__",
    "compile_chain",
    "compile_colorspaces",
    "compile_display_view",
    "verify",
]


def compile_chain(steps: Iterable[Step], *, config: str = DEFAULT_CONFIG) -> Kernel:
    """Returns the kernel record for a chain of steps, in order (§spec:chain).

    Each step is a `Conversion`, a `DisplayView`, or a live grading step,
    which the kernel takes as launch arguments at the setting the step
    authors: a `CDL`, an `Exposure`, or OCIO's `Primary` or `Tone` grade. A
    `RGBCurve` or `HueCurve` step is refused, naming the arrays OCIO passes
    its curve as. ``config`` is a built-in URI (``ocio://…``) or a filesystem
    path, and is recorded beside the name it resolved to.

    Raises ``AddressError`` if the loaded config cannot resolve a name or two
    steps meet in different spaces, and ``UnsupportedOpError`` if a segment
    carries what the transpiler has no path for — refused rather than
    approximated (§spec:op-coverage).
    """
    return transpile(
        resolve_chain(load_config(config), Chain(tuple(steps)), uri=config)
    )


def compile_colorspaces(src: str, dst: str, *, config: str = DEFAULT_CONFIG) -> Kernel:
    """Returns the kernel record for the transform from one color space to
    another: a one-step chain.

    ``src`` and ``dst`` may each be a color space name, an alias, or a role,
    and may name the same space. Refuses on the same terms as
    ``compile_chain``.
    """
    return transpile(resolve_colorspaces(load_config(config), src, dst, uri=config))


def compile_display_view(
    display: str,
    view: str,
    *,
    src: str | None = None,
    config: str = DEFAULT_CONFIG,
) -> Kernel:
    """Returns the kernel record for the transform from a color space to a
    display view: a one-step chain.

    ``src`` defaults to the config's reference space. Refuses on the same
    terms as ``compile_chain``.
    """
    return transpile(
        resolve_display_view(load_config(config), display, view, src=src, uri=config)
    )
