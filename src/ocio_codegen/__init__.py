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

``parameters`` reads a stored ONNX graph's live inputs, which the CLI's
``--onnx`` writes until the graph is retired (§spec:execution-model).
"""

from __future__ import annotations

# Assigned before the imports below because ``addressing`` and ``transpiler``
# read it back off this module to stamp an artifact's provenance.
__version__ = "0.1.0"

from collections.abc import Iterable
from typing import Any

from ocio_codegen.addressing import (
    CDL,
    DEFAULT_CONFIG,
    AddressError,
    Chain,
    Conversion,
    DisplayView,
    Exposure,
    Grade,
    Step,
    load_config,
    reference_space,
    resolve_chain,
)
from ocio_codegen.transpiler import Kernel, UnsupportedOpError, transpile

__all__ = [
    "CDL",
    "DEFAULT_CONFIG",
    "AddressError",
    "Conversion",
    "DisplayView",
    "Exposure",
    "Grade",
    "Kernel",
    "UnsupportedOpError",
    "__version__",
    "compile_chain",
    "compile_colorspaces",
    "compile_display_view",
    "parameters",
    "verify",
]


def compile_chain(steps: Iterable[Step], *, config: str = DEFAULT_CONFIG) -> Kernel:
    """Returns the kernel record for a chain of steps, in order (§spec:chain).

    Each step is a `Conversion`, a `DisplayView`, or a live `CDL` or
    `Exposure`, which the kernel takes as a launch argument at the setting the
    step authors. ``config`` is a built-in URI (``ocio://…``) or a filesystem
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
    return compile_chain([Conversion(src, dst)], config=config)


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
    loaded = load_config(config)
    src = src if src is not None else reference_space(loaded)
    return transpile(
        resolve_chain(loaded, Chain((DisplayView(src, display, view),)), uri=config)
    )


def __getattr__(name: str) -> Any:
    """Serves ``verify`` and ``parameters`` lazily.

    The oracle executes an emitted graph, which needs an ONNX runtime, and
    ``parameters`` reads one with ``onnx``. Compiling a kernel needs neither,
    and this package is not an executor (§spec:non-goals), so importing this
    module loads neither.
    """
    if name == "verify":
        from ocio_codegen.oracle import verify

        return verify
    if name == "parameters":
        from ocio_codegen.builder import parameters

        return parameters
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
