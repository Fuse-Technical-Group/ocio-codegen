"""Compile an OpenColorIO transform into a fused CUDA kernel.

OCIO stays the authority for what a transform is; this package only changes
what can execute it (§spec:problem-statement).

The two entry points here are the whole compiling surface. Each loads a config,
resolves a request against it, and transpiles the processor OCIO returns into
the kernel record (§spec:cuda-kernel); the CLI wraps them rather than
duplicating them. They hold no logic of their own, so what a kernel is worth is
settled by the modules they compose and by the oracle (§spec:verification), not
here.

``parameters`` reads a stored ONNX graph's live inputs, which the CLI's
``--onnx`` writes until the graph is retired (§spec:execution-model).
"""

from __future__ import annotations

# Assigned before the imports below because ``addressing`` and ``transpiler``
# read it back off this module to stamp an artifact's provenance.
__version__ = "0.1.0"

from typing import Any

from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    AddressError,
    load_config,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.transpiler import Kernel, UnsupportedOpError, transpile

__all__ = [
    "DEFAULT_CONFIG",
    "AddressError",
    "Kernel",
    "UnsupportedOpError",
    "__version__",
    "compile_colorspaces",
    "compile_display_view",
    "parameters",
    "verify",
]


def compile_colorspaces(
    src: str, dst: str, *, config: str = DEFAULT_CONFIG, exposure: bool = False
) -> Kernel:
    """Returns the kernel record for the transform from one color space to
    another.

    ``src`` and ``dst`` may each be a color space name, an alias, or a role,
    and may name the same space. ``config`` is a built-in URI (``ocio://…``)
    or a filesystem path, and is recorded beside the name it resolved to.
    ``exposure`` leads the transform with a live linear exposure, taken as the
    ``stops`` argument (§spec:exposed-render).

    Raises ``AddressError`` if the loaded config cannot resolve a name, and
    ``UnsupportedOpError`` if the transform carries what the transpiler has
    no path for — refused rather than approximated (§spec:op-coverage).
    """
    loaded = load_config(config)
    return transpile(
        resolve_colorspaces(loaded, src, dst, uri=config, exposure=exposure)
    )


def compile_display_view(
    display: str,
    view: str,
    *,
    src: str | None = None,
    config: str = DEFAULT_CONFIG,
    grade: str | None = None,
    exposure: bool = False,
) -> Kernel:
    """Returns the kernel record for the transform from a color space to a
    display view.

    ``src`` defaults to the config's reference space. ``grade`` names an ASC
    CDL style (``"ASC"``) for a render led by a live grade in ``src``, taken as
    the ``g`` argument (§spec:graded-render). ``exposure`` leads the render,
    and any grade, with a live linear exposure (§spec:exposed-render). Refuses
    on the same terms as ``compile_colorspaces``.
    """
    loaded = load_config(config)
    return transpile(
        resolve_display_view(
            loaded,
            display,
            view,
            src=src,
            uri=config,
            grade=grade,
            exposure=exposure,
        )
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
