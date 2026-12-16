"""Name the ops an OCIO processor runs (§spec:op-coverage).

One naming serves every module that names an op: the census counts ops
under it, the oracle keys its breakpoints on it, and the transpiler refuses by
it. Kept apart from the modules that read it so none of them owns it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import PyOpenColorIO as OCIO


def enum_member(value: Any, prefix: str) -> str:
    """Returns an OCIO enum member's bare name. ``str`` gives
    ``Class.MEMBER``, and the member repeats its class in the prefix callers
    drop here."""
    return str(value).rsplit(".", 1)[-1].removeprefix(prefix)


def op_name(transform: OCIO.Transform) -> str:
    """Returns one op's bare type name, without whatever distinguishes it."""
    return type(transform).__name__.removesuffix("Transform")


#: Op types whose behaviour is set by an attribute rather than by the type
#: alone, and the reading that names it. ``FixedFunction`` is two unrelated
#: transforms sharing a class — ``REC2100_SURROUND`` and
#: ``ACES_OUTPUT_TRANSFORM_20`` differ by an order of magnitude in cost and in
#: risk — so the class alone cannot say which one a report counts.
DISTINGUISHING: dict[str, Callable[[OCIO.Transform], str]] = {
    "FixedFunction": lambda transform: enum_member(
        transform.getStyle(), "FIXED_FUNCTION_"
    ),
}


def op_label(transform: OCIO.Transform) -> str:
    """Returns how this compiler names one op, everywhere it names one: the
    census's count and the oracle's breakpoint key.

    An op type with a ``DISTINGUISHING`` attribute names it; one without names
    the type alone.
    """
    op = op_name(transform)
    attribute = DISTINGUISHING.get(op)
    return f"{op}[{attribute(transform)}]" if attribute is not None else op


def op_names(processor: OCIO.Processor) -> list[str]:
    """Returns the ops a processor is built from, in order, as `op_label`
    names them."""
    return [op_label(t) for t in processor.createGroupTransform()]
