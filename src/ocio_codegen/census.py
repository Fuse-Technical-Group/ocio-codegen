"""Measure a config's coverage: the ops OCIO runs, and whether the kernel
carries each transform (§spec:op-coverage, §road:coverage-report).

Walks every color space in both directions against the reference, plus every
display view, and reports three things:

- the op census — which op types OCIO runs, and how often
- the LUT partition — which transforms OCIO cannot express analytically and
  bakes into a sampled texture instead
- the transpiler's verdict per transform, naming each blocker where it
  refuses

The verdict is the transpiler's own refusal, taken by transpiling, rather
than a list of supported ops kept here. A private list drifts the moment the
transpiler learns or loses something, and the op list stays in the report so
an op a new OCIO release adds shows up there before a consumer meets it as a
refusal.

Reachable as ``ocio-codegen census``, which prints what `render` returns.

Note: this reports *coverage*, not correctness. Holding each kernel against
OCIO's CPU processor is ``ocio-codegen verify`` (§spec:verification).
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Iterable

import PyOpenColorIO as OCIO

from ocio_codegen import transpiler
from ocio_codegen.addressing import enumerate_requests, op_label, reference_space

#: How many refusals the report lists before summarising the rest.
LISTED = 10


@dataclasses.dataclass(frozen=True)
class Census:
    """What one config asks of the compiler.

    ``refusals`` holds each transform the transpiler refuses, under its
    label, with the blockers its refusal names.
    """

    uri: str
    reference: str
    total: int
    ops: collections.Counter[str]
    refusals: list[tuple[str, tuple[str, ...]]]
    needs_lut: list[tuple[str, int, int]]


def sampled_textures(processor) -> tuple[int, int]:
    """Returns the ``(1D, 3D)`` texture counts OCIO itself needs for this
    transform.

    Non-zero means OCIO could not express those ops analytically and baked
    them into a lattice — the honest measure of where a LUT is unavoidable,
    taken from OCIO's own GPU partition rather than assumed.
    """
    gpu = processor.getDefaultGPUProcessor()
    desc = OCIO.GpuShaderDesc.CreateShaderDesc(language=OCIO.GPU_LANGUAGE_GLSL_4_0)
    gpu.extractGpuShaderInfo(desc)
    return len(list(desc.getTextures())), len(list(desc.get3DTextures()))


def take(config, uri: str) -> Census:
    """Returns the census of one config."""
    reference = reference_space(config)
    ops: collections.Counter[str] = collections.Counter()
    refusals: list[tuple[str, tuple[str, ...]]] = []
    needs_lut: list[tuple[str, int, int]] = []
    total = 0

    for label, resolved in enumerate_requests(config, reference, uri=uri):
        total += 1
        processor = resolved.processor
        ops.update(op_label(t) for t in processor.createGroupTransform())

        try:
            transpiler.transpile(resolved)
        except transpiler.UnsupportedOpError as refusal:
            refusals.append((label, refusal.blockers))

        n1d, n3d = sampled_textures(processor)
        if n1d or n3d:
            needs_lut.append((label, n1d, n3d))

    return Census(
        uri=uri,
        reference=reference,
        total=total,
        ops=ops,
        refusals=refusals,
        needs_lut=needs_lut,
    )


def group_by_blocker(
    refusals: Iterable[tuple[str, Iterable[str]]],
) -> list[tuple[str, int]]:
    """Returns the refused transforms per blocker, commonest first.

    A transform carrying two blockers counts under both, so these sum above
    the number of refused transforms. That is the useful reading: a consumer
    asks what is blocking them, not how the blame divides.
    """
    counts: collections.Counter[str] = collections.Counter()
    for _, blockers in refusals:
        counts.update(blockers)
    return counts.most_common()


def render(measured: Census) -> str:
    """Returns the census as the report the CLI prints."""
    lines = [
        f"config:    {measured.uri}",
        f"reference: {measured.reference}",
        f"transforms measured: {measured.total}",
        "",
        f"op census ({len(measured.ops)} distinct types)",
    ]
    lines += [f"  {count:5d}  {op}" for op, count in measured.ops.most_common()]

    lut3d = sum(1 for _, _, n3d in measured.needs_lut if n3d)
    refused = len(measured.refusals)
    lines += [
        "",
        f"needs a sampled LUT: {len(measured.needs_lut)}/{measured.total}  "
        f"(3D LUT: {lut3d})",
        "",
        f"transpiled: {measured.total - refused}/{measured.total}",
        f"refused: {refused}/{measured.total}, by blocker "
        "(a transform may carry more than one)",
    ]
    lines += [
        f"  {count:5d}  {blocker}"
        for blocker, count in group_by_blocker(measured.refusals)
    ]

    if measured.refusals:
        lines.append("")
    lines += [
        f"  {label}: {', '.join(blockers)}"
        for label, blockers in measured.refusals[:LISTED]
    ]
    if refused > LISTED:
        lines.append(f"  ... and {refused - LISTED} more")
    return "\n".join(lines) + "\n"
