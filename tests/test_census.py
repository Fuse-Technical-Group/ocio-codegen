"""The coverage report (§spec:op-coverage, §road:coverage-report).

The census exists to be quoted, so its numbers are pinned here: a change in
what OCIO ships, or in what the transpiler carries, moves them and says so.
Its verdict per transform is the transpiler's own refusal rather than a list
of supported ops kept beside it, because a second list drifts.
"""

import pytest

from ocio_codegen import census
from ocio_codegen.addressing import DEFAULT_CONFIG, load_config

#: Measured across the pinned config (§spec:op-coverage). ``FixedFunction``
#: appears as its two styles, which is what ``op_label`` names.
#:
#: These are the ops OCIO's renderer runs, not the ops the config declares:
#: every processor is optimized before it leaves ``addressing``, so the
#: kernel and the oracle read one list (§spec:verification). The declared
#: list holds 284 matrices — a display view's adjacent pair composes, and OCIO
#: folds it.
OP_CENSUS = {
    "Matrix": 186,
    "Range": 52,
    "Lut1D": 40,
    "Exponent": 26,
    "ExponentWithLinear": 24,
    "LogCamera": 24,
    "FixedFunction[ACES_OUTPUT_TRANSFORM_20]": 24,
    "FixedFunction[REC2100_SURROUND]": 5,
    "Log": 4,
}
TOTAL_TRANSFORMS = 159

#: The transpiler carries every transform in the pinned config, so the census
#: refuses nothing (§spec:op-coverage). Pinned at zero rather than dropped: an
#: OCIO release whose shader the transpiler cannot carry raises it, which is
#: the change this report exists to surface.
REFUSED_TRANSFORMS = 0

#: OCIO's own GPU path bakes a sampled texture for 48 transforms: 40 carry a
#: ``Lut1D``, and the other eight are closed-form ops OCIO's shader samples
#: anyway.
NEEDS_LUT = 48

#: The test config's transforms: its four spaces against the reference both
#: ways, and its one view.
DYNAMIC_TRANSFORMS = 7

#: The test config's dynamic RGB curve, which OCIO passes as array uniforms
#: the transpiler refuses by name (§spec:dynamic-properties).
CURVE_UNIFORM = "uniform 'ocio_grading_rgbcurve_knots' (an array, which a curve passes)"


@pytest.fixture(scope="module")
def taken(config):
    return census.take(config, DEFAULT_CONFIG)


@pytest.fixture(scope="module")
def dynamic(dynamic_config):
    return census.take(load_config(dynamic_config), dynamic_config)


def test_the_op_census_is_the_number_the_specification_quotes(taken):
    assert dict(taken.ops) == OP_CENSUS
    assert taken.total == TOTAL_TRANSFORMS


def test_the_lut_partition_is_ocios_own(taken):
    """Where OCIO itself bakes a sampled texture. No transform in this config
    needs a 3D one."""
    assert len(taken.needs_lut) == NEEDS_LUT
    assert [entry for entry in taken.needs_lut if entry[2]] == []


def test_the_pinned_config_transpiles_whole(taken):
    assert taken.refusals == []
    assert len(taken.refusals) == REFUSED_TRANSFORMS


def test_a_refusal_names_what_the_transpiler_names(dynamic):
    """The verdict is the transpiler's: each refused transform carries every
    blocker its refusal names, and the rest of the config transpiles."""
    assert dynamic.total == DYNAMIC_TRANSFORMS
    assert [label for label, _ in dynamic.refusals] == [
        "curved -> ref",
        "ref -> curved",
    ]
    for _, blockers in dynamic.refusals:
        assert CURVE_UNIFORM in blockers


def test_refusals_group_by_blocker(dynamic):
    """A transform carrying two blockers counts under both, so the counts sum
    above the number of refused transforms."""
    assert dict(census.group_by_blocker(dynamic.refusals))[CURVE_UNIFORM] == 2
    assert census.group_by_blocker([("both", ["A", "B"]), ("one", ["A"])]) == [
        ("A", 2),
        ("B", 1),
    ]


def test_the_report_is_returned_rather_than_printed(taken, capsys):
    """The library renders the report and the CLI prints it, so a caller
    without standard output still reads it (§spec:architecture)."""
    rendered = census.render(taken)
    assert capsys.readouterr().out == ""
    assert f"transforms measured: {TOTAL_TRANSFORMS}" in rendered
    assert f"transpiled: {TOTAL_TRANSFORMS}/{TOTAL_TRANSFORMS}" in rendered
    assert f"refused: {REFUSED_TRANSFORMS}/{TOTAL_TRANSFORMS}" in rendered
    for op in OP_CENSUS:
        assert op in rendered


def test_the_report_names_each_refused_transform_and_its_blocker(dynamic):
    rendered = census.render(dynamic)
    assert f"refused: 2/{DYNAMIC_TRANSFORMS}" in rendered
    (line,) = [line for line in rendered.splitlines() if "curved -> ref:" in line]
    assert CURVE_UNIFORM in line
