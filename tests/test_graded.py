"""A CDL step ahead of a display render (§spec:graded-render).

A camera's look travels beside its pictures as ten numbers that change while
the show runs, so the grade cannot be part of a processor OCIO optimizes: at
its identity OCIO folds it away, and at any other value it bakes the numbers
in. A chain places the grade as a step instead, and the kernel takes it as a
by-value argument. The kernel is held against OCIO's own CPU processor for the
whole chain at several grades, so the claim is about one artifact across the
knob's range rather than one setting of it.
"""

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import compile_chain, cuda, transpiler
from ocio_codegen.addressing import (
    CDL,
    IDENTITY_GRADE,
    Chain,
    DisplayView,
    Grade,
    resolve_chain,
)
from ocio_codegen.compiler import op_names
from ocio_codegen.oracle import cpu_reference, lattice, verify_kernel

#: A camera's log encoding into the ACES 2.0 SDR render: the transform a graded
#: camera feed is put on a monitor with.
SOURCE = "Log3G10 REDWideGamutRGB"
DISPLAY = "Rec.1886 Rec.709 - Display"
VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: Grades a colourist reaches for: every channel different from every other,
#: a lift and a crush, a power either side of one, and saturation both ways.
GRADES = (
    IDENTITY_GRADE,
    Grade(slope=(1.2, 1.0, 0.9), offset=(0.0, 0.0, 0.0), power=(1.0, 1.0, 1.0)),
    Grade(
        slope=(1.1, 0.95, 0.8),
        offset=(0.02, 0.0, -0.03),
        power=(1.2, 1.0, 0.85),
        saturation=1.25,
    ),
    Grade(saturation=0.0),
)

STEPS = (CDL(), DisplayView(SOURCE, DISPLAY, VIEW))


@pytest.fixture(scope="module")
def graded(config, config_uri):
    return resolve_chain(config, Chain(STEPS), uri=config_uri)


def test_the_reference_leads_with_the_grade(graded):
    """At a grade off its identity the reference runs a CDL first."""
    assert op_names(graded.reference((GRADES[2],)))[0] == "CDL"


@pytest.mark.parametrize("grade", GRADES[1:], ids=range(1, len(GRADES)))
def test_a_grade_moves_the_picture(graded, grade):
    """The knob is wired: the reference at a grade differs from the identity's,
    so a kernel ignoring its argument could not track it."""
    samples = lattice(graded.processor)
    assert not np.allclose(
        cpu_reference(graded.reference((grade,)), samples),
        cpu_reference(graded.reference((IDENTITY_GRADE,)), samples),
    )


def test_the_public_entry_point_takes_the_grade():
    kernel = compile_chain(STEPS)
    assert [a.name for a in kernel.arguments] == ["g"]


class TestKernelSource:
    def test_graded_entry_points_replace_the_plain_ones(self, graded):
        """A consumer launching the plain entry on a graded kernel fails to
        find it, rather than running it with an argument missing."""
        source = transpiler.transpile(graded).code
        assert "apply_cdl_f32" in source
        assert "apply_cdl_f16" in source
        assert "void apply_f32(" not in source

    def test_the_grade_is_in_the_header(self, graded):
        source = transpiler.transpile(graded).code
        header = "// ocio_codegen.arguments: Grade g = 1 1 1 0 0 0 1 1 1 1 (cdl ASC)\n"
        assert header in source

    def test_the_record_names_the_grade_style(self, graded):
        """Two CDL styles clamp differently, so a stored kernel says which it
        applies."""
        (argument,) = transpiler.transpile(graded).arguments
        assert argument.style == "ASC"

    def test_compiles_without_a_device(self, graded):
        cuda.compile_ptx(transpiler.transpile(graded).code, "compute_75")


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    @pytest.mark.parametrize("grade", GRADES, ids=range(len(GRADES)))
    def test_the_kernel_tracks_ocio_across_grades(self, graded, grade):
        result = verify_kernel(graded, settings=(grade,))
        assert result.ok, str(result)

    def test_the_half_entry_tracks_the_float_one(self, graded):
        kernel = transpiler.transpile(graded)
        samples = lattice(graded.processor)
        settings = (GRADES[2],)
        f32 = cuda.run_kernel(kernel, samples, settings=settings)
        f16 = cuda.run_kernel(kernel, samples, precision="f16", settings=settings)
        assert np.isfinite(f16).all()
        assert np.abs(f16 - f32).max() < 1e-2


def test_grade_values_match_ocio_setters():
    """The dataclass hands OCIO exactly the ten numbers it holds."""
    grade = GRADES[2]
    transform = grade.transform("ASC")
    assert transform.getStyle() == OCIO.CDL_ASC
    np.testing.assert_allclose(transform.getSlope(), grade.slope)
    np.testing.assert_allclose(transform.getOffset(), grade.offset)
    np.testing.assert_allclose(transform.getPower(), grade.power)
    assert transform.getSat() == pytest.approx(grade.saturation)
