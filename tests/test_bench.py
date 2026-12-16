"""Artifact cost (§spec:artifact-cost).

The arithmetic of a report — the median, the refusal rows, the facts that
move the numbers — runs on plain values, so it is held here in CPU-only CI.
The measurement itself needs a CUDA device, and skips where none is present.
"""

import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import bench
from ocio_codegen.addressing import resolve_colorspaces
from ocio_codegen.cli import OK, USAGE, main

ACES_VIEW = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")

MACHINE = bench.Machine(
    device="A test device",
    driver="13.1",
    nvrtc="13.2",
    ocio="2.5.0",
    config="ocio://a-config",
    width=64,
    height=32,
)


class TestMedian:
    def test_runs_warmup_then_times_each_repeat(self):
        """Warm-up runs are not timed, so a first run's module load stays out
        of the figure."""
        calls = []

        def timed():
            calls.append(1)
            return float(len(calls))

        median = bench.median_ms(timed, warmup=3, repeats=5)
        assert len(calls) == 8
        assert median == 6.0

    def test_is_the_median_not_the_mean(self):
        """One stalled run does not move the figure."""
        durations = iter([1.0, 1.0, 1000.0])
        median = bench.median_ms(lambda: next(durations), warmup=0, repeats=3)
        assert median == 1.0


class TestMeasure:
    def test_a_kernel_is_timed(self, config, config_uri):
        resolved = resolve_colorspaces(config, "ACEScg", "ACES2065-1", uri=config_uri)
        cost = bench.measure(resolved, lambda kernel: 0.25)
        assert cost == bench.Cost(resolved.endpoints, kernel_ms=0.25)

    def test_a_refused_kernel_is_a_cost_carrying_the_refusal(self, built):
        curve = OCIO.GradingRGBCurveTransform(OCIO.GRADING_LOG)
        curve.makeDynamic()
        cost = bench.measure(built(curve), lambda kernel: pytest.fail("timed"))
        assert cost.kernel_ms is None
        assert "uniform" in cost.refusal


class TestRender:
    def test_names_what_moves_the_numbers(self):
        report = bench.render(MACHINE, [])
        for fact in ("A test device", "13.1", "13.2", "2.5.0", "ocio://a-config"):
            assert fact in report
        assert "64x32" in report

    def test_names_the_measure_as_gpu_time(self):
        """CUDA events bracket the launch, so the figure is the device's time
        and leaves the host's out."""
        report = bench.render(MACHINE, [bench.Cost("a -> b", kernel_ms=0.5)])
        assert "| Transform | GPU time (ms) |" in report
        assert "CUDA events" in report

    def test_a_row_per_transform_with_the_kernels_time(self):
        report = bench.render(MACHINE, [bench.Cost("a -> b", kernel_ms=0.5)])
        (row,) = [line for line in report.splitlines() if "a -> b" in line]
        cells = [cell.strip() for cell in row.strip("|").split("|")]
        assert cells == ["a -> b", "0.500"]

    def test_a_refusal_is_a_row_with_its_reason(self):
        cost = bench.Cost("a -> b", refusal="uniform 'x'")
        report = bench.render(MACHINE, [cost])
        (row,) = [line for line in report.splitlines() if "| a -> b |" in line]
        assert "refused" in row
        assert "uniform 'x'" in report


@pytest.mark.parametrize("size", ["1920", "x1080", "0x10", "axb"])
def test_a_malformed_size_is_a_usage_error(size, capsys):
    with pytest.raises(SystemExit) as caught:
        main(["bench", "--size", size])
    assert caught.value.code == USAGE
    assert "--size" in capsys.readouterr().err


def test_the_help_names_the_kernel(capsys):
    with pytest.raises(SystemExit):
        main(["bench", "--help"])
    help_text = capsys.readouterr().out
    assert "kernel" in help_text


@pytest.mark.usefixtures("cuda_runtime")
def test_the_versions_are_read_off_the_driver_and_nvrtc():
    from ocio_codegen import cuda

    for version in (cuda.driver_version(), cuda.nvrtc_version()):
        major, _, minor = version.partition(".")
        assert major.isdigit()
        assert minor.isdigit()


@pytest.mark.usefixtures("cuda_runtime")
def test_bench_times_the_kernel_of_one_request(tmp_path, capsys):
    """One request, end to end: the kernel timed on the device, the report
    printed and written."""
    report = tmp_path / "cost.md"
    argv = ["bench", "--display", ACES_VIEW[0], "--view", ACES_VIEW[1]]
    assert main([*argv, "--size", "256x128", "--output", str(report)]) == OK

    written = report.read_text()
    assert written in capsys.readouterr().out
    (row,) = [line for line in written.splitlines() if ACES_VIEW[1] in line]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert len(cells) == 2
    assert float(cells[1]) > 0
