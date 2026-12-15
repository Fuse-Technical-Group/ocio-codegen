"""Artifact cost (§spec:artifact-cost).

The arithmetic of a report — the median, the winner, the refusal rows, the
provider check — runs on plain values, so it is held here in CPU-only CI. The
measurement itself needs a GPU execution provider and a CUDA device, and
skips where either is absent.
"""

import dataclasses
import importlib.util
import itertools

import pytest

from ocio_codegen import bench
from ocio_codegen.addressing import resolve_colorspaces
from ocio_codegen.cli import OK, USAGE, main

ACES_VIEW = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")

MACHINE = bench.Machine(
    device="A test device",
    kernel_runs=True,
    provider="CUDAExecutionProvider",
    onnxruntime="1.0.0",
    ocio="2.5.0",
    config="ocio://a-config",
    width=64,
    height=32,
)


class TestMedian:
    def test_runs_warmup_then_times_each_repeat(self):
        """Warm-up runs are not timed, so a first run's engine build or
        module load stays out of the figure."""
        calls = []
        ticks = itertools.count(step=0.5)
        median = bench.median_ms(
            lambda: calls.append(1), warmup=3, repeats=5, clock=lambda: next(ticks)
        )
        assert len(calls) == 8
        assert median == 500.0

    def test_is_the_median_not_the_mean(self):
        """One stalled run does not move the figure."""
        stamps = iter([0.0, 0.001, 0.0, 0.001, 0.0, 1.0])
        median = bench.median_ms(
            lambda: None, warmup=0, repeats=3, clock=lambda: next(stamps)
        )
        assert median == pytest.approx(1.0)


class TestCost:
    def test_the_cheaper_artifact_wins(self):
        assert bench.Cost("t", graph_ms=2.0, kernel_ms=0.5).faster == "kernel"
        assert bench.Cost("t", graph_ms=0.5, kernel_ms=2.0).faster == "graph"

    def test_one_artifact_has_no_winner(self):
        cost = bench.Cost("t", graph_ms=2.0, kernel_refusal="uniform 'x'")
        assert cost.faster is None


class TestRender:
    def test_names_what_moves_the_numbers(self):
        report = bench.render(MACHINE, [])
        for fact in ("A test device", "CUDAExecutionProvider", "1.0.0", "2.5.0"):
            assert fact in report
        assert "64x32" in report

    def test_a_row_per_transform_with_the_ratio(self):
        report = bench.render(MACHINE, [bench.Cost("a -> b", 2.0, 0.5)])
        (row,) = [line for line in report.splitlines() if "a -> b" in line]
        assert "2.000" in row
        assert "0.500" in row
        assert "kernel 4.0x" in row

    def test_a_refusal_is_a_row_with_its_reason(self):
        cost = bench.Cost("a -> b", graph_ms=1.0, kernel_refusal="uniform 'x'")
        report = bench.render(MACHINE, [cost])
        (row,) = [line for line in report.splitlines() if "| a -> b |" in line]
        assert "refused" in row
        assert "uniform 'x'" in report


class TestNoKernel:
    """On a machine with no CUDA device the kernel does not run, which is not
    a refusal: the compiler emitted it, and nothing here can execute it."""

    def test_measure_leaves_the_kernel_unrun(self, config, config_uri):
        resolved = resolve_colorspaces(config, "ACEScg", "ACES2065-1", uri=config_uri)
        cost = bench.measure(resolved, lambda model: 1.0, None)
        assert cost.graph_ms == 1.0
        assert cost.kernel_ms is None
        assert cost.kernel_refusal is None

    def test_the_row_says_not_run_and_the_report_says_why(self):
        machine = dataclasses.replace(MACHINE, kernel_runs=False)
        report = bench.render(machine, [bench.Cost("a -> b", graph_ms=1.0)])
        (row,) = [line for line in report.splitlines() if "| a -> b |" in line]
        assert "not run" in row
        assert "refused" not in row
        assert "no CUDA device" in report

    def test_core_ml_says_where_the_frame_lives(self):
        """Core ML reads its input from host memory, which Apple silicon
        shares with its GPU, so the report does not claim device memory."""
        machine = dataclasses.replace(
            MACHINE, kernel_runs=False, provider="CoreMLExecutionProvider"
        )
        report = bench.render(machine, [])
        assert "shares with its GPU" in report
        assert "on the device" not in report


@pytest.mark.parametrize("size", ["1920", "x1080", "0x10", "axb"])
def test_a_malformed_size_is_a_usage_error(size, capsys):
    with pytest.raises(SystemExit) as caught:
        main(["bench", "--size", size])
    assert caught.value.code == USAGE
    assert "--size" in capsys.readouterr().err


@pytest.fixture(scope="module")
def gpu():
    """Skip without a GPU execution provider or a CUDA device: the bench
    measures, and there is nothing to measure on. Either runtime counts: the
    TensorRT-RTX plugin, or onnxruntime-gpu's CUDA provider."""
    ort = pytest.importorskip("onnxruntime")
    plugin = importlib.util.find_spec("onnxruntime_ep_nv_tensorrt_rtx")
    if plugin is None and "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("no GPU execution provider for onnxruntime here")
    pytest.importorskip("cuda.bindings")
    from ocio_codegen import cuda

    try:
        cuda.device_arch()
    except Exception as exc:  # any miss means "no GPU here", not a failure
        pytest.skip(f"no usable CUDA runtime: {exc}")


@pytest.mark.usefixtures("gpu")
def test_bench_times_both_artifacts_of_one_request(tmp_path, capsys):
    """One request, end to end: both artifacts timed on the device, the
    report printed and written."""
    report = tmp_path / "cost.md"
    argv = ["bench", "--display", ACES_VIEW[0], "--view", ACES_VIEW[1]]
    assert main([*argv, "--size", "256x128", "--output", str(report)]) == OK

    written = report.read_text()
    assert written in capsys.readouterr().out
    (row,) = [line for line in written.splitlines() if ACES_VIEW[1] in line]
    assert "refused" not in row
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert float(cells[1]) > 0
    assert float(cells[2]) > 0
