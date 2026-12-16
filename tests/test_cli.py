"""The command line (§spec:op-coverage).

The section's integration surface, and its acceptance test: a named pair
compiles and agrees with the CPU processor, and the whole pinned config
partitions with nothing skipped and nothing refused.

The refusal path is exercised against a config written here rather than
against the pinned one, which no longer carries an op this compiler will not
emit. That is the point of a separate exit code — a caller scripting this
tells "that transform does not exist" from "this compiler will not emit it" —
so it is held on the arbitrary config the boundary exists for.

Driven through ``main`` rather than through a subprocess, so a failure lands
as a traceback in the test rather than as an exit code and a blob of text. One
test still writes and reloads a real file, because that is the part a caller
actually consumes.
"""

import importlib.metadata
import json
import pathlib
import re

import pytest

from ocio_codegen.addressing import DEFAULT_CONFIG
from ocio_codegen.cli import (
    CANNOT_RESOLVE,
    FAILED,
    OK,
    USAGE,
    WILL_NOT_EMIT,
    main,
)

#: The pair §spec:verification names.
PAIR = ("Log3G10 REDWideGamutRGB", "ACES2065-1")

#: The heaviest transform the command emits: an ACES 2.0 display render.
ACES_VIEW = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")

#: A closed-form display view.
OPEN_VIEW = ("sRGB - Display", "Un-tone-mapped")

#: An HLG display view, which reaches a display through `REC2100_SURROUND`.
HLG_VIEW = ("Rec.2100-HLG - Display", "Video (colorimetric)")

#: The partition ``verify`` reproduces: every one of the 159 kernels
#: transpiles and agrees with the CPU processor (§spec:op-coverage).
VERIFIED = 159
REFUSED = 0
TOTAL = 159


@pytest.fixture
def out(tmp_path):
    """Where a test's kernel is written."""
    return str(tmp_path / "kernel.cu")


def test_the_console_script_points_at_this_entry_point():
    (script,) = [
        entry
        for entry in importlib.metadata.entry_points(group="console_scripts")
        if entry.name == "ocio-codegen"
    ]
    assert script.load() is main


@pytest.mark.parametrize(("display", "view"), (OPEN_VIEW, HLG_VIEW))
def test_compile_takes_a_display_view(display, view, out):
    """The HLG view is here because a consumer asking for HLG output used to
    meet a refusal naming `REC2100_SURROUND` (§spec:op-coverage)."""
    assert main(["compile", "--display", display, "--view", view, "--cuda", out]) == OK
    assert f"{display} / {view}\n" in pathlib.Path(out).read_text()


def test_compile_takes_a_config(out):
    argv = ["compile", "--from", PAIR[0], "--to", PAIR[1], "--cuda", out]
    assert main([*argv, "--config", DEFAULT_CONFIG]) == OK
    assert f"// ocio_codegen.config.uri: {DEFAULT_CONFIG}\n" in (
        pathlib.Path(out).read_text()
    )


def test_compile_takes_no_onnx_option(out, capsys):
    """The compiler emits the kernel alone (§spec:execution-model)."""
    with pytest.raises(SystemExit) as caught:
        main(
            [
                "compile",
                "--from",
                PAIR[0],
                "--to",
                PAIR[1],
                "--cuda",
                out,
                "--onnx",
                out,
            ]
        )
    assert caught.value.code == USAGE
    assert "unrecognized arguments: --onnx" in capsys.readouterr().err


def test_compile_writes_the_kernel_alone(tmp_path, capsys):
    """The kernel is the compiler's one artifact (§spec:execution-model), so
    a request writes the kernel and nothing beside it."""
    kernel = tmp_path / "kernel.cu"
    argv = ["compile", "--display", ACES_VIEW[0], "--view", ACES_VIEW[1]]
    assert main([*argv, "--cuda", str(kernel)]) == OK

    assert 'extern "C"' in kernel.read_text()
    assert [path.name for path in tmp_path.iterdir()] == ["kernel.cu"]
    assert capsys.readouterr().out.splitlines() == [f"wrote {kernel}"]


def test_compile_writes_a_kernel_whose_header_keys_name_the_package(tmp_path):
    """The section's Verify: a stored kernel says what it was compiled from,
    under keys that name the tool that wrote it (§spec:cuda-kernel)."""
    kernel = tmp_path / "out.cu"
    argv = ["compile", "--from", PAIR[0], "--to", PAIR[1], "--cuda", str(kernel)]
    assert main(argv) == OK

    keys = re.findall(r"^// (\S+): ", kernel.read_text(), flags=re.M)
    assert keys
    assert all(key.startswith("ocio_codegen.") for key in keys)
    assert f"// ocio_codegen.source: {PAIR[0]}\n" in kernel.read_text()
    assert f"// ocio_codegen.target: {PAIR[1]}\n" in kernel.read_text()


@pytest.mark.usefixtures("cuda_runtime")
def test_compile_verifies_the_kernel(tmp_path, capsys):
    """``--verify`` holds the kernel against OCIO before writing it."""
    kernel = tmp_path / "kernel.cu"
    argv = ["compile", "--display", HLG_VIEW[0], "--view", HLG_VIEW[1]]
    assert main([*argv, "--cuda", str(kernel), "--verify"]) == OK

    out = capsys.readouterr().out
    assert "kernel verified" in out
    assert kernel.exists()


def test_compile_verify_without_a_device_fails_and_writes_nothing(
    tmp_path, monkeypatch, capsys
):
    """``--verify`` on a machine that cannot execute the kernel fails with
    the reason, by the same rule the sweep reads."""
    from ocio_codegen import cuda

    def no_device(*args, **kwargs):
        raise RuntimeError("no CUDA device here")

    monkeypatch.setattr(cuda, "device_arch", no_device)
    kernel = tmp_path / "kernel.cu"
    argv = ["compile", "--from", PAIR[0], "--to", PAIR[1]]
    assert main([*argv, "--cuda", str(kernel), "--verify"]) == FAILED
    assert "no CUDA device here" in capsys.readouterr().err
    assert not kernel.exists()


def test_an_untranspilable_shader_refuses_the_kernel_and_writes_nothing(
    dynamic_config, tmp_path, capsys
):
    """A dynamic curve reaches the shader as arrays, which the transpiler
    refuses by name, and the kernel does not land."""
    kernel = tmp_path / "kernel.cu"
    argv = ["compile", "--from", "linear", "--to", "curved"]
    argv += ["--config", dynamic_config, "--cuda", str(kernel)]
    assert main(argv) == WILL_NOT_EMIT

    err = capsys.readouterr().err
    assert "uniform 'ocio_grading_rgbcurve_knots' (an array" in err
    assert "Traceback" not in err
    assert not kernel.exists()


@pytest.mark.usefixtures("cuda_runtime")
def test_compile_verifies_a_configs_dynamic_property(dynamic_config, tmp_path, capsys):
    """The section's Verify: a config declaring its exposure dynamic compiles
    to a kernel listing ``EXPOSURE`` at the config's value, and the kernel
    agrees with OCIO there and at +2 stops (§spec:dynamic-properties)."""
    kernel = tmp_path / "exposed.cu"
    argv = ["compile", "--from", "linear", "--to", "exposed"]
    argv += ["--config", dynamic_config, "--cuda", str(kernel), "--verify"]
    assert main(argv) == OK

    out = capsys.readouterr().out
    assert "FAILED" not in out
    assert "kernel verified at the authored settings" in out
    assert "kernel verified at EXPOSURE=2:" in out
    assert (
        "// ocio_codegen.arguments: float ocio_exposure_contrast_exposureVal "
        "= 0.5 (EXPOSURE)\n"
    ) in kernel.read_text()


@pytest.mark.usefixtures("cuda_runtime")
def test_a_display_view_carrying_the_aces_output_transform_verifies(tmp_path, capsys):
    """The heaviest transform the command emits, checked with ``--verify``
    because the op is the image's look: a kernel that writes but disagrees is
    the failure worth catching here."""
    kernel = tmp_path / "aces.cu"
    argv = ["compile", "--display", ACES_VIEW[0], "--view", ACES_VIEW[1]]
    assert main([*argv, "--cuda", str(kernel), "--verify"]) == OK
    assert "kernel verified: 0 of" in capsys.readouterr().out
    assert ACES_VIEW[1] in kernel.read_text()


def test_an_unresolvable_name_exits_differently_from_a_refusal(out, capsys):
    code = main(
        ["compile", "--from", "Not A Color Space", "--to", "ACEScg", "--cuda", out]
    )
    assert code == CANNOT_RESOLVE != WILL_NOT_EMIT
    err = capsys.readouterr().err
    assert "not in config" in err
    assert "Traceback" not in err


def test_an_unloadable_config_is_refused_without_a_traceback(out, capsys):
    code = main(
        [
            "compile",
            "--from",
            PAIR[0],
            "--to",
            PAIR[1],
            "--cuda",
            out,
            "--config",
            "ocio://default",
        ]
    )
    assert code == CANNOT_RESOLVE
    assert "Traceback" not in capsys.readouterr().err


#: A config carrying two of the curve-shaped grading families, which are
#: deferred rather than emitted (§spec:dynamic-properties). Written here
#: because a deferral a caller cannot see the edge of is indistinguishable
#: from a wrong answer, so the surface it is held on is the command.
#: `GradingHueCurve` needs profile version 2.5.
CONFIG_WITH_GRADING_CURVES = """ocio_profile_version: 2.5
roles:
  default: ref
  reference: ref
colorspaces:
  - !<ColorSpace>
    name: ref
  - !<ColorSpace>
    name: graded
    from_scene_reference: !<GroupTransform>
      children:
        - !<GradingRGBCurveTransform>
          style: log
          red: {control_points: [0, 0, 0.5, 0.6, 1, 1]}
        - !<GradingHueCurveTransform>
          style: log
          hue_hue: {control_points: [0, 0.1, 0.5, 0.5, 1, 1]}
"""

#: What that config's refusal names, in the order the ops appear.
GRADING_CURVES = ("GradingRGBCurve", "GradingHueCurve")


@pytest.fixture
def config_with_grading_curves(tmp_path):
    path = tmp_path / "curves.ocio"
    path.write_text(CONFIG_WITH_GRADING_CURVES)
    return str(path)


def test_a_grading_curve_is_refused_by_name_and_writes_nothing(
    config_with_grading_curves, out, capsys
):
    """The deferral, from the surface a consumer reaches it on: every family
    that blocked the compile is named, by the exit code any unimplemented op
    leaves by, and no kernel reaches the output path — a refusal is not a
    partial answer."""
    code = main(
        [
            "compile",
            "--from",
            "ref",
            "--to",
            "graded",
            "--cuda",
            out,
            "--config",
            config_with_grading_curves,
        ]
    )
    assert code == WILL_NOT_EMIT

    err = capsys.readouterr().err
    for op in GRADING_CURVES:
        assert op in err
    assert "Traceback" not in err
    assert not pathlib.Path(out).exists()


def test_the_census_names_the_grading_curves_a_config_runs(
    config_with_grading_curves, capsys
):
    """The other reading of the same config: a consumer asks what it needs,
    and the report names both curve families among the ops OCIO runs and
    refuses each transform carrying them, as the compile does
    (§spec:op-coverage)."""
    assert main(["census", "--config", config_with_grading_curves]) == OK
    printed = capsys.readouterr().out
    assert "transforms measured: 2" in printed
    assert "refused: 2/2" in printed
    for op in GRADING_CURVES:
        assert op in printed


def test_the_census_names_what_blocks_a_dynamic_curve(dynamic_config, capsys):
    """A dynamic curve reaches the shader as arrays, which the transpiler
    refuses, and the census names the uniform under each transform it
    blocks."""
    assert main(["census", "--config", dynamic_config]) == OK
    printed = capsys.readouterr().out
    assert "refused: 2/7" in printed
    assert "curved -> ref: " in printed
    assert "uniform 'ocio_grading_rgbcurve_knots' (an array" in printed


#: A config whose transform is non-finite over the whole lattice. A NaN
#: coefficient in a declared matrix is one step from an arbitrary config, and
#: the kernel reproduces it faithfully, so every sample is matched by class
#: and none is held against the tolerance.
CONFIG_WITH_A_NON_FINITE_TRANSFORM = """ocio_profile_version: 2
roles:
  default: ref
  reference: ref
colorspaces:
  - !<ColorSpace>
    name: ref
  - !<ColorSpace>
    name: nonfinite
    from_scene_reference: !<MatrixTransform>
      matrix: [.nan, 0, 0, 0, 0, .nan, 0, 0, 0, 0, .nan, 0, 0, 0, 0, 1]
"""


@pytest.fixture
def config_with_a_non_finite_transform(tmp_path):
    path = tmp_path / "nonfinite.ocio"
    path.write_text(CONFIG_WITH_A_NON_FINITE_TRANSFORM)
    return str(path)


@pytest.mark.usefixtures("cuda_runtime")
def test_compile_verify_refuses_to_certify_a_kernel_on_no_evidence(
    config_with_a_non_finite_transform, tmp_path, capsys
):
    """A verified kernel needs at least one finite sample compared, so a
    reference that is non-finite across the whole lattice certifies nothing,
    and the kernel does not land (§spec:evidence-floor)."""
    kernel = tmp_path / "kernel.cu"
    code = main(
        [
            "compile",
            "--from",
            "nonfinite",
            "--to",
            "ref",
            "--cuda",
            str(kernel),
            "--config",
            config_with_a_non_finite_transform,
            "--verify",
        ]
    )
    assert code == FAILED

    printed = capsys.readouterr().out
    assert printed.startswith("kernel FAILED:")
    assert "no finite sample" in printed
    assert not kernel.exists()


#: A config that parses but names a LUT that is not there. OCIO resolves a
#: `FileTransform` lazily, at getProcessor rather than at load, so this is the
#: refusal that escapes if only load_config is guarded.
CONFIG_WITH_A_MISSING_LUT = """ocio_profile_version: 2
search_path: luts
roles:
  default: ref
  reference: ref
colorspaces:
  - !<ColorSpace>
    name: ref
  - !<ColorSpace>
    name: broken
    from_scene_reference: !<FileTransform> {src: absent.spi1d}
"""


@pytest.fixture
def config_with_a_missing_lut(tmp_path):
    path = tmp_path / "broken.ocio"
    path.write_text(CONFIG_WITH_A_MISSING_LUT)
    return str(path)


def test_a_config_naming_a_missing_lut_is_refused_without_a_traceback(
    config_with_a_missing_lut, out, capsys
):
    code = main(
        [
            "compile",
            "--from",
            "broken",
            "--to",
            "ref",
            "--cuda",
            out,
            "--config",
            config_with_a_missing_lut,
        ]
    )
    assert code == CANNOT_RESOLVE
    err = capsys.readouterr().err
    assert "cannot build a processor" in err
    assert "Traceback" not in err


def test_an_unwritable_output_path_is_refused_without_a_traceback(tmp_path, capsys):
    missing = str(tmp_path / "no-such-directory" / "kernel.cu")
    code = main(["compile", "--from", PAIR[0], "--to", PAIR[1], "--cuda", missing])
    assert code == FAILED
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--from", PAIR[0]],
        ["--from", PAIR[0], "--to", PAIR[1], "--display", "sRGB - Display"],
    ],
)
def test_the_two_forms_are_mutually_exclusive_and_one_is_required(argv, out, capsys):
    with pytest.raises(SystemExit) as caught:
        main(["compile", *argv, "--cuda", out])
    assert caught.value.code == USAGE
    assert "usage:" in capsys.readouterr().err


def test_a_half_stated_form_says_which_half_is_missing(out, capsys):
    with pytest.raises(SystemExit):
        main(["compile", "--display", "sRGB - Display", "--cuda", out])
    assert "--view" in capsys.readouterr().err


def test_compile_needs_somewhere_to_write(capsys):
    """A request naming no path is a usage error that names the option."""
    with pytest.raises(SystemExit) as caught:
        main(["compile", "--from", PAIR[0], "--to", PAIR[1]])
    assert caught.value.code == USAGE
    err = capsys.readouterr().err
    (error,) = [line for line in err.splitlines() if "error:" in line]
    assert "--cuda" in error


@pytest.mark.parametrize("flag", ["-o", "--output"])
def test_compile_names_the_kernel_by_its_format(flag, out):
    """The kernel's option names its format."""
    with pytest.raises(SystemExit) as caught:
        main(["compile", "--from", PAIR[0], "--to", PAIR[1], flag, out])
    assert caught.value.code == USAGE


def buckets(printed):
    """The partition, read back off the summary the command printed."""
    found = re.findall(r"^(\w+): +(\d+)$", printed, flags=re.MULTILINE)
    return {label: int(count) for label, count in found}


@pytest.mark.usefixtures("cuda_runtime")
def test_verify_partitions_the_whole_config_with_nothing_skipped(capsys):
    """The section's acceptance test. Every one of the 159 kernels lands in
    exactly one bucket, and the identity is printed rather than assumed —
    ``skipped`` is what a transform quietly dropped from the sweep shows up
    as, and it is the one failure the sweep cannot report any other way."""
    assert main(["verify"]) == OK
    printed = capsys.readouterr().out

    assert buckets(printed) == {
        "verified": VERIFIED,
        "refused": REFUSED,
        "failed": 0,
        "skipped": 0,
        "total": TOTAL,
    }
    assert VERIFIED == TOTAL

    assert "refused, by blocker" not in printed
    # One number the test reads: the widest deviation over its bound, at the
    # transform and settings where it fell.
    assert re.search(r"^worst: [0-9.e+-]+x tolerance at \S", printed, re.MULTILINE)
    assert "max abs" not in printed


@pytest.mark.usefixtures("cuda_runtime")
def test_verify_holds_each_kernel_at_its_settings_and_names_refusals(
    dynamic_config, capsys
):
    """A config's dynamic exposure is held at its value and off it, and a
    dynamic curve is refused naming what blocks it: a refusal is an answer,
    so the sweep still succeeds."""
    assert main(["verify", "--config", dynamic_config]) == OK
    printed = capsys.readouterr().out

    assert buckets(printed) == {
        "verified": 5,
        "refused": 2,
        "failed": 0,
        "skipped": 0,
        "total": 7,
    }
    assert "refused, by blocker" in printed
    assert "uniform 'ocio_grading_rgbcurve_knots' (an array" in printed


def test_verify_without_a_device_fails_with_the_reason(
    dynamic_config, monkeypatch, capsys
):
    """No device is not a quiet pass: a sweep that cannot execute a kernel
    fails naming why, without a traceback, before it transpiles anything."""
    from ocio_codegen import cuda, transpiler

    def no_device(*args, **kwargs):
        raise RuntimeError("no CUDA device here")

    def transpile(*args, **kwargs):
        raise AssertionError("the sweep transpiled without a device")

    monkeypatch.setattr(cuda, "device_arch", no_device)
    monkeypatch.setattr(transpiler, "transpile", transpile)
    assert main(["verify", "--config", dynamic_config]) == FAILED
    out, err = capsys.readouterr()
    assert "no CUDA device here" in err
    assert "Traceback" not in err
    assert "total:" not in out


@pytest.mark.usefixtures("cuda_runtime")
def test_verify_counts_a_kernel_that_errors_as_failed_and_sweeps_on(
    dynamic_config, monkeypatch, capsys
):
    """One kernel NVRTC rejects, or one OCIO error, is a failure of that
    transform: the sweep names it with the message and measures the rest."""
    from ocio_codegen import cuda

    run_kernel = cuda.run_kernel

    def rejecting(kernel, *args, **kwargs):
        if kernel.source == "exposed":
            raise RuntimeError("NVRTC refused the generated kernel")
        return run_kernel(kernel, *args, **kwargs)

    monkeypatch.setattr(cuda, "run_kernel", rejecting)
    assert main(["verify", "--config", dynamic_config]) == FAILED
    out, err = capsys.readouterr()
    assert buckets(out) == {
        "verified": 4,
        "refused": 2,
        "failed": 1,
        "skipped": 0,
        "total": 7,
    }
    assert "exposed -> ref: NVRTC refused the generated kernel" in err
    assert "Traceback" not in err


def test_census_is_reachable_from_the_cli(capsys):
    assert main(["census"]) == OK
    printed = capsys.readouterr().out
    assert f"transforms measured: {TOTAL}" in printed
    assert f"refused: {REFUSED}/{TOTAL}" in printed


def test_an_unknown_subcommand_is_a_usage_error(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["decompile"])
    assert caught.value.code == USAGE


def test_failure_is_distinct_from_refusal_and_from_success():
    assert len({OK, FAILED, USAGE, CANNOT_RESOLVE, WILL_NOT_EMIT}) == 5


@pytest.mark.parametrize("command", ["compile", "verify", "bench"])
def test_the_leading_op_flags_are_retired(command, capsys):
    """A chain places a grade or an exposure where it belongs, so no flag
    leads a transform with one (§spec:chain)."""
    with pytest.raises(SystemExit):
        main([command, "--help"])
    out = capsys.readouterr().out
    assert "--grade" not in out
    assert "--exposure" not in out


#: The chain §road:chain-cli's Verify names: a CDL in the camera's log
#: encoding, the conversion out of it, an exposure, and a view.
CHAIN = [
    {"cdl": "ASC"},
    {"from": PAIR[0], "to": "ACEScg"},
    {"exposure": 0},
    {"from": "ACEScg", "display": ACES_VIEW[0], "view": ACES_VIEW[1]},
]


def chain_file(tmp_path, steps=CHAIN):
    """Writes ``steps`` as a chain file and returns its path."""
    path = tmp_path / "chain.json"
    path.write_text(json.dumps(steps))
    return str(path)


@pytest.mark.usefixtures("cuda_runtime")
def test_compile_verifies_a_chain_at_each_setting(tmp_path, capsys):
    """The section's Verify: the chain compiles, and the kernel agrees with
    OCIO at the chain's own settings and at each setting off them."""
    from ocio_codegen.addressing import Chain
    from ocio_codegen.oracle import checked_settings

    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path), "--cuda", str(kernel)]
    assert main([*argv, "--verify"]) == OK
    out = capsys.readouterr().out
    assert "FAILED" not in out
    verified = [line for line in out.splitlines() if line.startswith("kernel verified")]
    assert len(verified) == len(checked_settings(Chain(_steps(CHAIN))))
    assert "stops=2.5" in out
    assert (
        "// ocio_codegen.arguments: Grade g = 1 1 1 0 0 0 1 1 1 1 (cdl ASC), "
        "float stops = 0 (exposure linear)\n"
    ) in kernel.read_text()
    assert "void apply_cdl_exp_f32(" in kernel.read_text()


def _steps(raw):
    """The chain file's steps, parsed the way the command parses them."""
    from ocio_codegen.cli import parse_steps

    return parse_steps(raw, "chain.json")


def test_a_chain_file_authors_its_settings(tmp_path):
    steps = [
        {
            "cdl": "ASC",
            "slope": [1.1, 1, 0.9],
            "offset": [0.01, 0, 0],
            "power": [1, 1, 1.2],
            "saturation": 0.8,
        },
        {"from": PAIR[0], "to": "ACEScg"},
        {"exposure": 1.5},
    ]
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path, steps), "--cuda", str(kernel)]
    assert main(argv) == OK
    assert (
        "Grade g = 1.1 1 0.9 0.01 0 0 1 1 1.2 0.8 (cdl ASC), "
        "float stops = 1.5 (exposure linear)"
    ) in kernel.read_text()


def test_a_chain_whose_steps_meet_in_different_spaces_is_refused(tmp_path, capsys):
    steps = [
        {"from": PAIR[0], "to": "ACEScg"},
        {"from": PAIR[1], "display": ACES_VIEW[0], "view": ACES_VIEW[1]},
    ]
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path, steps), "--cuda", str(kernel)]
    assert main(argv) == CANNOT_RESOLVE
    err = capsys.readouterr().err
    assert f"'{PAIR[1]}'" in err
    assert "'ACEScg'" in err
    assert not kernel.exists()


@pytest.mark.parametrize(
    ("steps", "complaint"),
    [
        ({"cdl": "ASC"}, "a list of steps"),
        ([{"from": PAIR[0]}], "step 1"),
        ([{"from": PAIR[0], "to": "ACEScg", "gain": 2}], "'gain'"),
        ([{"exposure": "two"}], "step 1"),
        ([{"cdl": "ASC", "slope": [1, 1]}], "slope"),
    ],
)
def test_a_malformed_chain_file_is_refused_naming_the_step(
    steps, complaint, tmp_path, capsys
):
    argv = ["compile", "--chain", chain_file(tmp_path, steps)]
    assert main([*argv, "--cuda", str(tmp_path / "k.cu")]) == CANNOT_RESOLVE
    err = capsys.readouterr().err
    assert complaint in err
    assert "Traceback" not in err


def test_a_chain_file_that_is_not_json_is_refused(tmp_path, capsys):
    path = tmp_path / "chain.json"
    path.write_text("CDL then a view")
    argv = ["compile", "--chain", str(path), "--cuda", str(tmp_path / "k.cu")]
    assert main(argv) == CANNOT_RESOLVE
    assert "chain.json" in capsys.readouterr().err


@pytest.mark.parametrize("extra", [["--from", PAIR[0]], ["--view", ACES_VIEW[1]]])
def test_a_chain_file_takes_no_short_form_names(extra, tmp_path, capsys):
    argv = ["compile", "--chain", chain_file(tmp_path), *extra]
    with pytest.raises(SystemExit) as caught:
        main([*argv, "--cuda", str(tmp_path / "k.cu")])
    assert caught.value.code == USAGE
    assert "--chain" in capsys.readouterr().err


def test_a_chain_file_that_is_not_text_is_refused_without_a_traceback(tmp_path, capsys):
    path = tmp_path / "chain.json"
    path.write_bytes(b"\xff\xfe")
    kernel = tmp_path / "chain.cu"
    assert main(["compile", "--chain", str(path), "--cuda", str(kernel)]) == (
        CANNOT_RESOLVE
    )
    assert "chain.json" in capsys.readouterr().err
    assert not kernel.exists()


@pytest.mark.parametrize("token", ["NaN", "Infinity", "-Infinity"])
def test_a_chain_file_setting_a_non_finite_value_is_refused_by_name(
    tmp_path, capsys, token
):
    """JSON's parser reads these tokens, and a kernel stored with one as its
    default renders nothing a consumer can see."""
    path = tmp_path / "chain.json"
    path.write_text(f'[{{"from": "ACEScct", "to": "ACEScg"}}, {{"exposure": {token}}}]')
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", str(path), "--cuda", str(kernel)]
    assert main(argv) == CANNOT_RESOLVE
    assert "exposure" in capsys.readouterr().err
    assert not kernel.exists()


#: A GradingPrimary graded in ACEScct, then decoded to scene-linear AP1.
GRADED = [
    {"primary": "log", "saturation": 1.2, "contrast": [1.1, 1, 0.9, 1]},
    {"from": "ACEScct", "to": "ACEScg"},
]


def test_a_chain_file_places_a_grading_primary(tmp_path):
    """The section's Verify: a chain with a GradingPrimary step lists its
    brightness, contrast, gamma and saturation as arguments, at the values
    the file authors."""
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path, GRADED), "--cuda", str(kernel)]
    assert main(argv) == OK
    header = kernel.read_text().split("\n// ocio_codegen.device_function", 1)[0]
    for knob in ("brightness", "contrast", "gamma"):
        assert f"vec3 ocio_segment0_grading_primary_{knob} = " in header
    assert "float ocio_segment0_grading_primary_saturation = 1.2 (GRADING_PRIMARY)" in (
        header
    )
    assert "void apply_primary_f32(" in kernel.read_text()


def test_a_chain_file_sets_a_linear_primary_s_exposure():
    """``exposure`` names the Exposure step and a knob of a primary; beside
    ``primary`` it is the knob."""
    (step,) = _steps([{"primary": "linear", "exposure": [0.5, 0, 0, 0]}])
    assert step.exposure == (0.5, 0.0, 0.0, 0.0)


@pytest.mark.usefixtures("cuda_runtime")
def test_compile_verifies_a_grading_step_at_each_setting(tmp_path, capsys):
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path, GRADED), "--cuda", str(kernel)]
    assert main([*argv, "--verify"]) == OK
    out = capsys.readouterr().out
    assert "FAILED" not in out
    verified = [line for line in out.splitlines() if line.startswith("kernel verified")]
    assert len(verified) == 3
    assert "GRADING_PRIMARY=" in out


@pytest.mark.parametrize(
    ("key", "uniform"),
    [("rgb_curve", "grading_rgbcurve_knots"), ("hue_curve", "grading_huecurve_knots")],
)
def test_a_curve_step_is_refused_naming_its_array_uniform(
    key, uniform, tmp_path, capsys
):
    steps = [{key: "log"}, {"from": "ACEScct", "to": "ACEScg"}]
    kernel = tmp_path / "chain.cu"
    argv = ["compile", "--chain", chain_file(tmp_path, steps), "--cuda", str(kernel)]
    assert main(argv) == WILL_NOT_EMIT
    assert uniform in capsys.readouterr().err
    assert not kernel.exists()


@pytest.mark.parametrize(
    ("step", "complaint"),
    [
        ({"primary": "cineon"}, "'cineon'"),
        ({"primary": "log", "brightness": [1, 2]}, "brightness"),
        ({"tone": "log", "warmth": 1}, "'warmth'"),
        ({"tone": "log", "scontrast": [1, 1]}, "scontrast"),
        ({"tone": "log", "midtones": [1, 1, 1, 1, "x", 1]}, "midtones"),
    ],
)
def test_a_malformed_grading_step_is_refused_naming_it(
    step, complaint, tmp_path, capsys
):
    steps = [step, {"from": "ACEScct", "to": "ACEScg"}]
    argv = ["compile", "--chain", chain_file(tmp_path, steps)]
    assert main([*argv, "--cuda", str(tmp_path / "k.cu")]) == CANNOT_RESOLVE
    err = capsys.readouterr().err
    assert "step 1" in err
    assert complaint in err
    assert "Traceback" not in err
