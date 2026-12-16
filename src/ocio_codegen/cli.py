"""Compile, verify, and measure from the command line (§spec:verification).

Three subcommands, one per question a consumer asks: emit this transform,
does the compiler agree with OCIO across a config, and what does that config
need. Each composes the same modules the Python API does and holds no
compiling logic of its own.

A refusal is an answer rather than a crash, so an unresolvable name and an
unimplemented op each leave by their own exit code with their message on
stderr and no traceback. A consumer scripting this distinguishes "that
transform does not exist" from "this compiler will not emit it" without
parsing text.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import onnx
import PyOpenColorIO as OCIO

from ocio_codegen import __version__, census, transpiler
from ocio_codegen.addressing import (
    CDL,
    DEFAULT_CONFIG,
    AddressError,
    Chain,
    Conversion,
    DisplayView,
    Exposure,
    Grade,
    Resolved,
    Step,
    enumerate_requests,
    load_config,
    reference_space,
    resolve_chain,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.builder import parameters
from ocio_codegen.compiler import compile_processor
from ocio_codegen.transpiler import UnsupportedOpError

#: Exit codes. The two refusals are distinct because they call for different
#: responses: one is a typo, the other is a workstream.
OK = 0
FAILED = 1
USAGE = 2  # argparse's own, restated so the tests can name it
CANNOT_RESOLVE = 3
WILL_NOT_EMIT = 4


def main(argv: Sequence[str] | None = None) -> int:
    """Run one subcommand and return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.run(parser, args)
    except AddressError as exc:
        return _refuse(exc, CANNOT_RESOLVE)
    except UnsupportedOpError as exc:
        return _refuse(exc, WILL_NOT_EMIT)
    except OSError as exc:
        # An unwritable output path or an unreadable config file is the
        # caller's answer too, not a crash.
        return _refuse(exc, FAILED)


def build_parser() -> argparse.ArgumentParser:
    """The whole command surface."""
    parser = argparse.ArgumentParser(
        prog="ocio_codegen",
        description=(
            "Compile an OpenColorIO transform into an ONNX graph, a fused CUDA "
            "kernel, or both."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    emit = subcommands.add_parser(
        "compile",
        help="emit one transform as a CUDA kernel, an ONNX graph, or both",
        description=(
            "Emit one transform as a fused CUDA kernel (--cuda), an ONNX graph "
            "(--onnx), or both. Name a color space pair, a display view, or a "
            "chain file."
        ),
    )
    _add_config(emit)
    _add_form(emit, required=True)
    emit.add_argument("--onnx", metavar="PATH", help="write the ONNX graph here")
    emit.add_argument(
        "--cuda", metavar="PATH", help="write the fused CUDA kernel source here"
    )
    emit.add_argument(
        "--verify",
        action="store_true",
        help="hold each artifact against OCIO's CPU processor before writing "
        "anything; holding the kernel compiles and runs it, which needs a CUDA "
        "device",
    )
    emit.set_defaults(run=_compile)

    sweep = subcommands.add_parser(
        "verify",
        help="hold every transform's kernel against OCIO's CPU processor",
        description=(
            "Transpile every transform in a config and run its kernel against "
            "OCIO's CPU processor, or report it refused by name. Nothing is "
            "skipped. Needs a CUDA device."
        ),
    )
    _add_config(sweep)
    sweep.set_defaults(run=_verify)

    report = subcommands.add_parser(
        "census",
        help="report a config's op coverage",
        description=(
            "Report which ops OCIO runs for each transform in a config, and "
            "which transforms the kernel refuses, naming what blocks each."
        ),
    )
    _add_config(report)
    report.set_defaults(run=_census)

    measure = subcommands.add_parser(
        "bench",
        help="time both artifacts on a GPU",
        description=(
            "Time the ONNX graph and the CUDA kernel on the GPU, for every "
            "transform in a config or for one request, and report which costs "
            "less. Needs a CUDA device and the bench extra."
        ),
    )
    _add_config(measure)
    _add_form(measure, required=False)
    measure.add_argument(
        "--size",
        type=_size,
        default=None,
        metavar="WxH",
        help="frame size in pixels (default: {}x{})".format(*_DEFAULT_SIZE),
    )
    measure.add_argument(
        "-o", "--output", metavar="PATH", help="also write the report here"
    )
    measure.set_defaults(run=_bench)

    return parser


#: `bench.DEFAULT_SIZE`, restated so building the parser does not import the
#: timing module.
_DEFAULT_SIZE = (3840, 2160)


def _size(text: str) -> tuple[int, int]:
    """``WxH`` as two positive pixel counts, or a usage error."""
    width, _, height = text.partition("x")
    if not (width.isdigit() and height.isdigit()) or 0 in (int(width), int(height)):
        raise argparse.ArgumentTypeError(f"{text!r} is not WxH, such as 1920x1080")
    return int(width), int(height)


def _add_form(parser: argparse.ArgumentParser, *, required: bool) -> None:
    # A mutually exclusive group takes one argument at a time, so the forms
    # are told apart by their target: --to, --display, or a chain file. The
    # source is shared by the two short forms — required by the first,
    # optional in the second.
    form = parser.add_mutually_exclusive_group(required=required)
    form.add_argument(
        "--to", dest="dst", metavar="SPACE", help="target color space, with --from"
    )
    form.add_argument(
        "--display", metavar="DISPLAY", help="target display, with --view"
    )
    form.add_argument(
        "--chain",
        metavar="PATH",
        help="a JSON file listing the chain's steps in order: conversions, "
        "views, and live CDL and exposure steps (§spec:chain)",
    )
    parser.add_argument(
        "--from",
        dest="src",
        metavar="SPACE",
        help="source color space; required with --to, and defaults to the "
        "config's reference space with --display",
    )
    parser.add_argument("--view", metavar="VIEW", help="view on --display")


def _add_config(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config",
        default=DEFAULT_CONFIG,
        metavar="URI",
        help=f"built-in URI or file path (default: {DEFAULT_CONFIG})",
    )


def _refuse(exc: Exception, code: int) -> int:
    """A refusal is an answer: the message, no traceback."""
    print(str(exc), file=sys.stderr)
    return code


def _resolve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Resolved:
    """Bind the named form to a processor, or say which half is missing."""
    # The chain file is read before the config loads, so a malformed file is
    # reported ahead of a config it never needed.
    chain: Chain | None = None
    if args.chain is not None:
        if args.src is not None or args.view is not None:
            parser.error("--chain names every step; drop --from and --view")
        chain = read_chain(args.chain)
    config = load_config(args.config)
    if chain is not None:
        return resolve_chain(config, chain, uri=args.config)
    if args.dst is not None:
        if args.src is None:
            parser.error("--to needs --from")
        return resolve_colorspaces(config, args.src, args.dst, uri=args.config)
    if args.view is None:
        parser.error("--display needs --view")
    return resolve_display_view(
        config, args.display, args.view, src=args.src, uri=args.config
    )


def read_chain(path: str) -> Chain:
    """Returns the chain a chain file lists, or raises ``AddressError`` naming
    the file and what is wrong with it."""
    with open(path, "rb") as file:
        data = file.read()
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AddressError(f"{path} is not a JSON chain file: {exc}") from exc
    return Chain(parse_steps(raw, path))


#: The keys each step of a chain file takes, by the key that names its kind,
#: and the keys it needs. A key outside these is refused, so a misspelt
#: setting fails rather than reading as its default.
_STEP_KEYS = {
    "to": ({"from", "to"}, {"from", "to"}),
    "display": ({"from", "display", "view"}, {"from", "display", "view"}),
    "cdl": ({"cdl", "slope", "offset", "power", "saturation"}, {"cdl"}),
    "exposure": ({"exposure"}, {"exposure"}),
}


def parse_steps(raw: Any, path: str) -> tuple[Step, ...]:
    """Returns the steps a chain file's decoded JSON lists, or raises
    ``AddressError`` naming the step that is malformed."""
    if not isinstance(raw, list):
        raise AddressError(f"{path} holds a list of steps; found {type(raw).__name__}")
    return tuple(
        _parse_step(item, f"{path}: step {n}") for n, item in enumerate(raw, 1)
    )


def _parse_step(item: Any, where: str) -> Step:
    """Returns one chain-file step as its typed step."""
    if not isinstance(item, dict):
        raise AddressError(f"{where} is an object; found {type(item).__name__}")
    kinds = [kind for kind in _STEP_KEYS if kind in item]
    if len(kinds) != 1:
        raise AddressError(
            f"{where} names one of 'to', 'display', 'cdl' or 'exposure'; "
            f"found {sorted(item)}"
        )
    (kind,) = kinds
    allowed, needed = _STEP_KEYS[kind]
    if unknown := sorted(set(item) - allowed):
        raise AddressError(
            f"{where} takes {sorted(allowed)}; {', '.join(map(repr, unknown))} "
            "is not one of them"
        )
    if missing := sorted(needed - set(item)):
        raise AddressError(f"{where} needs {', '.join(map(repr, missing))}")
    try:
        if kind == "to":
            return Conversion(_text(item["from"]), _text(item["to"]))
        if kind == "display":
            return DisplayView(
                _text(item["from"]), _text(item["display"]), _text(item["view"])
            )
        if kind == "exposure":
            return Exposure(_number(item["exposure"], "exposure"))
        # Only the keys the file names: Grade's defaults are the identity.
        grade = Grade(
            **{
                key: read(item[key], key)
                for key, read in _GRADE_KEYS.items()
                if key in item
            }
        )
        return CDL(grade, _text(item["cdl"]))
    except (TypeError, ValueError) as exc:
        raise AddressError(f"{where}: {exc}") from exc


def _text(value: Any) -> str:
    """Returns ``value`` when it is a name, or raises ``TypeError``."""
    if not isinstance(value, str):
        raise TypeError(f"expected a name, found {value!r}")
    return value


def _number(value: Any, name: str) -> float:
    """Returns ``value`` as a float when it is a finite JSON number.

    JSON's parser reads ``NaN`` and ``Infinity``, and a kernel stored with
    one as a default renders nothing, so ``name`` is refused for either.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} takes a number, found {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{name} takes a finite number, found {value!r}")
    return float(value)


def _triple(value: Any, name: str) -> tuple[float, float, float]:
    """Returns a per-channel setting as three floats."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise TypeError(f"{name} takes three numbers, one per channel; found {value!r}")
    red, green, blue = (_number(v, name) for v in value)
    return red, green, blue


#: How a CDL step reads each `Grade` field a chain file may name.
_GRADE_KEYS: dict[str, Callable[[Any, str], Any]] = {
    "slope": _triple,
    "offset": _triple,
    "power": _triple,
    "saturation": _number,
}


def _compile(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.onnx is None and args.cuda is None:
        parser.error(
            "name an artifact to write: --onnx for the graph, --cuda for the kernel"
        )
    resolved = _resolve(parser, args)
    # Each artifact is compiled only when requested (§spec:execution-model), so
    # a request for the kernel alone never depends on the graph's emitters.
    model = compile_processor(resolved) if args.onnx else None

    # Generated before anything verifies or writes, so a shader the
    # transpiler refuses leaves both paths unwritten (§spec:cuda-kernel).
    kernel = transpiler.transpile(resolved) if args.cuda else None

    if args.verify:
        # The oracle executes a graph, which needs a runtime; compiling does
        # not, so the import stays inside the branch that uses it.
        from ocio_codegen.oracle import verify

        if model is not None:
            result = verify(resolved, model)
            print(f"{'verified' if result.ok else 'FAILED'}: {result}")
            if not result.ok:
                return FAILED

        if kernel is not None:
            if (absent := _without_device()) is not None:
                return absent
            try:
                for settings, result in _held(resolved, kernel):
                    verdict = "kernel verified" if result.ok else "kernel FAILED"
                    print(f"{verdict}{_at(kernel, settings)}: {result}")
                    if not result.ok:
                        return FAILED
            except RuntimeError as exc:
                # NVRTC rejecting the kernel, or OCIO failing on the
                # reference, is this kernel's failure, named.
                return _refuse(exc, FAILED)

    if model is not None:
        onnx.save(model, args.onnx)
        print(f"wrote {args.onnx}")
    if kernel is not None:
        with open(args.cuda, "w") as artifact:
            artifact.write(kernel.code)
        print(f"wrote {args.cuda}")
    if model is not None:
        _report_parameters(model)
    return OK


def _without_device() -> int | None:
    """Returns the failure to exit with where no kernel can execute here,
    having said why, or ``None`` where device zero answers.

    No device is not a quiet pass: a caller asking for a verified kernel on
    a machine that cannot execute one gets an answer, before any kernel is
    transpiled for it.
    """
    try:
        from ocio_codegen import cuda

        cuda.device_arch()
    except (ImportError, RuntimeError) as exc:
        return _refuse(exc, FAILED)
    return None


def _held(resolved: Resolved, kernel: transpiler.Kernel) -> Iterator[tuple]:
    """Yields each setting `oracle.checks` lists for ``kernel``, with the
    oracle's comparison there.

    The settings are the ones the chain and the config author and settings
    off them, so "verified" covers each knob rather than its default
    (§spec:chain, §spec:dynamic-properties).
    """
    from ocio_codegen.oracle import checks, verify_kernel

    for settings in checks(resolved, kernel):
        yield settings, verify_kernel(resolved, kernel, settings=settings)


def _at(kernel: transpiler.Kernel, settings) -> str:
    """Says which live settings a kernel was held at: nothing for a kernel
    with none, the authored settings, or each live step's value and then each
    property's, once per kind, where ``settings`` moves it."""
    if not kernel.arguments:
        return ""
    if settings is None:
        return " at the authored settings"
    pairs = list(zip(kernel.arguments, settings, strict=True))
    held = [
        f"{a.name}={_numbers(transpiler.argument_values(a, setting))}"
        for a, setting in pairs
        if not a.from_config
    ]
    properties = {
        a.step: setting for a, setting in pairs if a.from_config and setting is not None
    }
    # A grading property's setting is an OCIO object, which names itself.
    held += [
        f"{kind}={_numbers([value]) if isinstance(value, float) else value}"
        for kind, value in properties.items()
    ]
    return " at " + ", ".join(held)


def _numbers(values) -> str:
    """Returns ``values`` as a setting is printed: space-separated."""
    return " ".join(f"{v:g}" for v in values)


def _report_parameters(model: onnx.ModelProto) -> None:
    """Say what the graph takes beyond the image (§spec:dynamic-properties).

    A live parameter is the capability that distinguishes an emitted graph from
    a baked table, and it is invisible in the file a caller just wrote — an
    input backed by a default looks like any other initializer until something
    names it. Silent where the transform carries none.
    """
    live = parameters(model)
    if not live:
        return
    width = max(len(name) for name in live)
    print("\nlive parameters (bind to vary per frame; unbound reads the default):")
    for name, default in live.items():
        print(f"  {name:{width}}  {', '.join(f'{value:g}' for value in default)}")


def _verify(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Transpile every transform in a config and hold each kernel against the
    oracle, partitioning every transform.

    Each kernel is held at the settings `oracle.checks` lists, so a config's
    dynamic property is verified across its range rather than at its value
    (§spec:dynamic-properties). Every transform lands in exactly one bucket.
    The summary prints the count that landed in none rather than trusting
    that none did: a transform quietly dropped from the sweep is the one
    failure the sweep cannot report any other way (§spec:verification).
    """
    if (absent := _without_device()) is not None:
        return absent

    config = load_config(args.config)
    reference = reference_space(config)

    verified: list[str] = []
    refusals: list[tuple[str, tuple[str, ...]]] = []
    failures: list[str] = []
    # The widest margin over every check, and where it fell.
    worst: tuple[float, str] | None = None
    total = 0

    for label, request in enumerate_requests(config, reference, uri=args.config):
        total += 1
        failure = None
        try:
            kernel = transpiler.transpile(request)
            for settings, result in _held(request, kernel):
                where = f"{label}{_at(kernel, settings)}"
                if worst is None or result.margin > worst[0]:
                    worst = (result.margin, where)
                if not result.ok:
                    failure = f"{where}: {result}"
                    break
        except UnsupportedOpError as refusal:
            refusals.append((label, refusal.blockers))
            continue
        except RuntimeError as exc:
            # NVRTC rejecting one kernel, or OCIO failing on one transform,
            # fails that transform alone; the sweep measures the rest.
            failure = f"{label}: {exc}"
        if failure is None:
            verified.append(label)
        else:
            failures.append(failure)

    for failure in failures:
        print(failure, file=sys.stderr)

    compiled = len(verified) + len(failures)
    skipped = total - compiled - len(refusals)

    print(f"config:    {args.config}")
    print(f"reference: {reference}\n")
    for label, count in (
        ("verified", len(verified)),
        ("refused", len(refusals)),
        ("failed", len(failures)),
        ("skipped", skipped),
        ("total", total),
    ):
        print(f"{label + ':':10}{count:>3d}")

    if refusals:
        print("\nrefused, by blocker (a transform may carry more than one):")
        for blocker, count in census.group_by_blocker(refusals):
            print(f"  {count:5d}  {blocker}")

    if worst is not None:
        margin, where = worst
        print(f"\nworst: {margin:.2g}x tolerance at {where}")

    return FAILED if failures or skipped else OK


def _census(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    print(census.render(census.take(load_config(args.config), args.config)), end="")
    return OK


def _bench(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Time both artifacts of one request, or of every transform in a config
    (§spec:artifact-cost). A machine that cannot run either artifact on its
    GPU is a failure with the reason, not a partial report."""
    try:
        from ocio_codegen import bench, cuda, gpu_runtime

        if args.dst is not None or args.display is not None or args.chain:
            requests = [_resolve(parser, args)]
        else:
            requests = _every_transform(args.config)
        width, height = args.size or bench.DEFAULT_SIZE
        image = bench.frame(width, height)
        # The bench times what a consumer's session runs, and ONNX Runtime
        # places a node the provider has no kernel for on the CPU by default.
        runtime = gpu_runtime.GpuRuntime(cpu_fallback=True)
        graph = bench.GraphTimer(image, runtime)
        kernel = bench.KernelTimer(image)
        costs = []
        for resolved in requests:
            costs.append(bench.measure(resolved, graph, kernel))
            print(f"timed {resolved.endpoints}", file=sys.stderr)
        machine = bench.Machine(
            device=cuda.device_name(),
            provider=graph.provider or "none",
            onnxruntime=graph.version,
            ocio=OCIO.__version__,
            config=args.config,
            width=width,
            height=height,
        )
    except (ImportError, RuntimeError) as exc:
        return _refuse(exc, FAILED)

    report = bench.render(machine, costs)
    print(report, end="")
    if args.output:
        with open(args.output, "w") as written:
            written.write(report)
    return OK


def _every_transform(uri: str) -> list[Resolved]:
    """Every transform the census and the sweep walk, resolved."""
    config = load_config(uri)
    reference = reference_space(config)
    return [resolved for _, resolved in enumerate_requests(config, reference, uri=uri)]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
