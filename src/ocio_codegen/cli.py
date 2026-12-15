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
import sys
from collections.abc import Sequence

import onnx
import PyOpenColorIO as OCIO

from ocio_codegen import __version__, census
from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    GRADE_STYLES,
    AddressError,
    Resolved,
    enumerate_transforms,
    load_config,
    reference_space,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.builder import parameters
from ocio_codegen.compiler import compile_processor, unsupported_ops
from ocio_codegen.emitters import UnsupportedOpError

#: Exit codes. The two refusals are distinct because they call for different
#: responses: one is a typo, the other is a workstream.
OK = 0
FAILED = 1
USAGE = 2  # argparse's own, restated so the tests can name it
CANNOT_RESOLVE = 3
WILL_NOT_EMIT = 4

#: The stops an exposed graph is held at when the command verifies it: the
#: identity, then a gain and a cut either side of it, so "verified" covers the
#: knob rather than its default (§spec:exposed-render).
EXPOSURE_CHECKS = (0.0, 2.5, -2.5)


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
        help="emit one transform as an ONNX graph, a CUDA kernel, or both",
        description=(
            "Emit one transform as an ONNX graph (-o), a fused CUDA kernel "
            "(--cuda), or both. Name either a color space pair or a display view."
        ),
    )
    _add_config(emit)
    _add_form(emit, required=True)
    emit.add_argument(
        "--grade",
        choices=sorted(GRADE_STYLES),
        help="lead the --display render with a live ASC CDL in this style, "
        "its four parameters taken as inputs (§spec:graded-render)",
    )
    _add_exposure(emit)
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
        help="hold every transform in a config against OCIO's CPU processor",
        description=(
            "Compile every transform in a config and hold it against OCIO's "
            "CPU processor, or report it refused by name. Nothing is skipped."
        ),
    )
    _add_config(sweep)
    _add_exposure(sweep)
    sweep.set_defaults(run=_verify)

    report = subcommands.add_parser(
        "census",
        help="report a config's op coverage",
        description="Report which ops a config uses and which the compiler refuses.",
    )
    _add_config(report)
    report.set_defaults(run=_census)

    measure = subcommands.add_parser(
        "bench",
        help="time both artifacts on a GPU",
        description=(
            "Time the ONNX graph and the CUDA kernel on the GPU, for every "
            "transform in a config or for one request, and report which costs "
            "less. Needs a CUDA device and the bench extra; on macOS, times the "
            "graph alone under Core ML, with the verify extra."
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
    measure.set_defaults(run=_bench, grade=None, exposure=False)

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
    # A mutually exclusive group takes one argument at a time, so the two
    # forms are told apart by their target: --to or --display. The source is
    # shared — required by the first form, optional in the second.
    form = parser.add_mutually_exclusive_group(required=required)
    form.add_argument(
        "--to", dest="dst", metavar="SPACE", help="target color space, with --from"
    )
    form.add_argument(
        "--display", metavar="DISPLAY", help="target display, with --view"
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


def _add_exposure(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--exposure",
        action="store_true",
        help="lead the transform with a live linear exposure, taken as the "
        "EXPOSURE input in stops (§spec:exposed-render)",
    )


def _refuse(exc: Exception, code: int) -> int:
    """A refusal is an answer: the message, no traceback."""
    print(str(exc), file=sys.stderr)
    return code


def _resolve(parser: argparse.ArgumentParser, args: argparse.Namespace) -> Resolved:
    """Bind the named form to a processor, or say which half is missing."""
    config = load_config(args.config)
    if args.dst is not None:
        if args.src is None:
            parser.error("--to needs --from")
        if args.grade is not None:
            parser.error("--grade leads a --display render, not a --to conversion")
        return resolve_colorspaces(
            config, args.src, args.dst, uri=args.config, exposure=args.exposure
        )
    if args.view is None:
        parser.error("--display needs --view")
    return resolve_display_view(
        config,
        args.display,
        args.view,
        src=args.src,
        uri=args.config,
        grade=args.grade,
        exposure=args.exposure,
    )


def _compile(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    if args.onnx is None and args.cuda is None:
        parser.error(
            "name an artifact to write: --onnx for the graph, --cuda for the kernel"
        )
    resolved = _resolve(parser, args)
    # Each artifact is compiled only when requested (§spec:emitted-graph), so
    # a request for the kernel alone never depends on the graph's emitters.
    model = compile_processor(resolved) if args.onnx else None

    # Generated before anything verifies or writes, so a shader the
    # transpiler refuses leaves both paths unwritten (§spec:cuda-kernel).
    source = None
    if args.cuda:
        from ocio_codegen import cuda

        source = cuda.kernel_source(resolved)

    if args.verify:
        # The oracle executes a graph, which needs a runtime; compiling does
        # not, so the import stays inside the branch that uses it.
        from ocio_codegen.oracle import verify

        if model is not None:
            for result in _held(verify, resolved, model):
                print(f"{'verified' if result.ok else 'FAILED'}: {result}")
                if not result.ok:
                    return FAILED

        if source is not None:
            # No device is not a quiet pass: a caller asking for a verified
            # kernel on a machine that cannot execute one gets an answer.
            try:
                kernels = _held(cuda.verify, resolved, source)
            except (ImportError, RuntimeError) as exc:
                return _refuse(exc, FAILED)
            for kernel in kernels:
                verdict = "kernel verified" if kernel.ok else "kernel FAILED"
                print(f"{verdict}: {kernel}")
                if not kernel.ok:
                    return FAILED

    if model is not None:
        onnx.save(model, args.onnx)
        print(f"wrote {args.onnx}")
    if source is not None:
        with open(args.cuda, "w") as artifact:
            artifact.write(source)
        print(f"wrote {args.cuda}")
    if model is not None:
        _report_parameters(model)
    return OK


#: How the sweep's census names a transform refused an exposure because it
#: carries its own (§spec:exposed-render).
DOUBLED_EXPOSURE = "ExposureContrast (a second exposure requested)"


def _held(verify, resolved: Resolved, model=None) -> list:
    """Returns ``resolved`` held against the oracle: once, or at each of
    `EXPOSURE_CHECKS` when it leads with a live exposure. ``verify`` is passed
    in because the oracle loads lazily."""
    checks = EXPOSURE_CHECKS if resolved.exposure else (None,)
    return [verify(resolved, model, exposure=stops) for stops in checks]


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
    """Compile and verify a whole config, partitioning every transform.

    Every transform lands in exactly one bucket. The summary prints the count
    that landed in none rather than trusting that none did: a transform
    quietly dropped from the sweep is the one failure the sweep cannot report
    any other way (§spec:verification).
    """
    from ocio_codegen.oracle import TOLERANCE, verify

    config = load_config(args.config)
    reference = reference_space(config)

    verified: list[str] = []
    refusals: list[tuple[str, list[str]]] = []
    failures: list[str] = []
    worst_abs = worst_rel = 0.0
    total = 0

    for label, processor in enumerate_transforms(config, reference, uri=args.config):
        total += 1
        refused = unsupported_ops(processor)
        if refused:
            refusals.append((label, refused))
            continue

        try:
            resolved = Resolved(
                processor=processor,
                config_name=config.getName(),
                config_uri=args.config,
                endpoints=label,
                exposure=args.exposure,
            )
            # One compile serves every setting it is held at.
            results = _held(verify, resolved, compile_processor(resolved))
        except AddressError:
            # The request refused an exposure ahead of the transform's own,
            # counted under one key so the census groups every such transform.
            refusals.append((label, [DOUBLED_EXPOSURE]))
            continue
        except UnsupportedOpError as exc:
            # An emitter refused a parameter rather than an op type, which the
            # check above cannot see. Still a refusal, not a failure.
            refusals.append((label, [str(exc)]))
            continue

        worst_abs = max(worst_abs, *(result.max_abs for result in results))
        worst_rel = max(worst_rel, *(result.max_rel for result in results))
        failed = [result for result in results if not result.ok]
        if failed:
            failures.append(f"{label}: {failed[0]}")
        else:
            verified.append(label)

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
        print("\nrefused, by op (a transform may carry more than one):")
        for op, count in census.group_by_op(refusals):
            print(f"  {count:5d}  {op}")

    print(
        f"\nworst deviation over the {compiled} compiled transforms: "
        f"abs {worst_abs:.3g}, rel {worst_rel:.3g}"
    )
    print(
        f"  every sample held the looser of abs {TOLERANCE.absolute:g} and rel "
        f"{TOLERANCE.relative:g},\n  which is why neither figure above is a "
        "bound on its own (§spec:verification)"
    )

    return FAILED if failures or skipped else OK


def _census(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    return census.report(args.config)


def _bench(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Time both artifacts of one request, or of every transform in a config
    (§spec:artifact-cost). A machine that cannot run either artifact on its
    GPU is a failure with the reason, not a partial report."""
    try:
        from ocio_codegen import bench, cuda, gpu_runtime

        if args.dst is not None or args.display is not None:
            requests = [_resolve(parser, args)]
        else:
            requests = _every_transform(args.config)
        width, height = args.size or bench.DEFAULT_SIZE
        image = bench.frame(width, height)
        graph = bench.GraphTimer(image, gpu_runtime.GpuRuntime())
        # A Mac has no CUDA device, so there the kernel does not run.
        has_cuda = gpu_runtime.platform_runtime(sys.platform) == "nvidia"
        kernel = bench.KernelTimer(image) if has_cuda else None
        costs = []
        for resolved in requests:
            costs.append(bench.measure(resolved, graph, kernel))
            print(f"timed {resolved.endpoints}", file=sys.stderr)
        machine = bench.Machine(
            device=cuda.device_name() if has_cuda else gpu_runtime.device_name(),
            kernel_runs=has_cuda,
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
    return [
        Resolved(
            processor=processor,
            config_name=config.getName(),
            config_uri=uri,
            endpoints=label,
        )
        for label, processor in enumerate_transforms(config, reference, uri=uri)
    ]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
