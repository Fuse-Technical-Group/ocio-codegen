# ocio-codegen — Roadmap

Derived from SPEC.md. Every item traces to a spec gap. Sections are
in build-dependency order. Completed work is removed; presence here
means the work is not done.

## Kernel record §road:kernel-record

A compile returns the kernel as a record a consumer reads, rather than as
an ONNX model whose metadata the consumer parses (§spec:cuda-kernel).

### Prepare the kernel modules §road:prepare-kernel-modules

Split `cuda.py` so transpiling stands apart from compiling and launching,
and move `UnsupportedOpError` and `CHANNELS` out of `emitters.py` and
`builder.py`, so kernel generation imports neither the oracle nor the
graph's modules; closes the `cuda` gap in §spec:architecture
(§spec:architecture).

### Return the kernel record §road:return-kernel-record

`compile_colorspaces` and `compile_display_view` return the kernel record
— source, separate endpoints, config, encoding, OCIO version, entry points
with their live arguments, and the per-pixel device function — and the
header comment takes the `ocio_codegen.` prefix, in `addressing.py`,
`cuda.py`, `__init__.py` and `cli.py` (§spec:cuda-kernel). Depends on
§road:prepare-kernel-modules.

**Verify:** From Python, `compile_display_view("sRGB - Display", "ACES 2.0 -
SDR 100 nits (Rec.709)", src="Log3G10 REDWideGamutRGB")` returns a record
whose source and target are `Log3G10 REDWideGamutRGB` and `sRGB - Display`
as separate fields, whose entry points name `apply_f32` and `apply_f16`,
and whose source compiles under NVRTC. `ocio-codegen compile --cuda out.cu`
writes a file whose header keys start `ocio_codegen.`. `cuda.py` no longer
imports `oracle`, `emitters` or `builder`.

## Chain §road:chain

A request is an ordered chain of conversions, views and grading steps,
compiled into one kernel cut at each live step (§spec:chain).

### Compile a chain §road:compile-chain

Add the chain and its steps to `addressing.py`, cut the kernel at each CDL
and exposure step in `cuda.py`, take the reference as OCIO's group
transform of the whole chain in `oracle.py`, and expose `compile_chain`
from `__init__.py`; the one-step entry points become chains
(§spec:chain, §spec:graded-render, §spec:exposed-render). Depends on
§road:return-kernel-record.

### Name a chain on the command line §road:chain-cli

`compile` reads a chain file beside the one-step short forms, and the
`--grade` and `--exposure` flags retire from `compile`, `verify` and
`bench` in `cli.py`, with the README's usage and live-parameter sections
rewritten for the chain (§spec:chain). Depends on §road:compile-chain.

**Verify:** A chain file naming a CDL, `Log3G10 REDWideGamutRGB -> ACEScg`,
an exposure, and `ACEScg -> sRGB - Display / ACES 2.0 - SDR 100 nits
(Rec.709)` compiles with `compile --cuda chain.cu --verify`, and every
setting it verifies at agrees. The record lists the CDL's ten floats and
the exposure's stops as live arguments, in launch order. A chain whose
steps meet in different spaces is refused, naming both. `--grade` and
`--exposure` are gone from `--help`.

## Live arguments from OCIO's uniforms §road:live-uniforms

Every property OCIO passes as a scalar uniform reaches the kernel as a
launch argument (§spec:dynamic-properties).

### Take a config's dynamic properties as arguments §road:config-dynamic-arguments

Turn each scalar, three-component and flag uniform in OCIO's shader into a
by-value argument at the config's value, listed in the record and named
apart in the entry point, in `cuda.py`, and retire the refusal of every
uniform but arrays (§spec:dynamic-properties, §spec:op-coverage). Depends
on §road:compile-chain.

### Grade with GradingPrimary and GradingTone steps §road:grading-steps

Accept `GradingPrimary` and `GradingTone` as chain steps whose properties
are live through their uniforms, verified across each property's range,
in `addressing.py` and `cuda.py`; the two curve families refuse by name
(§spec:dynamic-properties, §spec:chain). Depends on
§road:config-dynamic-arguments.

**Verify:** A config declaring its `ExposureContrast` exposure dynamic
compiles to a kernel whose record lists `EXPOSURE` at the config's value,
and launching it at +2 stops agrees with OCIO's processor at the same
setting. A chain with a `GradingPrimary` step compiles, verifies, and
lists its brightness, contrast, gamma and saturation as arguments. A
`GradingRGBCurve` step is refused, naming its array uniform.

## Kernel-only compiler §road:kernel-only

The compiler emits the kernel alone, and the ONNX graph, its executors and
its workarounds are removed (§spec:execution-model).

### Prepare verify and census §road:prepare-verify-census

Make the CLI's `verify` build its request the way `compile` does, so its
artifacts carry the target's encoding, and make `census` return its report
rather than print it, in `cli.py` and `census.py`; closes those two gaps in
§spec:architecture (§spec:architecture).

### Verify and census the kernel alone §road:kernel-verification

`verify` sweeps the kernel against the oracle, `census` reports the ops
OCIO runs and the transpiler's verdict per transform, and the tests that
hold a graph on the CPU or on a GPU provider move to the kernel, including
`tests/test_log_views.py`, in `cli.py`, `census.py`, `oracle.py` and
`tests/` (§spec:verification, §spec:op-coverage). Depends on
§road:prepare-verify-census. Blocked — consumers still take the graph's
metadata and its fallback for a config's dynamic properties. Unblocked when
a release carrying §road:chain-cli and §road:config-dynamic-arguments has
replaced the graph for them.

### Bench the kernel alone §road:kernel-bench

`bench` times the kernel per transform and reports the CUDA driver, NVRTC
and OCIO versions, in `bench.py` and `cli.py` (§spec:artifact-cost).
Depends on §road:kernel-verification.

### Remove the graph §road:remove-graph

Delete `emitters.py`, `aces2.py`, `builder.py`, `compiler.py` and
`gpu_runtime.py`, their tests, the `onnx`, `onnxruntime`, `bench` and
`bench-rtx` dependencies and extras in `pyproject.toml`, the provider jobs
in `.github/workflows/gpu.yml`, and the README's graph sections and cost
rows (§spec:execution-model). Depends on §road:kernel-bench.

**Verify:** `ocio-codegen compile --onnx` is an unknown option.
`ocio-codegen verify` on a GPU reports 159 verified, 0 refused, 0 failed
against the pinned config, and `census` names no refused transform.
`ocio-codegen bench --output cost.md` writes one kernel row per transform.
`uv tree` shows no `onnx` or `onnxruntime`. The `gpu` workflow runs one
job, and the CPU-only `quality` job compiles all 159 kernels.

## Unclamped CDL step §road:unclamped-grade

The `NO_CLAMP` style for a CDL step (§spec:graded-render): hold the kernel
against OCIO where OCIO removes an unclamped CDL at its identity, and offer
the style once the two agree, in `addressing.py` and `cuda.py`. Depends on
§road:compile-chain.

**Verify:** A chain whose CDL step names `NO_CLAMP` compiles and verifies
at its identity and at settings off it, including a saturation step that
drives neutral log values past the decode's float32 range.

## Packaging §road:packaging

Publish the compiler as an installable package with the oracle harness
runnable by anyone (§spec:problem-statement).

### Distribution §road:distribution

Package for PyPI with `opencolorio` as the one runtime dependency and the
CUDA bindings as an extra, and pin the OCIO version range the coverage was
measured against, in `pyproject.toml` (§spec:op-coverage). Depends on
§road:remove-graph.

### Coverage report §road:coverage-report

Emit the census, the verify/refuse partition and one machine's cost table
as a generated artifact per OCIO release, so a consumer reads what is
supported from measurement rather than from prose (§spec:op-coverage,
§spec:verification, §spec:artifact-cost). Depends on §road:distribution.

**Verify:** `pip install ocio-codegen` in a clean environment, then
`ocio-codegen verify` on a GPU reproduces the published partition, and the
release's generated report lists every transform with its verdict and
cost.

## Further compute targets §road:compute-targets

Other vendors' compute APIs, each only when a consumer needs it
(§spec:compute-targets).

### Metal compute §road:metal-compute

Emit OCIO's MSL function behind a Metal compute entry point, verified on an
Apple GPU (§spec:compute-targets). Blocked — no consumer needs it yet.
Unblocked when one develops on an Apple laptop against the kernel.

### HIP §road:hip

Compile the transpiled source under hipRTC for AMD devices, verified on an
AMD GPU (§spec:compute-targets). Blocked — no consumer needs it yet.
Unblocked when one runs on AMD hardware.

**Verify:** On the target's device, `ocio-codegen verify` for that target
reports the pinned config's 159 transforms verified against the oracle.
