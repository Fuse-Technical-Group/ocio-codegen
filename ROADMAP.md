# ocio-codegen — Roadmap

Derived from SPEC.md. Every item traces to a spec gap. Sections are
in build-dependency order. Completed work is removed; presence here
means the work is not done.

## Unclamped CDL step §road:unclamped-grade

The `NO_CLAMP` style for a CDL step (§spec:graded-render): hold the kernel
against OCIO where OCIO removes an unclamped CDL at its identity, and offer
the style once the two agree, in `addressing.py` and `cuda.py`.

**Verify:** A chain whose CDL step names `NO_CLAMP` compiles and verifies
at its identity and at settings off it, including a saturation step that
drives neutral log values past the decode's float32 range.

## Packaging §road:packaging

Publish the compiler as an installable package with the oracle harness
runnable by anyone (§spec:problem-statement).

### Distribution §road:distribution

Package for PyPI with `opencolorio` as the one runtime dependency and the
CUDA bindings as an extra, and pin the OCIO version range the coverage was
measured against, in `pyproject.toml` (§spec:op-coverage).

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
