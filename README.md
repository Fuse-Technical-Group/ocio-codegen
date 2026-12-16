# ocio-codegen

ocio-codegen compiles a color transform from an
[OpenColorIO](https://opencolorio.org) (OCIO) config into code that runs
inside a GPU image pipeline. Its output is a fused CUDA kernel. OCIO stays
the authority for what a transform *is*. This project changes only where the
transform can run.

OCIO is the industry's database of color transforms. It holds every camera
vendor's log encoding, every ACES working space, and every display
transform. Its GPU output is a fragment of shading language (GLSL, HLSL,
Cg, or MSL), and that fragment runs only inside a graphics context.

Many real-time pipelines run on GPU compute instead, with no graphics
context: video playback, a compositor, a renderer's output stage, or a
model's pre- and post-processing. Without a graphics context, such a
pipeline has three poor options:

- An OpenGL interop round trip on every frame.
- A baked LUT, which cannot carry a live parameter.
- Each vendor's curves, reimplemented by hand.

ocio-codegen compiles the transform into the pipeline's own execution
environment instead.

OCIO and the config run once, at compile time. The kernel carries the
transform's coefficients and tables as constants, so a change to the config
means compiling again. At run time, the kernel needs only NVRTC (NVIDIA's
run-time CUDA compiler) and a CUDA device. It runs the whole transform as one
pass over the frame, on the stream the pipeline already uses, and it takes
each live exposure and grade in the chain as an argument. That pass costs
the same few tenths of a millisecond at 4K whatever the transform.

A program that already holds a graphics context doesn't need ocio-codegen,
because it can run OCIO's shaders directly. A pipeline that feeds a model
runs the kernel on the stream ahead of the model or after it, and hands over
the converted tensor.

## Installation

ocio-codegen needs Python 3.10 or later. It is not published to PyPI, so
install it from this repository. To add it to a project managed by
[uv](https://docs.astral.sh/uv/), run:

```sh
uv add "ocio-codegen @ git+https://github.com/Fuse-Technical-Group/ocio-codegen"
```

With pip, install `git+https://github.com/Fuse-Technical-Group/ocio-codegen`
in the same way. To work from a clone of the repository instead, run
`uv sync` there, and prefix each command in this README with `uv run`.

The base install writes kernel source. Compiling and running a kernel needs
the `cuda` extra, which adds the CUDA Python bindings and NVRTC. The
`compile --verify`, `verify`, and `bench` commands each run a kernel, so
each needs that extra and a CUDA device. NVIDIA publishes no macOS build of
NVRTC, so on a Mac the compiler writes kernel source but cannot compile or
run it.

## Usage

### Compile a transform

Name a color space pair with `--from` and `--to`, or a display view with
`--display` and `--view`, and name the file to write with `--cuda`. With
`--verify`, the compiler holds the kernel against OCIO's CPU processor
before writing it. Verifying a kernel compiles and runs it, which needs a
CUDA device and the `cuda` extra.

```sh
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" \
    --cuda aces.cu --verify
ocio-codegen compile --from "Log3G10 REDWideGamutRGB" --to ACEScg --cuda red.cu --verify
ocio-codegen compile --display "Rec.2100-HLG - Display" --view "Video (colorimetric)" \
    --cuda hlg.cu --verify
```

Each command reads the ACES 2.0 studio config built into OCIO 2.5,
`ocio://studio-config-v4.0.0_aces-v2.0_ocio-v2.5`. To read another, pass a
built-in URI or a path with `--config`.

The kernel publishes two entry points: `apply_f32` for float32 frames and
`apply_f16` for float16 frames. Each takes the input plane, the output
plane, and the pixel count `n`. The frame is laid out planar, so all of R
comes first, then all of G, then all of B. Launch one thread per pixel, on
any block size. A thread past `n` returns at once.

If the compiler cannot carry a transform, it refuses it by name and exits
non-zero. It refuses a shader it cannot transpile, such as one that carries
a 3D LUT or a grading curve, and names each blocking curve, uniform, or
table:

```text
GradingRGBCurve (static, whose shader declares int arrays) is not transpiled by this compiler
```

### Compile a chain

A pipeline's color is rarely one conversion. A camera's look is graded in
the camera's log encoding, an operator trims exposure in scene-linear
light, and a display view renders the result. A chain names those steps in
order, and the compiler turns the whole chain into one kernel that makes
one pass over the frame. A color space pair or a display view is a chain of
one step.

A chain file is a JSON list of steps, in the order they run:

```json
[
  {"cdl": "ASC"},
  {"from": "Log3G10 REDWideGamutRGB", "to": "ACEScg"},
  {"exposure": 0},
  {"from": "ACEScg", "display": "sRGB - Display", "view": "ACES 2.0 - SDR 100 nits (Rec.709)"}
]
```

Each step takes one of six shapes:

| Step | Keys | Runs |
| --- | --- | --- |
| Conversion | `from`, `to` | The config's conversion between two color spaces |
| View | `from`, `display`, `view` | The config's display view, from a color space |
| CDL | `cdl` (the style, `ASC`), and optionally `slope`, `offset`, and `power` as three numbers each, and `saturation` | A live ASC CDL |
| Exposure | `exposure`, in stops | A live linear exposure |
| Primary | `primary` (the style: `log`, `linear`, or `video`), and optionally any of `brightness`, `contrast`, `gamma`, `offset`, `exposure`, `lift`, and `gain` as four numbers each (red, green, blue, master), and `saturation`, `pivot`, `pivot_black`, `pivot_white`, `clamp_black`, and `clamp_white` | A live OCIO `GradingPrimary` |
| Tone | `tone` (the style), and optionally any of `blacks`, `shadows`, `midtones`, `highlights`, and `whites` as six numbers each (red, green, blue, master, start, width), and `scontrast` | A live OCIO `GradingTone` |

Each conversion and view starts in the color space where the step before it
ends. The compiler compares spaces by the config's canonical names, so an
alias or a role meets the space it names. A view ends in the color space it
renders into. If two steps meet in different spaces, the compiler refuses
the chain and names both spaces.

A grading step (a CDL, an exposure, a primary, or a tone) runs in whatever
space the chain is in at that point. The settings it names become its
arguments' defaults, and a primary or tone knob it leaves out keeps OCIO's
default for the style. A misspelled key is refused rather than read as a
default. A primary or tone style assumes an encoding: `log` a logarithmic
one such as ACEScct, `linear` scene-linear light, and `video` a display
encoding.

```sh
ocio-codegen compile --chain chain.json --cuda chain.cu --verify
```

For a chain, `--verify` holds the kernel at the settings the chain names
and at settings away from them, so the verdict covers each knob across its
range.

### Compile from Python

Three functions compile a kernel and return its record. `compile_chain`
takes a list of steps:

```python
from ocio_codegen import CDL, Conversion, DisplayView, Exposure, compile_chain

kernel = compile_chain(
    [
        CDL(),
        Conversion("Log3G10 REDWideGamutRGB", "ACEScg"),
        Exposure(),
        DisplayView("ACEScg", "sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)"),
    ]
)
kernel.source, kernel.target  # what it converts between
kernel.steps  # the chain, as compiled
[
    entry.name for entry in kernel.entry_points
]  # ["apply_cdl_exp_f32", "apply_cdl_exp_f16"]
with open("chain.cu", "w") as artifact:
    artifact.write(kernel.code)
```

`Primary(style, ...)` and `Tone(style, ...)` place a primary or tone step,
and take the chain file's knobs as keyword arguments, a list of numbers as
a tuple.

`compile_colorspaces(src, dst)` and `compile_display_view(display, view,
src=...)` each compile a chain of one step. All three take `config=`, a
built-in URI or a path. They raise `AddressError` for a name the config
doesn't carry or for steps that meet in different spaces. They raise
`UnsupportedOpError` for a transform the compiler refuses.

The record also carries the config's name and URI, the target's encoding,
and the OCIO version. It lists each entry point's live arguments in launch
order. Its `device_function` names the per-pixel
`__device__ vec3 apply_pixel(vec3 rgb, ...)` that both entry points call. A
pipeline that compiles the source into a kernel of its own can call that
function per pixel instead of launching an entry point. The source's header
comment carries the same facts under keys prefixed `ocio_codegen.`, so a
stored file still says what it was compiled from.

`verify(resolved, kernel, *, settings=None)` holds a kernel against OCIO's
CPU processor on the CUDA device, as `compile --verify` does, and returns the
comparison. `settings` holds one value per kernel argument, in launch order,
and `None` in a slot keeps the value the chain or the config authors. Without
a kernel, `verify` compiles `resolved` itself. The comparison's `ok` says
whether the kernel agrees, and printing it names the worst sample:

```python
from ocio_codegen import DEFAULT_CONFIG, compile_colorspaces, verify
from ocio_codegen.addressing import load_config, resolve_colorspaces

pair = ("Log3G10 REDWideGamutRGB", "ACEScg")
kernel = compile_colorspaces(*pair)
resolved = resolve_colorspaces(load_config(), *pair, uri=DEFAULT_CONFIG)
assert verify(resolved, kernel).ok
```

## Live parameters

A live parameter varies from frame to frame without compiling again, which
a baked LUT cannot do. The kernel takes each grading step in its chain as
arguments after `n`, in chain order. OCIO folds an op at its identity into
nothing, and it bakes any other setting into the op. So the compiler cuts
the kernel at each grading step. The conversions between two grading steps
run as OCIO's shader for them, and the grading step runs between them with
its arguments. The cut costs a few arithmetic operations per pixel that
OCIO would otherwise have merged across the step.

An exposure step is OCIO's linear `ExposureContrast` in stops, so the
kernel multiplies light by `2 ** stops`, unclamped. A CDL step is an ASC
CDL, which clamps the graded picture to the unit interval. Each live step
adds a tag to the entry point's name, so a launch that leaves an argument
out fails to find the entry point:

| Step | Tag | Argument |
| --- | --- | --- |
| Exposure | `exp` | `float stops` |
| CDL | `cdl` | `Grade g`: slope, offset, and power as three floats each, then saturation |

A primary or tone step is OCIO's own `GradingPrimary` or `GradingTone`,
made dynamic. Its arguments are OCIO's uniforms for the op, described
below, and its tag is `primary` or `tone`.

The chain in [Compile a chain](#compile-a-chain) publishes
`apply_cdl_exp_f32` and `apply_cdl_exp_f16`. Each takes `Grade g, float
stops` after `n`. A chain with no grading step publishes `apply_f32` and
`apply_f16`. A second CDL or exposure step takes a numbered name, such as
`stops2`. The record's `arguments` list each one with the step it drives,
its type, and its default.

A config can also declare a property dynamic, and the kernel takes that
property live too. OCIO's shader takes the property as a uniform. The
kernel takes each scalar, three-component, or flag uniform as an argument
of the matching type (`float`, `vec3`, or `bool`), defaulting to the
config's value. The argument sits at the place of the conversion or view
that carries it. The record lists it with the property it belongs to, such
as `EXPOSURE`, `GRADING_PRIMARY`, or `GRADING_TONE`. Each property adds a
tag to the entry point's name: `exposure`, `contrast`, `gamma`, `primary`,
or `tone`.

```text
// ocio_codegen.entry.f32: apply_exposure_f32
// ocio_codegen.arguments: float ocio_exposure_contrast_exposureVal = 0.5 (EXPOSURE)
```

OCIO drives one property of each kind per processor. So if more than one
segment of a chain carries the same kind, the compiler refuses the chain
and names the kind. `compile --verify` holds the kernel against OCIO's
processor at the config's value, and with each property set away from it,
at the same setting on both sides.

The kernel takes a dynamic `GradingPrimary` and `GradingTone`, whether a
step places it or the config declares it, as arguments. It refuses the two
curve families, `GradingRGBCurve` and `GradingHueCurve`, whether a chain
file places one as an `rgb_curve` or `hue_curve` step or the config declares
it. OCIO passes a dynamic curve's control points as arrays, and the refusal
names the array. A static curve's shader declares int
arrays that the transpiler doesn't rewrite, and the refusal names the
curve.

## How it works

The kernel is transpiled from the shader that OCIO's own GPU renderer
emits, so its math has the same author as OCIO's graphics path. The
compiler asks OCIO for the transform's shader, rewrites it as CUDA, embeds
its lookup tables, and adds planar RGB entry points. The `.cu` file is
self-contained, so NVRTC compiles it with `--use_fast_math` and no include
paths.

Kernel coverage is therefore OCIO's shader coverage, less what the
transpiler refuses by name. It refuses the two grading curve families, static
or dynamic, and a 3D table. The pinned config holds neither, so each
of its 159 transforms produces a kernel that compiles and verifies.

Vendor differences are coefficients, not code. RED Log3G10, ARRI LogC4,
CanonLog3, Apple Log, and BMDFilm are all one parametric `LogCamera` op
with different numbers, which OCIO's shader carries as literals. Adding a
camera is therefore a config update.

The census reports, for any config, the ops OCIO runs for each transform
and whether the kernel transpiles it, naming the blocker where it does not.
To reproduce the census for a config of your choice, run:

```sh
ocio-codegen census [--config URI]
```

## Kernel cost

The `bench` command times the kernel on the GPU at 4K float32, either for
every transform in a config or for one transform named the way `compile`
names it. Each row reports the kernel's median GPU time per frame, which
CUDA events recorded either side of the launch measure, with input and
output resident on the device. The report opens with the device, the CUDA
driver, NVRTC, and OCIO versions, because each of them moves the numbers.
`--output` also writes the report as a Markdown table.

```sh
ocio-codegen bench --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)"
ocio-codegen bench --output cost.md
```

Across the pinned config's 159 transforms, one run on an RTX 6000 Ada with
CUDA driver 13.5, NVRTC 13.5, and OCIO 2.6 measured the following:

| Fastest | Median | Slowest |
| ---: | ---: | ---: |
| 0.252 ms | 0.257 ms | 0.304 ms |

The slowest transform, an ACES 2.0 HDR view, takes 1.2 times the median,
because one pass over the frame bounds every transform.

## Verification

OCIO's own CPU processor is the oracle. Every kernel is held against it
over a generated lattice of inputs. The lattice includes out-of-range
values, values on either side of zero, and every op's breakpoints. A kernel
has to agree within 2e-4 absolute or 1e-3 relative, whichever is looser,
because GPU transcendental functions aren't the CPU's math library. Both
bounds are needed. These transforms cross zero, where a relative measure is
meaningless, and they also reach 1e8, where an absolute one is.

Coverage is asserted rather than sampled. `verify` transpiles every
transform in a config and runs its kernel against OCIO on the GPU, so each
transform either verifies or is refused naming what blocks it, and none is
skipped. No sample is skipped either. Where a transform overflows float32,
the kernel has to return the same kind of answer the reference did, so
`+inf` matches `+inf` and not `-inf`. A kernel with no finite sample to
compare doesn't verify at all.

```sh
ocio-codegen verify [--config URI]
```

Against the pinned ACES studio config, the result is **159 verified, 0
refused, 0 failed, 0 skipped, 159 total**.

On a machine with a GPU, the test suite runs every kernel on the device.
The `gpu` workflow runs it on a self-hosted GPU runner, for every pull
request from a branch of this repository and for every push to `main`.
Without a device, the suite still compiles all 159 kernels with NVRTC.

The suite also renders one ACES 2.0 view from each of the config's 18 log
encodings, and the kernel agrees from all 18. A log value near 10 or more
decodes past float32's range, and OCIO renders that overflowed highlight
black: the alpha row of its 4x4 matrices multiplies the infinite channel by
zero, so alpha becomes NaN, and the next matrix carries the NaN into the
color
([OpenColorIO #166](https://github.com/AcademySoftwareFoundation/OpenColorIO/issues/166)).
The kernel is OCIO's own shader, so it renders these pixels black too.

## Untrusted configs

Loading a config means trusting it. An OCIO config may reference LUT files
by relative path, and OCIO reads them from wherever the config's search
path points. So `--config` on an untrusted file is a local file read on that
file's terms, not on this compiler's. Point the compiler only at configs
you would run `ociocheck` on.

## Development

Run the CI gate with `tools/ci.sh`. It runs Ruff and the test suite under
Python 3.12. The suite compiles kernels with NVRTC, which has no macOS
build, so run the gate on Linux. The design is recorded in [SPEC.md](SPEC.md), and the
planned work in [ROADMAP.md](ROADMAP.md).

## License

BSD-3-Clause, matching OpenColorIO. No dependency is copyleft.
