# ocio-codegen

ocio-codegen compiles a color transform from an
[OpenColorIO](https://opencolorio.org) (OCIO) config into code that runs
inside a GPU image pipeline. Its primary output is a fused CUDA kernel, and
it can also write an ONNX graph for an inference executor. OCIO stays the
authority for what a transform *is*. This project changes only where the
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

OCIO and the config run once, at compile time. The output carries the
transform's coefficients and tables as constants, so a change to the config
means compiling again. At run time, the kernel needs only NVRTC (NVIDIA's
run-time CUDA compiler) and a CUDA device, and the graph needs only an ONNX
executor. The compiler writes two artifacts:

- **A fused CUDA kernel** runs the whole transform as one pass over the
  frame on an NVIDIA device. It runs on the stream the pipeline already
  uses, and it takes each live exposure and grade in the chain as an
  argument.
- **An ONNX graph** runs under ONNX Runtime, TensorRT, or anything else
  that reads ONNX. It merges into a model's own graph, so the executor runs
  color and the network as one model.

Prefer the kernel, because one kernel pass costs the same few
tenths of a millisecond at 4K whatever the transform. A program that
already holds a graphics context needs neither artifact, because it can run
OCIO's shaders directly. The graph serves a pipeline whose color has to live
inside a model, or one that has an ONNX executor but no CUDA device.
[Choosing an artifact](#choosing-an-artifact) compares the two.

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

The base install compiles both artifacts. Running them needs more, so each
runtime is an optional extra:

| Extra | Adds | Needed for |
| --- | --- | --- |
| `verify` | ONNX Runtime | Holding a graph against OCIO, with `--verify` or `verify` |
| `cuda` | CUDA Python bindings and NVRTC | Compiling and running a kernel, with `--verify` |
| `bench` | `onnxruntime-gpu`, and `cuda` | Timing both artifacts under TensorRT or the CUDA provider |
| `bench-rtx` | The TensorRT RTX provider, and `cuda` | Timing both artifacts under TensorRT RTX, on Linux |

`bench` conflicts with both `verify` and `bench-rtx`, because
`onnxruntime-gpu` and `onnxruntime` install the same Python module. Both
`bench` extras need Python 3.11 or later, and neither installs on macOS.
NVIDIA publishes no macOS build of NVRTC, so on a Mac the compiler writes
kernel source but cannot compile or run it.

## Usage

### Compile a transform

Name a color space pair with `--from` and `--to`, or a display view with
`--display` and `--view`. Then name the artifacts to write: `--cuda`
writes the kernel, and `--onnx` writes the graph. With `--verify`, the
compiler holds every artifact against OCIO's CPU processor before writing
anything. Verifying a kernel compiles and runs it, which needs a CUDA
device and the `cuda` extra.

```sh
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" \
    --cuda aces.cu --verify
ocio-codegen compile --from "Log3G10 REDWideGamutRGB" --to ACEScg --cuda red.cu --verify
ocio-codegen compile --display "Rec.2100-HLG - Display" --view "Video (colorimetric)" \
    --cuda hlg.cu --onnx hlg.onnx --verify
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
non-zero. The kernel refuses a shader it cannot transpile, such as one that
carries a 3D LUT or a dynamic curve, and names each blocking uniform or
table. The graph refuses an op it does not emit, and names the op, the
transform, and its endpoints:

```text
GradingPrimary is not emitted by this compiler, so 'ACES2065-1 -> a graded space' is refused rather than approximated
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

Each step takes one of four shapes:

| Step | Keys | Runs |
| --- | --- | --- |
| Conversion | `from`, `to` | The config's conversion between two color spaces |
| View | `from`, `display`, `view` | The config's display view, from a color space |
| CDL | `cdl` (the style, `ASC`), and optionally `slope`, `offset`, and `power` as three numbers each, and `saturation` | A live ASC CDL |
| Exposure | `exposure`, in stops | A live linear exposure |

Each conversion and view starts in the color space where the step before it
ends. The compiler compares spaces by the config's canonical names, so an
alias or a role meets the space it names. A view ends in the color space it
renders into. If two steps meet in different spaces, the compiler refuses
the chain and names both spaces.

A CDL or an exposure runs in whatever space the chain is in at that point.
The settings it names become its arguments' defaults. A misspelled key is
refused rather than read as a default.

```sh
ocio-codegen compile --chain chain.json --cuda chain.cu --verify
```

For a chain, `--verify` holds the kernel at the settings the chain names
and at settings away from them, so the verdict covers each knob across its
range. The graph carries no live step, so it refuses a chain with a CDL or
an exposure. Compile that chain's kernel instead.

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

The graph is float32 with three channels, and its batch and spatial
dimensions are free. Its `metadata_props` record the config that produced
it.

## Live parameters

A live parameter varies from frame to frame without compiling again, which
a baked LUT cannot do. Both artifacts take live parameters, in different
ways.

### Kernel arguments

The kernel takes each CDL and exposure step in its chain as an argument
after `n`, in chain order. OCIO folds an op at its identity into nothing,
and it bakes any other setting into the op. So the compiler cuts the kernel
at each live step. The conversions between two live steps run as OCIO's
shader for them, and the live step runs between them as an argument. The
cut costs a few arithmetic operations per pixel that OCIO would otherwise
have merged across the step.

An exposure step is OCIO's linear `ExposureContrast` in stops, so the
kernel multiplies light by `2 ** stops`, unclamped. A CDL step is an ASC
CDL, which clamps the graded picture to the unit interval. Each live step
adds a tag to the entry point's name, so a launch that leaves an argument
out fails to find the entry point:

| Step | Tag | Argument |
| --- | --- | --- |
| Exposure | `exp` | `float stops` |
| CDL | `cdl` | `Grade g`: slope, offset, and power as three floats each, then saturation |

The chain in [Compile a chain](#compile-a-chain) publishes
`apply_cdl_exp_f32` and `apply_cdl_exp_f16`. Each takes `Grade g, float
stops` after `n`. A chain with no live step publishes `apply_f32` and
`apply_f16`. A second step of the same kind takes a numbered name, such as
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

### Graph inputs

The graph takes a config's own dynamic properties as graph *inputs*.
`ExposureContrast` carries `EXPOSURE`, `CONTRAST`, and `GAMMA`, and ASC CDL
carries `CDL_SLOPE`, `CDL_OFFSET`, `CDL_POWER`, and `CDL_SATURATION`. Each
is an ONNX input backed by an initializer that holds the config's own
value, so an input left unbound reads that default. `compile` names them:

```text
live parameters (bind to vary per frame; unbound reads the default):
  EXPOSURE        0.5
  CONTRAST        1.2
  GAMMA           1
  CDL_SLOPE       1.1, 1, 0.9
  CDL_OFFSET      0, 0, 0
  CDL_POWER       1.2, 1, 0.8
  CDL_SATURATION  1.3
```

From Python, `parameters(model)` reads the same list from a graph that
`compile --onnx` wrote. A runtime binds the parameters the way it binds the
image:

```python
import onnx

from ocio_codegen import parameters

model = onnx.load("graded.onnx")
parameters(model)  # {"EXPOSURE": array([0.5], dtype=float32), ...}
session.run(None, {"input": image, "EXPOSURE": [1.5]})
```

ONNX Runtime's CPU and CUDA providers apply a bound value. Its TensorRT and
TensorRT RTX providers ignore the value and run the stored default, because
both compile an input backed by an initializer as a constant. Under either
TensorRT provider, a live parameter keeps the value it was compiled with
([#46](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/46)).

A parameter needs an op to hang on, and OCIO drops an op set to its own
identity before the compiler sees it. So a template config whose grade is
neutral (exposure 0, contrast 1, slope `[1, 1, 1]`) compiles to a graph
with no inputs at all. A grade already away from its identity is
unaffected. To keep a neutral grade live, author it at the value the grade
starts from, or declare it dynamic. OCIO's config syntax declares a
parameter dynamic by *omitting* it:

```yaml
# exposure is dynamic; the op survives and the graph carries all three knobs
from_scene_reference: !<ExposureContrastTransform> {style: linear, contrast: 1, gamma: 1}
```

OCIO defines no dynamic property for a CDL. So a neutral CDL that a
pipeline means to drive has to be authored away from its identity.

The graph emits none of the four `GRADING_*` families. The kernel takes a
config's dynamic `GradingPrimary` and `GradingTone` as arguments. It
refuses the two curve families, `GradingRGBCurve` and `GradingHueCurve`,
because OCIO passes their control points as arrays, and the refusal names
the array.

## How it works

### Kernel

The kernel is transpiled from the shader that OCIO's own GPU renderer
emits, so its math has the same author as OCIO's graphics path. The
compiler asks OCIO for the transform's shader, rewrites it as CUDA, embeds
its lookup tables, and adds planar RGB entry points. The `.cu` file is
self-contained, so NVRTC compiles it with `--use_fast_math` and no include
paths.

Kernel coverage is therefore OCIO's shader coverage, less what the
transpiler refuses by name. It refuses a curve that OCIO's shader takes as
an array uniform, and a 3D table. The pinned config holds neither, so each
of its 159 transforms produces a kernel that compiles and verifies.

### Graph

ONNX has no shader to start from, so the graph is emitted op by op. OCIO
reports a transform as a list of typed ops with readable parameters. The
ACES studio config holds 159 transforms: every color space in both
directions, plus every display view. Across all of them, that list uses
**nine op labels, and no 3D LUT at all**. `FixedFunction` is counted as its
two styles, because they are unrelated transforms that share a class:

| Op | Occurrences |
| --- | --- |
| `Matrix` | 186 |
| `Range` | 52 |
| `Lut1D` | 40 |
| `Exponent` | 26 |
| `ExponentWithLinear` | 24 |
| `LogCamera` | 24 |
| `FixedFunction[ACES_OUTPUT_TRANSFORM_20]` | 24 |
| `FixedFunction[REC2100_SURROUND]` | 5 |
| `Log` | 4 |

Counting ops understates the reach, though. What matters is how the
transforms partition:

| Transform class | Count |
| --- | --- |
| Closed-form ops only | 111 |
| `Lut1D`, half-domain | 37 |
| `Lut1D`, uniform | 3 |
| A fixed function, no table | 8 |

**Six closed-form emitters reach 111 of the 159 transforms with no lookup
table at all.** Those transforms include every camera log encoding, every
ACES working space, sRGB, and the gamma displays. `Lut1D` adds 40 more and
costs several times as much. That is because 37 of the 40 `Lut1D` ops are
half-domain: 65536 entries indexed by the float16 *bit pattern* of the
input, which standard ONNX has no cast to reach. OCIO meets the same limit
on GLSL 1.2 and reconstructs the index arithmetically. The graph follows
OCIO's shaders rather than inventing a second answer. An inverse table
inverts once at compile time, onto that same half domain, so running a
transform backwards costs no run-time search.

Vendor differences are **coefficients, not code**. RED Log3G10, ARRI
LogC4, CanonLog3, Apple Log, and BMDFilm are all one parametric `LogCamera`
op with different numbers, which OCIO supplies. Adding a camera is
therefore a config update.

The graph **refuses an op it does not emit by name**, at compile time,
rather than approximating it. The name is the style rather than the class,
so `REC2100_SURROUND` and `ACES_OUTPUT_TRANSFORM_20` are two entries rather
than one `FixedFunction`. Nothing in the pinned config is refused. The
boundary is still a set of ops rather than a category, because that keeps
it predictable for a config you supply. The refusal names the op that
blocks you, not the kind of transform it belongs to.

To reproduce the census for a config of your choice, run:

```sh
ocio-codegen census [--config URI]
```

## Choosing an artifact

Use the kernel, unless the color has to live inside a model's graph or the
pipeline has an ONNX executor and no CUDA device. On an executor that runs
node by node, the graph pays a pass over the frame for each node. Even a
fusing executor such as TensorRT runs an ACES 2.0 display render at about
25 times the kernel's cost.

The `bench` command puts a number on that choice. It times both artifacts
at 4K float32 on the GPU, either for every transform in a config or for one
transform named the way `compile` names it. The graph runs under ONNX
Runtime, on whichever GPU execution provider the environment carries:

- With the `bench-rtx` extra, the graph runs under NVIDIA's TensorRT RTX
  provider. The extra installs the provider's plugin package beside
  `onnxruntime`. The plugin bundles TensorRT RTX, so it needs no separate
  TensorRT install.
- With the `bench` extra, the graph runs under TensorRT where its libraries
  load, and under the CUDA provider otherwise. The extra installs
  `onnxruntime-gpu` in place of `onnxruntime`.

```sh
ocio-codegen bench --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)"
ocio-codegen bench --output cost.md
```

Each row reports the median frame time of each artifact, and which one
costs less. The report opens with the device, the execution provider, and
the library versions, because each of them moves the numbers.

The `onnxruntime-gpu` and `onnxruntime` packages install the same module,
so removing one deletes files the other needs. `verify` and `bench-rtx`
share `onnxruntime`, so they sync together. If you switch an environment to
or from `bench`, reinstall the runtime as you switch:

```sh
uv sync --exact --extra bench --extra dev --reinstall-package onnxruntime-gpu
uv sync --exact --extra verify --extra bench-rtx --extra dev --reinstall-package onnxruntime
```

The following table shows the spread across the pinned config's 159
transforms, from three runs with ONNX Runtime 1.32 on an RTX 6000 Ada at
4K. Each row stands on its own, and the last column names the
transforms that took more than twice that row's median.

| Implementation | Fastest | Median | Slowest | Slower than twice the median |
| --- | ---: | ---: | ---: | --- |
| CUDA kernel, standalone | 0.26 ms | 0.27 ms | 0.32 to 0.34 ms | None |
| ONNX graph, CUDA provider | 0.27 ms | 3.0 ms | 63 ms | The 24 ACES 2.0 views, at 48 to 63 ms; the 24 transforms with a 1D table, at 6.6 to 16 ms |
| ONNX graph, TensorRT | 0.28 ms | 0.56 ms | 8.1 ms | The 24 ACES 2.0 views, at 6.7 to 8.1 ms |
| ONNX graph, TensorRT RTX, plugin 0.5.1 | 0.27 ms | 0.77 ms | 8.4 ms | The 24 ACES 2.0 views, at 6.8 to 8.4 ms |

The kernel's slowest transform takes 1.2 times its median, because one pass
over the frame bounds every transform. Under either TensorRT compiler, the
graph splits in two. The 135 transforms outside the ACES 2.0 views stay
under 1 ms on TensorRT and 1.3 ms on TensorRT RTX, and the ACES 2.0 render
costs about ten times the median. The CUDA provider has no `Atan` kernel.
So each ACES 2.0 view copies the frame to the host and back, which takes
about a quarter of its time. On the identity transforms, such as the raw
views, every implementation only copies the frame, so all four land within
3% of each other.

For a graph, choose the row for the executor your pipeline uses and the
transforms it runs.

### Run the benchmark under TensorRT

ONNX Runtime 1.32's TensorRT provider links TensorRT 10 and CUDA 13, and
the NGC image `nvcr.io/nvidia/tensorrt:26.05-py3` carries both. If the
NVIDIA Container Toolkit's CDI spec is installed, run `bench` in that image
from the repository root:

```sh
podman run --rm --device nvidia.com/gpu=all --security-opt label=disable \
  -v "$PWD":/src -w /src -e UV_PROJECT_ENVIRONMENT=/venv \
  nvcr.io/nvidia/tensorrt:26.05-py3 bash -c \
  'pip install -q uv && uv sync --frozen --extra bench && uv run --no-sync ocio-codegen bench --output cost.md'
```

The report's "Graph executor" row names the provider the session took.

## Verification

OCIO's own CPU processor is the oracle. Every emitted kernel and graph is
property-tested against it over a generated lattice of inputs. The lattice
includes out-of-range values, values on either side of zero, and every op's
breakpoints. A graph has to agree within 2e-5 absolute or 1e-4 relative,
whichever is looser. A kernel is held to 2e-4 and 1e-3, because GPU
transcendental functions aren't the CPU's math library. Both bounds are
needed. These transforms cross zero, where a relative measure is
meaningless, and they also reach 1e8, where an absolute one is.

Coverage is asserted rather than sampled. Every transform in a config
either verifies or is refused with a named op, and none is skipped. No
sample is skipped either. Where a transform overflows float32, the graph
has to return the same kind of answer the reference did, so `+inf` matches
`+inf` and not `-inf`. A graph with no finite sample to compare doesn't
verify at all.

```sh
ocio-codegen verify [--config URI]
```

Against the pinned ACES studio config, the result is **159 verified, 0
refused, 0 failed, 0 skipped, 159 total**.

On a machine with a GPU, the test suite runs every kernel on the device. It
also runs every graph under the GPU execution provider the environment
carries, and holds it to the kernel's tolerance. That provider is TensorRT
RTX with the `bench-rtx` extra, and TensorRT or CUDA with the `bench`
extra. Every node runs on the GPU, and the CUDA provider computes in full
float32. Under TensorRT RTX and TensorRT, all 159 graphs agree. The CUDA
provider has no kernel for `Atan`, the hue angle in each ACES 2.0 view. So
it refuses those 24 graphs, and the other 135 agree. The `gpu` workflow
runs these tests, and the kernel's, on a self-hosted GPU runner. It runs
for every pull request from a branch of this repository, and for every push
to `main`.

The suite also renders one ACES 2.0 view from each of the config's 18 log
encodings. The kernel agrees from all 18. The graph disagrees from 11 of
them: the camera logs from ARRI, Blackmagic, DJI, Panasonic, RED, and Sony
([#44](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/44)).
The disagreement is on pixels whose log value decodes past float32's range,
which takes a log value near 10 or more. There the graph renders the
overflowed highlight white, and OCIO renders it black.

OCIO's black comes from its 4x4 matrices. The alpha row multiplies the
infinite channel by zero, so alpha becomes NaN. The next matrix carries
that NaN into the color, and the final clamp turns it into 0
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

BSD-3-Clause, matching OpenColorIO. The `onnx` dependency is Apache-2.0,
and no dependency is copyleft.
