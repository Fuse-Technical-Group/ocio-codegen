# ocio-codegen

> [SPEC.md](SPEC.md) (system specification)
> | [ROADMAP.md](ROADMAP.md) (planned work)

Compile an [OpenColorIO](https://opencolorio.org) transform into a fused
GPU compute kernel, and optionally into an ONNX graph for an inference
executor.

OCIO is the industry's color transform database: every camera vendor's log
encoding, every ACES working space, every display transform. Its GPU output
is a fragment of shading language (GLSL, HLSL, Cg or MSL) that runs inside
a graphics context.

A real-time image pipeline that runs on GPU compute, such as video playback,
a compositor, a renderer's output stage or a model's pre- and
post-processing, has no graphics context. Without one, it has to choose
between an OpenGL interop round trip on every frame, a baked LUT that cannot
carry a live parameter, or reimplementing vendor curves by hand.
`ocio-codegen` compiles the transform into the pipeline's own execution
environment instead. OCIO and the config run once, at compile time, and the
artifact carries the transform's coefficients and tables as constants, so a
change to the config means recompiling. At run time, the kernel needs only
NVRTC and a CUDA device, and the graph needs only an ONNX executor. The
compiler writes two artifacts:

- **A fused CUDA kernel** is the primary artifact. It runs the whole
  transform as one pass over the frame on an NVIDIA device, on the stream
  the pipeline already uses, and it takes a live exposure and grade as
  arguments.
- **An ONNX graph** is the artifact for an inference executor. It runs
  under ONNX Runtime, TensorRT, or anything else that reads ONNX, and it
  merges into a model's own graph, so the executor runs color and the
  network as one model.

The three execution environments rank in that order. Compute is the
default, because one kernel pass costs the same few tenths of a millisecond
at 4K whatever the transform. Graphics stays with OCIO: an application that
already holds a graphics context runs OCIO's shaders directly and needs
nothing from this project. The graph serves a pipeline whose color has to
live inside a model, or that has an ONNX executor but no CUDA device. On a
node-by-node executor it pays a pass over the frame per node, and even a
fusing executor such as TensorRT runs an ACES 2.0 display render at about
25 times the kernel's cost. `ocio-codegen bench` measures both on the device
in use.

OCIO stays the authority for what a transform *is*. This project only
changes what can execute it.

## How it works

### Kernel

The kernel is transpiled from the shader OCIO's own GPU renderer emits, so
its math has the same author as OCIO's graphics path. The compiler asks OCIO
for the transform's shader, rewrites it as CUDA, embeds its lookup tables,
and adds planar RGB entry points. The `.cu` file is self-contained: NVRTC
compiles it with `--use_fast_math` and no include paths.

Kernel coverage is therefore OCIO's shader coverage, less what the
transpiler refuses by name: a dynamic property, which OCIO's shader takes as
a uniform, and a 3D table. The pinned config holds neither, so every one of
its 159 transforms produces a kernel that compiles and verifies.

### Graph

The graph is emitted op by op, because ONNX has no shader to start from.
OCIO reports a transform as a list of typed ops with readable parameters.
Measured across the ACES Studio config — 159 transforms, every color space
in both directions plus every display view — that list uses **nine op
labels, and needs no 3D LUT at all**. `FixedFunction` is counted as its two
styles, which are unrelated transforms sharing a class:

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
| closed-form ops only | 111 |
| `Lut1D`, half-domain | 37 |
| `Lut1D`, uniform | 3 |
| a fixed function, no table | 8 |

**Six closed-form emitters reach 111 of the 159 transforms with no lookup
table at all** — every camera log encoding, every ACES working space,
sRGB and the gamma displays. `Lut1D` adds 40 more and costs
several times as much, because 37 of the 40 `Lut1D` ops are half-domain:
65536 entries indexed by the float16 *bit pattern* of the input, which
standard ONNX has no cast to reach. OCIO hits the same wall on GLSL 1.2
and reconstructs the index arithmetically; the graph follows its shaders
rather than inventing a second answer. An inverse table inverts once at
compile time, onto that same half domain, so running a transform backwards
costs no run-time search.

Vendor differences are **coefficients, not code**: RED Log3G10, ARRI
LogC4, CanonLog3, Apple Log and BMDFilm are all one parametric
`LogCamera` op with different numbers, which OCIO supplies. Adding a
camera is a config update.

An op the graph does not emit is **refused by name at compile**, not
approximated, and the name is the style rather than the class — so
`REC2100_SURROUND` and `ACES_OUTPUT_TRANSFORM_20` are two entries rather
than one `FixedFunction`. Nothing in the pinned config is refused. The
boundary is still an op set rather than a category, because that is what
makes it predictable for a config you supply: the answer names the op that
blocks you, not the kind of transform it belongs to.

Reproduce the split for a config of your choice:

```sh
ocio-codegen census [--config URI]
```

## Usage

Compile a color space pair or a display view. `--cuda` writes the kernel
and `--onnx` writes the graph; name either or both. `--verify` holds every
artifact against OCIO's CPU processor before writing anything. Verifying a
kernel compiles and runs it, which needs a CUDA device and the `cuda` extra:

```sh
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" \
    --cuda aces.cu --verify
ocio-codegen compile --from "Log3G10 REDWideGamutRGB" --to ACEScg --cuda red.cu --verify
ocio-codegen compile --display "Rec.2100-HLG - Display" --view "Video (colorimetric)" \
    --cuda hlg.cu --onnx hlg.onnx --verify
```

The kernel publishes two entry points, `apply_f32` and `apply_f16`, for
float32 and float16 frames. Each takes the input plane, the output plane and
the pixel count `n`, with the frame laid out planar: all of R, then all of
G, then all of B. Launch one thread per pixel, on any block size; a thread
past `n` returns at once.

A transform the compiler cannot carry is refused and exits non-zero. The
kernel refuses a shader it cannot transpile, such as one carrying a 3D LUT,
naming each blocking uniform or table. The graph refuses an op it does not
emit, naming the op, the transform and its endpoints:

```text
GradingPrimary is not emitted by this compiler, so 'ACES2065-1 -> a graded space' is refused rather than approximated
```

From Python, two entry points compile the kernel and return its record:

```python
from ocio_codegen import compile_colorspaces, compile_display_view

kernel = compile_display_view(
    "sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)", src="Log3G10 REDWideGamutRGB"
)
kernel.source, kernel.target, kernel.view  # what it converts between
[entry.name for entry in kernel.entry_points]  # ["apply_f32", "apply_f16"]
with open("aces.cu", "w") as artifact:
    artifact.write(kernel.code)
```

Both take `config=` — a built-in URI or a file path — and raise
`AddressError` for a name the config does not carry, `UnsupportedOpError`
for a transform the compiler refuses. The record also carries the config's
name and URI, the target's encoding, the OCIO version, each entry point's
live arguments in launch order, and `device_function`: the per-pixel
`__device__ vec3 apply_pixel(vec3 rgb, ...)` that both entry points call.
A pipeline compiling the source into a kernel of its own calls it per pixel
in place of a launch. The source's header comment carries the same facts
under keys prefixed `ocio_codegen.`, so a stored file still says what it was
compiled from.

The graph is float32, three channels, with batch and spatial dimensions
free, and records the config that produced it in its `metadata_props`.

## Live parameters

A live parameter varies per frame without recompiling, which a baked LUT
cannot do. Both artifacts take one, in different ways.

The kernel takes a live exposure and a live grade, which lead the transform.
`--exposure` puts OCIO's linear `ExposureContrast` ahead of the transform,
in stops, so the kernel multiplies scene-linear light by `2 ** stops`,
unclamped. `--grade ASC` leads a display render, and only a display
render, with an ASC CDL. Each one changes the entry point's name and adds an
argument after `n`, in the order they lead the render:

| Request | Entry points | Arguments after `n` |
| --- | --- | --- |
| plain | `apply_f32`, `apply_f16` | none |
| `--exposure` | `apply_exp_f32`, `apply_exp_f16` | `float stops` |
| `--grade ASC` | `apply_cdl_f32`, `apply_cdl_f16` | `Grade g`: slope, offset and power as three floats each, then saturation |
| both | `apply_exp_cdl_f32`, `apply_exp_cdl_f16` | `float stops`, `Grade g` |

```sh
ocio-codegen compile --from ACEScg --to ACEScg --exposure --cuda gain.cu
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" \
    --exposure --grade ASC --cuda graded.cu --verify
```

The kernel refuses a dynamic property that a config declares, because OCIO's
shader takes it as a uniform. The graph carries those.

### Graph inputs

The graph takes the same exposure and grade, and a config's own dynamic
properties besides, as graph *inputs*.

`ExposureContrast` carries `EXPOSURE`, `CONTRAST`, and `GAMMA`; ASC CDL
carries `CDL_SLOPE`, `CDL_OFFSET`, `CDL_POWER`, and `CDL_SATURATION`. Each
is an ONNX input backed by an initializer holding the config's own value,
so an input left unbound reads that default. `compile` names them:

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

From Python, `parameters(model)` answers the same question off a graph that
`compile --onnx` wrote, and a runtime binds them the way it binds the image:

```python
import onnx

from ocio_codegen import parameters

model = onnx.load("graded.onnx")
parameters(model)  # {"EXPOSURE": array([0.5], dtype=float32), ...}
session.run(None, {"input": image, "EXPOSURE": [1.5]})
```

ONNX Runtime's CPU and CUDA providers apply a bound value. Its TensorRT and
TensorRT RTX providers ignore it and run the stored default, because both
compile an input backed by an initializer as a constant. Under either
TensorRT provider, a live parameter keeps the value it was compiled with
([#46](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/46)).

A knob needs an op to hang on, and OCIO drops an op set to its own identity
before the compiler sees it. So a template config whose grade is neutral —
exposure 0, contrast 1, slope `[1, 1, 1]` — compiles to a graph with no
inputs at all. A grade already off its identity is unaffected. To keep a
neutral one, either author it at the value the grade starts from, or declare
it dynamic, which OCIO's config syntax spells by *omitting* the parameter:

```yaml
# exposure is dynamic; the op survives and the graph carries all three knobs
from_scene_reference: !<ExposureContrastTransform> {style: linear, contrast: 1, gamma: 1}
```

A CDL has no such declaration — OCIO defines no dynamic property for one —
so a neutral CDL meant to be driven has to be authored off its identity.

`--exposure` and `--grade` lead the graph the same way they lead the kernel,
taken as the `EXPOSURE` input and the four `CDL_*` inputs. From Python, both
entry points take `exposure=True` for the kernel, and `compile_display_view`
takes `grade="ASC"`:

```sh
ocio-codegen compile --from ACEScg --to ACEScg --exposure --onnx gain.onnx
```

The four `GRADING_*` families are compiled into neither artifact, because
their parameters are control points rather than values. Each refuses by
name until a consumer needs curve-based grading rather than CDL.

## Choosing an artifact

Use the kernel unless the color has to live inside a model's graph, or the
pipeline has an ONNX executor and no CUDA device. `bench` puts a number on
that choice: it times both artifacts at 4K float32 on the GPU, for every
transform in a config or for one request named the way `compile` names it.
The graph runs under ONNX Runtime on whichever GPU execution provider the
environment carries:

- With the `bench-rtx` extra, under NVIDIA's TensorRT RTX provider. The extra
  installs the provider's plugin package beside `onnxruntime`. The plugin
  bundles TensorRT RTX, so it needs no separate TensorRT install.
- With the `bench` extra, under TensorRT where its libraries load, and the
  CUDA provider otherwise. The extra installs `onnxruntime-gpu` in place of
  `onnxruntime`.

```sh
ocio-codegen bench --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)"
ocio-codegen bench --output cost.md
```

Each row reports the median frame time of each artifact and which costs
less. The report heads with the device, the execution provider and the
library versions, because each one moves the numbers.

`onnxruntime-gpu` and `onnxruntime` install the same module, so removing
one deletes files the other needs. `verify` and `bench-rtx` share
`onnxruntime` and sync together. If you switch an environment to or from
`bench`, reinstall the runtime as you switch:

```sh
uv sync --exact --extra bench --extra dev --reinstall-package onnxruntime-gpu
uv sync --exact --extra verify --extra bench-rtx --extra dev --reinstall-package onnxruntime
```

Three runs across the pinned config's 159 transforms, on an RTX 6000 Ada at
4K with ONNX Runtime 1.32, show the spread. Each row stands on its own: the
last column names the transforms that took more than twice that row's
median.

| Implementation | Fastest | Median | Slowest | Slower than twice the median |
| --- | ---: | ---: | ---: | --- |
| CUDA kernel, standalone | 0.26 ms | 0.27 ms | 0.32 to 0.34 ms | none |
| ONNX graph, CUDA provider | 0.27 ms | 3.0 ms | 63 ms | the 24 ACES 2.0 views, at 48 to 63 ms; the 24 transforms with a 1D table, at 6.6 to 16 ms |
| ONNX graph, TensorRT | 0.28 ms | 0.56 ms | 8.1 ms | the 24 ACES 2.0 views, at 6.7 to 8.1 ms |
| ONNX graph, TensorRT RTX, plugin 0.5.1 | 0.27 ms | 0.77 ms | 8.4 ms | the 24 ACES 2.0 views, at 6.8 to 8.4 ms |

The kernel's slowest transform takes 1.2 times its median, because one
pass over the frame bounds every transform. Under either TensorRT
compiler, the graph splits in two: the 135 transforms outside the ACES 2.0
views stay under 1 ms on TensorRT and 1.3 ms on TensorRT RTX, and the
ACES 2.0 render costs about ten times the median. The CUDA provider has no `Atan`
kernel, so each ACES 2.0 view copies the frame to the host and back, which
is about a quarter of its time. On the identity transforms, such as the
raw views, every implementation only copies the frame, so the four land
within 3% of each other.

For a graph, choose the row for the executor your pipeline uses and the
transforms it runs.

### Run the benchmark under TensorRT

ONNX Runtime 1.32's TensorRT provider links TensorRT 10 and CUDA 13. The
NGC image `nvcr.io/nvidia/tensorrt:26.05-py3` carries both. With the NVIDIA
Container Toolkit's CDI spec installed, run `bench` in it from the
repository root:

```sh
podman run --rm --device nvidia.com/gpu=all --security-opt label=disable \
  -v "$PWD":/src -w /src -e UV_PROJECT_ENVIRONMENT=/venv \
  nvcr.io/nvidia/tensorrt:26.05-py3 bash -c \
  'pip install -q uv && uv sync --frozen --extra bench && uv run --no-sync ocio-codegen bench --output cost.md'
```

The report's "Graph executor" row names the provider the session took.

## Verification

OCIO's own CPU processor is the oracle. Every emitted kernel and graph is
property-tested against it over a generated input lattice — out-of-range
values, values either side of zero, and every op's breakpoints — and must
agree within 2e-5 absolute or 1e-4 relative, whichever is looser. A kernel
is held to 2e-4 and 1e-3, because GPU transcendentals aren't the CPU's
math library. Both bounds are needed: these transforms cross zero, where a relative measure is
meaningless, and they also reach 1e8, where an absolute one is.

Coverage is asserted rather than sampled: every transform in a config
either verifies or refuses with a named op, and none are skipped. No sample
is skipped either — where a transform overflows float32, the graph must
return the same kind of answer the reference did, `+inf` against `+inf` and
not against `-inf`, and a graph with no finite sample to compare does not
verify at all.

```sh
ocio-codegen verify [--config URI]
```

Against the pinned ACES Studio config: **159 verified, 0 refused, 0
failed, 0 skipped, 159 total**.

On a machine with a GPU, the test suite runs every kernel on the device. It
also runs every graph under the GPU
execution provider the environment carries, TensorRT RTX with the
`bench-rtx` extra and TensorRT or CUDA with the `bench` extra, and holds it
to the kernel's tolerance. Every node runs on the GPU, and the CUDA provider
computes in full float32. Under TensorRT RTX and TensorRT, all 159 agree.
The CUDA provider has no kernel for `Atan`, the hue angle in each ACES 2.0
view, so it refuses those 24 graphs, and the other 135 agree. The `gpu`
workflow runs these tests, and the kernel's, on a self-hosted GPU runner
for every pull request from a branch of this repository and every push to
`main`.

The suite also renders one ACES 2.0 view from each of the config's 18 log
encodings. The kernel agrees from all 18. The graph disagrees from 11 of
them, the camera logs from ARRI, Blackmagic, DJI, Panasonic, RED and Sony,
on pixels whose log value decodes past float32's range, which takes a log
value near 10 or above
([#44](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/44)).
There the graph renders the overflowed highlight white, and OCIO renders it
black. OCIO's black comes from its 4x4 matrices: the alpha row multiplies
the infinite channel by zero, alpha becomes NaN, and the next matrix carries
that NaN into the color, which the final clamp turns into 0
([OpenColorIO #166](https://github.com/AcademySoftwareFoundation/OpenColorIO/issues/166)).
The kernel is OCIO's own shader, so it renders these pixels black too.

## Trusting a config

Loading a config is trusting it. An OCIO config may reference LUT files by
relative path, and OCIO reads them from wherever the config's search path
points — so `--config` on an untrusted file is a local file read on that
file's terms, not this compiler's. Point it at configs you would run
`ociocheck` on.

## Status

Coverage is complete for the pinned config: every one of its 159
transforms compiles to a kernel and to a graph, and each verifies against
OCIO's CPU processor, including the ACES 2.0 display renderings. The kernel
takes a live exposure and ASC CDL. The graph takes those, and a config's own
dynamic properties besides, each swept against the oracle rather
than checked at its default. The curve-shaped
`GRADING_*` families are deferred until a consumer needs one, and refuse by
name meanwhile. Packaging is what is left in [ROADMAP.md](ROADMAP.md).

## License

BSD-3-Clause, matching OpenColorIO. `onnx` is Apache-2.0. No copyleft
dependencies.
