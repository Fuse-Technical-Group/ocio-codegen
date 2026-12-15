# ocio-codegen

> [SPEC.md](SPEC.md) (system specification)
> | [ROADMAP.md](ROADMAP.md) (planned work)

Compile an [OpenColorIO](https://opencolorio.org) transform into an ONNX
graph, a fused CUDA kernel, or both.

OCIO is the industry's color transform database — every camera vendor's
log encoding, every ACES working space, every display transform. Its
execution targets are all shading languages: GLSL, HLSL, Cg, MSL, OSL.
Each one needs a graphics context.

A CUDA-resident real-time image pipeline, such as video playback, a
compositor, a renderer's output stage or a model's pre- and post-processing,
has no graphics context. Without one, it has to choose between an OpenGL
interop round trip on every frame, a baked LUT that cannot carry a live
parameter, or reimplementing vendor curves by hand. `ocio-codegen` compiles
the transform instead. Neither artifact it writes needs a graphics context
or OCIO at execution time:

- **An ONNX graph** runs under ONNX Runtime, TensorRT, or anything else
  that reads ONNX, on any device. It merges into a model's own graph, so
  the executor fuses color with the network.
- **A fused CUDA kernel** runs the whole transform as one pass on an NVIDIA
  device, on the stream the pipeline already uses.

Which one costs less depends on the executor and the transform. An
executor that runs the graph node by node, such as ONNX Runtime's CUDA
provider, pays a pass over the frame per node. A fusing executor such as
TensorRT or TensorRT RTX closes most of that gap, but a short chain of ops
still costs two to three times the kernel. The ACES 2.0 display renders split the graph into
segments that no executor rejoins, so there the kernel costs a fraction of
the graph under any executor. The graph earns its place where it merges
into a model's graph, or where the consumer has no CUDA device.
`ocio-codegen bench` measures both on the device in use, so the choice
between them rests on a number.

OCIO stays the authority for what a transform *is*. This project only
changes what can execute it.

## How it works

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
and reconstructs the index arithmetically; the compiler follows its
shaders rather than inventing a second answer. An inverse table inverts
once at compile time, onto that same half domain, so running a transform
backwards costs no run-time search.

Vendor differences are **coefficients, not code**: RED Log3G10, ARRI
LogC4, CanonLog3, Apple Log and BMDFilm are all one parametric
`LogCamera` op with different numbers, which OCIO supplies. Adding a
camera is a config update.

An op the compiler does not emit is **refused by name at compile**, not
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

Compile a color space pair or a display view. `--onnx` writes the graph and
`--cuda` writes the kernel; name either or both. `--verify` holds every
artifact against OCIO's CPU processor before writing anything:

```sh
ocio-codegen compile --from "Log3G10 REDWideGamutRGB" --to ACES2065-1 --onnx graph.onnx --verify
ocio-codegen compile --display "sRGB - Display" --view "Un-tone-mapped" --onnx srgb.onnx
ocio-codegen compile --display "Rec.2100-HLG - Display" --view "Video (colorimetric)" --onnx hlg.onnx
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" --onnx aces.onnx
```

The kernel is transpiled from the shader OCIO's own GPU renderer emits, so
its math has the same author as the graph's. The `.cu` file is
self-contained: NVRTC compiles it with `--use_fast_math` and no include
paths, and it exposes planar RGB `apply_f32`/`apply_f16` entry points.
Verifying a kernel compiles, runs and holds it against the CPU processor,
which needs a CUDA device and the `cuda` extra. Every one of the pinned
config's 159 transforms produces a kernel that compiles and verifies:

```sh
ocio-codegen compile --display "sRGB - Display" --view "ACES 2.0 - SDR 100 nits (Rec.709)" \
    --cuda aces.cu --verify
ocio-codegen compile --from "Log3G10 REDWideGamutRGB" --to ACEScg \
    --onnx red.onnx --cuda red.cu --verify
```

A transform carrying an op the compiler does not emit is refused, naming
the op, the transform and its endpoints, and exits non-zero. The kernel
refuses the same way for a shader it cannot transpile, such as one carrying
a 3D LUT:

```text
GradingPrimary is not emitted by this compiler, so 'ACES2065-1 -> a graded space' is refused rather than approximated
```

The same two entry points from Python:

```python
import onnx

from ocio_codegen import compile_colorspaces, compile_display_view

onnx.save(compile_colorspaces("Log3G10 REDWideGamutRGB", "ACES2065-1"), "graph.onnx")
model = compile_display_view("sRGB - Display", "Un-tone-mapped", src="ACEScg")
```

Both take `config=` — a built-in URI or a file path — and raise
`AddressError` for a name the config does not carry, `UnsupportedOpError`
for an op the compiler does not emit. The graph is float32, three
channels, with batch and spatial dimensions free, and records the config
that produced it in its `metadata_props`.

## Live parameters

A transform's dynamic properties compile to graph *inputs*, so a grade
varies per frame without recompiling. This is what a baked LUT cannot do,
and it is why the emitted artifact is a graph rather than a table.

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

From Python, `parameters(model)` answers the same question off the artifact,
and any runtime binds them the way it binds the image:

```python
from ocio_codegen import compile_colorspaces, parameters

model = compile_colorspaces("ref", "graded", config="grade.ocio")
parameters(model)  # {"EXPOSURE": array([0.5], dtype=float32), ...}
session.run(None, {"input": image, "EXPOSURE": [1.5]})
```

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

A request can also lead any transform with an exposure that no config
declares. `--exposure` on the command line, or `exposure=True` from Python,
puts OCIO's linear `ExposureContrast` ahead of the transform, so the graph
takes `EXPOSURE` in stops and multiplies scene-linear light by `2 ** stops`,
unclamped. It works for a same-space request too, which leaves the gain
alone. The CUDA kernel takes the exposure as an argument too, under the
`apply_exp_*` entry points.

```sh
ocio-codegen compile --from ACEScg --to ACEScg --exposure --onnx gain.onnx
```

The four `GRADING_*` families are not emitted — their parameters are control
points rather than values. Each refuses by name, like any other op this
compiler does not emit, until a consumer needs curve-based grading rather
than CDL.

## Choosing an artifact

`bench` times both artifacts at 4K float32 on the GPU, for every transform
in a config or for one request named the way `compile` names it. The graph
runs under ONNX Runtime on whichever GPU execution provider the environment
carries:

- With the `bench-rtx` extra, under NVIDIA's TensorRT RTX provider. The extra
  installs the provider's plugin package beside `onnxruntime`. The plugin
  bundles TensorRT RTX, so it needs no separate TensorRT install.
- With the `bench` extra, under TensorRT where its libraries load, and the
  CUDA provider otherwise. The extra installs `onnxruntime-gpu` in place of
  `onnxruntime`.
- On macOS, with the `verify` extra, under Apple's Core ML provider, which
  the plain `onnxruntime` package carries. A Mac has no CUDA device, so the
  kernel's column reads `not run`.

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
4K with ONNX Runtime 1.32, show the spread, and one run under Core ML on an
Apple M2 Max adds the Mac. Each row stands on its own: the last column
names the transforms that took more than twice that row's median.

| Implementation | Fastest | Median | Slowest | Slower than twice the median |
| --- | ---: | ---: | ---: | --- |
| CUDA kernel, standalone | 0.26 ms | 0.27 ms | 0.32 to 0.34 ms | none |
| ONNX graph, CUDA provider | 0.27 ms | 3.0 ms | 63 ms | the 24 ACES 2.0 views, at 48 to 63 ms; the 24 transforms with a 1D table, at 6.8 to 15 ms |
| ONNX graph, TensorRT | 0.28 ms | 0.56 ms | 8.1 ms | the 24 ACES 2.0 views, at 6.7 to 8.1 ms |
| ONNX graph, TensorRT RTX, plugin 0.5.1 | 0.27 ms | 0.77 ms | 8.4 ms | the 24 ACES 2.0 views, at 6.8 to 8.4 ms |
| ONNX graph, Core ML, Apple M2 Max, one run | 1.8 ms | 32 ms | 6.6 s | the 24 ACES 2.0 views, at 4.6 to 6.6 s; the 24 transforms split into five to nine Core ML segments, at 177 to 319 ms |

The kernel's slowest transform takes 1.2 times its median, because one
pass over the frame bounds every transform. Under either TensorRT
compiler, the graph splits in two: the 135 transforms outside the ACES 2.0
views stay under 1 ms on TensorRT and 1.3 ms on TensorRT RTX, and the
ACES 2.0 render costs about ten times the median. The CUDA provider has no `Atan`
kernel, so each ACES 2.0 view copies the frame to the host and back, which
is about a quarter of its time. On the identity transforms, such as the
raw views, every implementation only copies the frame, so the four land
within 3% of each other.

Core ML runs the graph in pieces. ONNX Runtime's Core ML provider takes
only part of ONNX's operator set and leaves `Where`, `Less`, `Log`, `Exp`,
`Atan` and `Gather` to the CPU, so most graphs split into Core ML segments
with CPU work between them. The frame time follows the number of segments.
A matrix, which Core ML takes whole, costs 6.6 ms; a transform in two
segments costs about 40 ms; an ACES 2.0 view, in 18 or more, costs about
5 s. ONNX Runtime's own CPU provider renders the SDR view in 0.61 s, so on a
Mac the graph is portable rather than fast.

Choose the row for the executor your pipeline uses and the transforms it
runs.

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

### Run the benchmark on macOS

The `verify` extra's `onnxruntime` carries the Core ML provider on macOS,
so no other runtime is needed:

```sh
uv sync --extra verify
uv run ocio-codegen bench --output cost.md
```

The graph compiles as a Core ML program for the CPU and GPU. Core ML's
older format and the Neural Engine compute in half precision, which misses
the GPU tolerance. The kernel's column reads `not run`, because a Mac has
no CUDA device. At 4K the full config takes about an hour, most of it in
the ACES 2.0 views.

## Verification

OCIO's own CPU processor is the oracle. Every emitted graph and kernel is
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

On a machine with a GPU, the test suite also runs every graph under the GPU
execution provider the environment carries, and holds it to the kernel's
tolerance. That provider is TensorRT RTX with the `bench-rtx` extra,
TensorRT or CUDA with the `bench` extra, and Core ML on macOS with the
`verify` extra. All 159 agree under each of the four.

The suite also renders one ACES 2.0 view from each of the config's 18 log
encodings. The kernel agrees from all 18. The graph disagrees from 11 of
them, the camera logs from ARRI, Blackmagic, DJI, Panasonic, RED and Sony,
on pixels whose log value decodes past float32's range: there it answers 1
or NaN where OCIO answers 0
([#44](https://github.com/Fuse-Technical-Group/ocio-codegen/issues/44)).

## Trusting a config

Loading a config is trusting it. An OCIO config may reference LUT files by
relative path, and OCIO reads them from wherever the config's search path
points — so `--config` on an untrusted file is a local file read on that
file's terms, not this compiler's. Point it at configs you would run
`ociocheck` on.

## Status

Op coverage is complete for the pinned config: every one of its 159
transforms compiles to both artifacts, and each verifies against OCIO's CPU
processor — the closed-form ops, the sampled lookups, and both
`FixedFunction` styles, including the ACES 2.0 display renderings. A grade is live: exposure,
contrast, gamma, and the ASC CDL quartet emit as graph inputs, each swept
against the oracle rather than checked at its default. The curve-shaped
`GRADING_*` families are deferred until a consumer needs one, and refuse by
name meanwhile. Packaging is what is left in [ROADMAP.md](ROADMAP.md).

## License

BSD-3-Clause, matching OpenColorIO. `onnx` is Apache-2.0. No copyleft
dependencies.
