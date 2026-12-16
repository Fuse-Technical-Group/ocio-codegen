# ocio-codegen — System Specification

## Problem statement §spec:problem-statement
*Status: in progress*

OpenColorIO is the industry's color transform database: every camera
vendor's log encoding, every ACES working space, every display transform,
maintained by the people who define them. Its GPU output is shading
language — OCIO 2.5 emits GLSL (six variants), HLSL, Cg, MSL, and OSL — and
every one of those runs inside a graphics context.

A real-time image pipeline built on GPU compute — video playback, a
compositor, a renderer's output stage, a model's pre- and post-processing —
has no graphics context, and acquiring one to run a 3×3 matrix is not a
trade worth making. Such a pipeline has three options without this
project, all bad:

- **Interop with OpenGL** — a GL context beside the compute API and a
  texture round trip on every frame, to run arithmetic the GPU is already
  holding data for.
- **Bake a LUT** — approximates a transform that is mostly closed-form,
  and cannot carry a live parameter at all: a grade knob would mean
  re-baking every frame the operator touches it.
- **Reimplement the math** — unbounded work against per-vendor curves,
  and unverifiable against the reference.

`ocio-codegen` compiles an OCIO transform into a compute kernel: the whole
transform as one pass over the frame, launched on the stream the pipeline
already uses. OCIO and the config run once, at compile time, and the kernel
carries the transform's coefficients and tables as constants, so at run
time the pipeline needs the compute toolchain and nothing of OCIO's. CUDA
is the target (§spec:cuda-kernel); other vendors' compute APIs are later
targets (§spec:compute-targets). OCIO remains the authority for what a
transform *is*; this project only changes what can execute it
(§spec:execution-model).

## Architecture §spec:architecture
*Status: in progress*

The compiler meets the eight-principle architecture baseline as follows.
OCIO is the domain's source of truth, so modules reading an OCIO processor
are domain code; the CUDA driver, NVRTC and the filesystem are the outside
world.

| Principle | Mechanism | Enforced by |
| --- | --- | --- |
| Policy apart from mechanism | the CUDA bindings load lazily, inside the functions that compile or execute a kernel; the CLI alone writes artifacts | review |
| Dependencies point inward | core modules never import the CLI | review |
| Replaceable boundaries | one lazy import site per execution API | review |
| Isolated side effects | transpiling works on the shader text and tables OCIO hands over, as plain values | review |
| Explicit domain | frozen dataclasses: `Resolved`, `Grade`, `Tolerance`, `Comparison`, `Census`, and the kernel record (§spec:cuda-kernel) | review |
| One source of truth | the transpiler's refusal alone decides what compiles (§spec:op-coverage) | review |
| Grouped by reason to change | a module per concern: addressing, oracle, CUDA, census, bench | review |
| Explicit wiring | the CLI and the public API resolve a request and pass it down | review |

**Entry points**: the `ocio-codegen` command (`compile`, `verify`, `census`,
`bench`) and the public API (`compile_colorspaces`, `compile_display_view`,
`verify`).

**External systems**: OCIO, read through `addressing` for configs and
processors; the CUDA driver and NVRTC, through `cuda`; the filesystem,
through the CLI.

**Checkers**: the `python` job in `quality.yml` runs `tools/ci.sh`, which
runs `ruff check`, `ruff format --check` and pytest. The `gpu` workflow
runs the same suite on a self-hosted GPU runner (§spec:verification). No
type checker or import contract runs, so every principle above rests on
review, and no baseline of known violations exists.

**Recorded gaps**:

- The ONNX graph, its emitters, its ONNX Runtime executors and their
  workarounds remain in the code until §spec:execution-model lands. Gaps
  that live only in that code — the emitter registry filled by decorators
  at import, `emitters` at 2,500 lines, and the TensorRT providers running
  a live parameter at its stored default (issue #46) — retire with it.
- OCIO is called from several modules, so no test runs the transpiler or
  the ACES 2.0 table reader without OCIO.
- `cuda` imports the oracle, so kernel generation depends on the
  verification harness, and one module holds transpiling, compiling and
  launching, so a change to one risks the others.
- `__version__` is set in the package root before its imports because
  `addressing` reads it, so reordering those imports breaks startup.
- `Resolved.endpoints` is formatted text, and the grade style is a string
  defined in two modules, so callers re-parse text and the two definitions
  can drift.
- `verify` in the CLI builds its request by hand and drops the target's
  encoding, so its artifacts carry different metadata from `compile`'s.
- `census` prints from the library, so its report is unavailable without
  standard output.
- When a log decode overflows float32, OCIO answers 0 because its 4x4
  matrices multiply the infinite channel by zero in the alpha row, and the
  NaN alpha reaches the color through the next matrix (OpenColorIO issue
  #166). The kernel is OCIO's shader, so it renders the overflowed
  highlight black as OCIO does, where 3x3 arithmetic renders it white.
  Eleven of the pinned config's 18 log-encoded spaces reach the overflow
  through an ACES 2.0 view, at log values near 10 or above, which no camera
  records (issue #44).
- A config names arbitrary LUT files, so compiling a config from an
  untrusted source embeds files it can read into the artifact. Configs
  reach the compiler from their operator, so no outside party reaches it.

## Execution model §spec:execution-model
*Status: not started*

Three execution environments meet an OCIO transform, and the compiler
serves one of them.

- **Compute** is the compiler's. A kernel runs the whole transform as one
  bandwidth-bound pass, so its cost is close to a frame copy for every
  transform: 0.26 to 0.34 ms at 4K on an RTX 6000 Ada, across all 159 of
  the pinned config's transforms.
- **Graphics** stays with OCIO. An application that holds a graphics
  context runs OCIO's own shaders and needs nothing from this project.
- **Inference** meets color at its boundary. A pipeline feeding a model
  runs the kernel on the stream ahead of the engine, or after it, and hands
  over the converted tensor. The model's graph carries no color.

The compiler emits one artifact, the kernel, from one resolved request
(§spec:cuda-kernel).

*Why not an inference graph*: the compiler emitted an ONNX graph beside
the kernel, for portability and to merge color into a model's graph. On
every executor measured the graph cost more, and the merge bought nothing
the boundary does not:

- ONNX Runtime's CUDA provider pays a frame pass per node: a median of
  3 ms and up to 63 ms at 4K. It has no `Atan` kernel, so it cannot place
  any ACES 2.0 view on the GPU at all.
- TensorRT and TensorRT-RTX fuse more, yet split each ACES 2.0 view into
  segments neither rejoins: 6.7 to 8.4 ms against the kernel's 0.3.
- Both TensorRT compilers fold an initializer-backed input into a
  constant, so a live parameter runs at its compiled value (issue #46).
- ONNX Runtime's CoreML executor, the graph's path onto an Apple GPU,
  places none of the 159 graphs with CPU fallback off.

The graph also cost the larger half of the code: an emitter per op family,
a second implementation of the ACES 2.0 render, and a test matrix per
executor. Color at the boundary costs one kernel launch.

*Rejected*: carrying the kernel inside a graph as a custom op, which ties
the graph to one executor's plugin ABI. *Rejected*: emitting **torch**,
which couples every consumer to one framework for math that is
framework-independent. *Rejected for now*: a `GPU_LANGUAGE_CUDA` target
contributed to OCIO itself, which is a coherent idea and follows the path
Metal took, but it is a C++ backend to maintain, and it serves consumers
who link OCIO in-process. That contribution stays open as a complement:
this project serves consumers who want the transform as an artifact with no
OCIO dependency at run time.

The interface carries three channels. No transform in the pinned config
touches alpha — every matrix carries an identity alpha row, every exponent
an alpha term of 1 — yet OCIO's own RGBA path still runs alpha through
that identity arithmetic. Alpha therefore bypasses the kernel, and a
consumer holding RGBA carries it alongside, unchanged. *Why*: OCIO's 4x4
arithmetic perturbs alpha by roughly 3e-6 at float32, and lets an infinite
channel turn it into NaN (§spec:architecture, OpenColorIO issue #166).

## Coverage §spec:op-coverage
*Status: in progress*

The kernel covers what OCIO's GPU renderer covers, less what the
transpiler refuses by name:

- a uniform that is not a scalar, which is how OCIO passes the four
  curve-shaped `GRADING_*` families (§spec:dynamic-properties);
- a three-dimensional texture;
- a texture filter other than nearest or linear, which the kernel's
  sampling does not reproduce (§spec:cuda-kernel).

Every one of `studio-config-v4.0.0_aces-v2.0_ocio-v2.5`'s 159 transforms —
every color space in both directions against the reference, plus every
display view — transpiles, compiles and verifies. None needs a 3D table.

**A refusal names what blocks it, before anything is emitted.** OCIO
publishes the shader's uniforms and textures before the compiler writes a
line, so a transform the transpiler cannot carry fails naming each
blocking uniform or texture, rather than emitting a kernel that is quietly
wrong. *Why refuse rather than
approximate*: an approximation of a display rendering transform is a
picture nobody signed off on.

**Vendor curves are data, not code.** RED Log3G10, ARRI LogC3 and LogC4,
CanonLog2 and CanonLog3, Apple Log, and BMDFilm are all OCIO's one
parametric `LogCamera` op with different coefficients, which OCIO's shader
carries as literals. Supporting a new camera is a config update with no
change here.

`ocio-codegen census` reports, for any config, the ops OCIO runs for each
transform and whether the kernel transpiles it, naming the blocker where
it does not. *Why the op list stays in the report*: an OCIO release adding
an op surfaces there first, before a consumer meets it as a refusal.

## Verification §spec:verification
*Status: in progress*

OCIO's CPU processor is the oracle. For every transform the compiler
claims to support, a test generates an input lattice — including values
outside `[0, 1]`, near zero, and at each op's breakpoints — runs it through
both the CPU processor and the compiled kernel, and asserts agreement
within 2e-4 absolute or 1e-3 relative, whichever is looser. *Why that
bound*: GPU transcendentals are not libm, and OCIO's own GPU renderer sits
about 3e-5 from its CPU renderer on these transforms. The kernel was
measured at 5.8e-5 worst case over two million stress samples. The bound
still catches what verification exists to catch: a transposed matrix, an
inverted direction, a table off by one entry.

**The tolerance is stated both ways because either alone is wrong.** A
purely relative bound is meaningless where these transforms cross zero: a
matrix row that nearly cancels yields values at which any relative measure
explodes while the absolute error sits on the float32 noise floor. A
purely absolute bound fails at the other end, where an input at 65504
legitimately produces outputs around 1e8.

**The kernel and the oracle run one op list.** OCIO reports a processor's
ops as the config declares them, and its renderers run an optimized rewrite
of that list. The shader is extracted, and the reference evaluated, at one
optimization level, resolved once where a request binds to a processor, so
the kernel and the reference disagree only on arithmetic, never on which
ops ran.

Which flags are set is a correctness decision, not a tuning knob:

- **`OPTIMIZATION_FAST_LOG_EXP_POW` is cleared.** It substitutes an
  approximate `pow`, `log`, and `exp` whose error exceeds the tolerance, so
  left on it measures a math library rather than the compiler.
- **`OPTIMIZATION_LUT_INV_FAST` stays on.** Cleared, OCIO's inverse `Lut1D`
  renderer parts company with its own fast path at 5 samples across the
  pinned config, every one at an input of 65504, and the fast path is the
  one that agrees with the encoding.
- **`OPTIMIZATION_SIMPLIFY_OPS` is cleared.** OCIO applies it at
  `OPTIMIZATION_LOSSLESS`, where it drops a clamping CDL's output clamp and
  answers 1.111 for an input the op answers 1.0 on.

A flag is cleared where it makes the reference less accurate. Reaching a
coverage number by loosening the oracle is a failure, not a pass, and so
is tightening it past the reference.

**The reference is OCIO within one ulp of the input.** A kernel answer
agrees if it lies within the tolerance of the interval OCIO's own answers
span across the sample and each channel nudged one float32 ulp either way.
*Why*: where a transform is ill-conditioned, two correct float32
evaluations round to answers one input ulp apart, and the distance between
them can exceed the tolerance. The ACES 2.0 gamut compressor at 1000 cd/m²
onto P3, sampled just under its limiting lightness, moves colourfulness by
0.12% per ulp of lightness. *Rejected*: a looser global tolerance, which
weakens every comparison to admit one sample; and dropping the sample,
which discards evidence (§spec:evidence-floor).

*Why an oracle rather than reference constants*: the failure mode here is
not a wrong constant, it is a subtly wrong *interpretation* — a direction
inverted, a breakpoint on the wrong side, a LUT indexed by `n` where the
reference uses `n-1`. OCIO's own FAQ records that last one costing roughly
3% gain against Nuke. Hand-checked values do not catch a systematic
misreading; a lattice against the reference does.

Coverage is asserted, not sampled: for every transform in the pinned
config, the compiler either emits a verified kernel or refuses by name
(§spec:op-coverage). All 159 verify. The pinned-config sweep renders every
view from the reference space, so it never hands a view the overflowed
pixel a log decode produces. A display view rendered from each of the
config's 18 log-encoded spaces is held as well, and all 18 agree.

**Verification runs on a GPU.** NVRTC compiles for a named architecture
without a device, so CPU-only CI compiles every kernel and pins the count.
Executing them needs a CUDA device, so the `gpu` workflow runs the suite on
a self-hosted GPU runner for every pull request from a branch of this
repository and every push to `main`. A pull request from a fork gets the
compile check alone. *Rejected*: holding an ONNX graph on the CPU as a
proxy, which verifies a different artifact from the one a consumer runs;
and compiling the kernel source as host C++, a second compilation path
whose arithmetic is not the device's.

The `apply_f16` entry point reads and writes float16 and computes in
float32. It is held within 1e-2 of `apply_f32` across an ACES 2.0 render's
lattice, which is float16's own resolution, rather than against the oracle.

### What counts as evidence §spec:evidence-floor

Every sample is evidence: one is held against the tolerance where both sides
are finite, and matched against its *class* otherwise, never dropped. A
non-finite reference value carries no magnitude to measure a tolerance
against, so what is asserted there is the kind of answer — finite, `+inf`,
`-inf`, and NaN are four distinct answers, and the kernel returns the one
the reference returned.

*Why not drop them*: a direction inverted at overflow, the reference falling
to `-inf` where the kernel climbs to `+inf`, is exactly the misreading this
section exists to catch. Dropping the sample reads that as agreement.

Agreement also needs at least one finite sample compared. A transform whose
reference is non-finite across the whole lattice otherwise compares nothing
and reports agreement — a kernel certified on no evidence, which is worse
than one that refuses, because "verified" is a claim the consumer acts on.
No transform in the pinned config is in that state; a config the compiler
is handed is arbitrary (§spec:problem-statement), and a NaN coefficient in
a config-declared matrix reaches it in one step.

*Why a floor of one sample rather than a fraction of the lattice*: a
percentage would need a constant this document cannot derive from anything,
and would refuse a legitimately overflow-heavy transform added later. Once
every sample is checked one way or the other, the only quantity left worth
asserting is that the finite kind occurred at all.

## Dynamic properties §spec:dynamic-properties
*Status: not started*

A property the config declares dynamic varies per frame without
recompiling. This is what a baked LUT cannot do.

- OCIO passes a declared-dynamic `EXPOSURE`, `CONTRAST` or `GAMMA` to its
  shader as a scalar uniform. The kernel takes each one as a by-value
  float argument, so a consumer changes it between launches with nothing
  to upload and nothing to recompile.
- The kernel record lists those arguments in launch order, each with its
  property name and the config's value as its default (§spec:cuda-kernel).
- A kernel taking a config's properties publishes entry points named apart
  from the plain ones, so a consumer launching it without the arguments
  fails to find the entry rather than reading arguments it never passed.
- The four curve-shaped `GRADING_*` families arrive as uniforms that are
  not scalars, and are refused by name (§spec:op-coverage) until a consumer
  needs curve-based grading rather than CDL.

**OCIO's declaration decides what is live.** A property is live exactly
when OCIO's renderer makes it a uniform, which is when the config declares
it dynamic, at most one of each type per processor. A property the config
leaves static is a literal in the shader, and in the kernel. A CDL in the
config is always static, because OCIO defines no dynamic property for one,
so a live CDL is the graded render's argument (§spec:graded-render). *Why
the declaration rather than the value*: the kernel is OCIO's shader, and a
knob OCIO did not make a uniform has no place in it to attach. Deciding
liveness by value meant emitting each op independently of OCIO's renderer,
which is the graph this compiler no longer emits (§spec:execution-model).

A declared property at its identity survives OCIO's optimizer, because OCIO
keeps a declared-dynamic op through the identity removal. So a template
config whose exposure starts at 0 stays live when its author declared it
dynamic, which OCIO's config syntax spells by *omitting* the value.

**The reference bounds what a sweep can establish.** OCIO's
`ExposureContrast` renderer uses an approximate power that
`OPTIMIZATION_FAST_LOG_EXP_POW` does not govern, so §spec:verification's
remedy of clearing a flag does not reach it. Its base error is around 1e-5
relative, which the inverse's exponent of `1 / (contrast * gamma)`
multiplies, so verification sweeps each property across its range rather
than holding it only at its default.

## Precision §spec:precision
*Status: complete*

The kernel computes in float32 in both of its entry points. `apply_f32`
reads and writes float32; `apply_f16` reads and writes float16 and computes
in float32, so halving the frame's memory traffic costs float16's storage
resolution and nothing in the arithmetic.

A log or exponential chain evaluated *in* float16 loses accuracy where the
curve is steepest, which is the toe, the part of the image a grade is most
often reaching for. So no entry point computes at reduced precision, and
the kernel is compiled under `--use_fast_math` with float32 literals only
(§spec:cuda-kernel).

## CUDA kernel §spec:cuda-kernel
*Status: in progress*

The kernel is the whole transform as one fused pass, and the compiler's
artifact (§spec:execution-model). A graph executor pays a full-frame memory
pass per fusion segment, and the ACES 2.0 display renders carry a chain
those executors cannot rejoin. The gap is structural, not tunable: reduced
precision recovers a fifth, and baking the render into a shaped `Lut3D`
fails outright, because the gamut compressor has near-cusp curvature that a
129³ lattice still misses by 0.13 in display space on saturated brights.

The kernel is not written here; it is transpiled from the shader OCIO's own
GPU renderer emits for the same processor at the same optimization flags,
so its math has the same author as OCIO's graphics path. The emitted `.cu`
is self-contained — tables embedded as global-memory arrays, no includes,
half conversion by PTX. A consumer compiles the file with NVRTC and
launches it on the stream its tensors already occupy; execution in
production stays the consumer's concern (§spec:non-goals), and the compiler
executes a kernel only to verify or measure it.

**The kernel record is the compiled transform.** `compile_colorspaces` and
`compile_display_view` return it, and `compile --cuda` writes its source.
It carries:

- the `.cu` source;
- the source and target the request resolved to, as separate names;
- the config's name and URI, the target's encoding, and the OCIO version;
- the grade style and the exposure, where the request leads with them;
- each entry point's name, by precision, and its live arguments in launch
  order, each with its name and default (§spec:graded-render,
  §spec:exposed-render, §spec:dynamic-properties);
- the name of the per-pixel device function, so a consumer compiling the
  source into a kernel of its own calls the transform per pixel, without a
  launch of its own.

*Why a record*: a consumer stores the source and launches it, and needs the
rest to place it — what it converts between, which entry to launch and with
what. Reading those off the source text would make a comment an interface.
The source's header comment carries the same keys, under the `ocio2onnx.`
prefix, so a file stored long before it runs still says what it was
compiled from. The prefix is an artifact format rather than the package
name, and changes only with a format version, so a file emitted before a
rename stays readable.

**Entry points are planar.** `apply_f32` and `apply_f16` take the input
plane, the output plane and the pixel count, with the frame laid out as all
of R, then all of G, then all of B, and any live arguments after the count.
A consumer launches one thread per pixel, on any block size.

**Tables are sampled the way GL samples them.** OCIO publishes each `Lut1D`
as a texture, and a table longer than a GL texture row (a half-domain
table's 65536 entries, a uniform table past 4096) as a two-dimensional one
whose rows wrap the table. The shader addresses that texture itself, so the
kernel keeps OCIO's addressing and reproduces GL's sampling over the array:
texel centres at half-integer coordinates, clamp to the edge, and nearest
or bilinear weights as the texture declares. The weights are float32,
where texture hardware filters with 8-bit fractions, so the kernel sits
nearer the CPU reference than OCIO's own GPU path does. *Rejected*:
indexing a half-domain table by the input's bit pattern, which is cheaper
and is a second answer to OCIO's addressing — the compiler follows OCIO's
shaders rather than inventing one.

The prelude generates every GLSL builtin form OCIO's GPU emitters write —
componentwise math over `vec2`/`vec3`/`vec4`, the mixed vector and scalar
forms, the comparisons — from one table, because the shader text decides
which forms a transform reaches, and a missing overload surfaces only as an
NVRTC error in whichever transform first reaches it. Execution loads a
cubin built for the device rather than PTX: the driver JIT-compiles PTX,
and a driver older than the NVRTC that emitted it refuses that PTX even
within one CUDA major, while a cubin needs no JIT.

The kernel is compiled and verified under `--use_fast_math`, which is the
contract, not an option — it selects the hardware log2/exp2 paths GLSL's
`pow` resolves to, and the accurate paths cost three times the whole kernel
for a difference inside the tolerance (§spec:verification). Two measured
facts govern the generated code: tables live in global memory because
divergent indices serialize the constant cache 32-way, at five times the
kernel's cost; and float literals carry suffixes because one unsuffixed
literal drops an expression chain to double-precision arithmetic.

## Artifact cost §spec:artifact-cost
*Status: in progress*

`ocio-codegen bench` measures what the kernel costs per frame on the
consumer's device, for every transform in a config or for one request named
the way `compile` names it.

- The report names the device, the frame size, and the CUDA driver, NVRTC
  and OCIO versions, because each moves the numbers.
- The kernel reads one seeded frame of uniform values in `[0, 1]`, at
  float32 planar RGB, 3840×2160 unless `--size` names another size, with
  input and output resident on the device. The time is the median wall
  time of a synchronized run, after warm-up runs, so the module load stays
  out of it.
- A transform the kernel refuses is a row stating the refusal, as in the
  `verify` sweep.
- `--output PATH` writes the report as a Markdown table, so a run is kept
  beside the config it measured (§road:coverage-report).

*Why a command rather than numbers in this document*: the cost depends on
the device and the driver, so a number quoted here is true of one machine.
The command reproduces the measurement wherever the consumer runs; the
README quotes one run and names its machine. *Why not timed in CI*: the
hosted runners have no GPU (§spec:verification).

## Graded render §spec:graded-render
*Status: complete*

A camera's look travels beside its pictures as an ASC CDL that changes while
the camera rolls, and the consumer applies it in the camera's log encoding
ahead of the display render. A render request may therefore name a grade
style, and the kernel leads the render with a live CDL in the request's
source space, taken as one by-value argument.

**The grade is not part of the processor.** OCIO folds a CDL at its identity
into nothing, or into a `Range` for the clamping style, and bakes any other
setting into the op. Neither leaves a knob to attach. So the request names the
style rather than a transform, the resolved processor carries the render
alone, and the kernel applies the CDL ahead of it with the saturation
weights OCIO's own CDL carries.

**The kernel takes the grade by value.** Ten floats — slope, offset, and power
per channel, then saturation — ride the launch, so a consumer changes the
grade between frames with nothing to upload and nothing to recompile. The
graded entry points are named apart from the plain ones (`apply_cdl_f32`,
`apply_cdl_f16`), so a consumer launching a graded kernel as a plain one fails
to find the entry rather than reading an argument it never passed. The kernel
records the style under the `grade` metadata key.

**Verification holds the kernel across the knob's range.** A graded kernel
agrees with OCIO's processor led by the same CDL at the same setting, for
several settings including the identity (§spec:verification).

**`ASC` is the one style offered.** It holds the graded picture in the unit
interval, which keeps the render inside its finite range. At its identity
OCIO removes an unclamped CDL outright, while the kernel's saturation step
`luma + 1 * (x - luma)` rounds wherever channels differ by orders of
magnitude, so the unclamped style waits on holding the kernel against OCIO
there (§road:unclamped-grade).

## Exposed render §spec:exposed-render
*Status: complete*

An operator adjusting a picture's brightness for the room, or a show placing
scene white at a chosen luminance on a display it photographs, scales
scene-linear light ahead of the render while the picture plays. A request
names an exposure, and the kernel leads the requested transform with OCIO's
`ExposureContrast` in its linear style, taking the exposure in stops as a
by-value argument.

- A request for any pair of spaces names an exposure, a same-space request
  included, so a consumer places one gain ahead of several renders.
- At an exposure of 0 the exposed kernel agrees with the unexposed
  transform, and at `e` stops it agrees with OCIO's processor led by the same
  exposure, at the verification tolerance (§spec:verification).
- Scene-linear values above 1.0 pass through the gain unclamped.
- The exposed entry points are named apart (`apply_exp_*`, and
  `apply_exp_cdl_*` led by both), so a consumer changes the exposure
  between launches with nothing to upload, and a launch missing the
  argument fails to find the entry.
- The kernel records the exposure under the `exposure` metadata key.
- A transform already carrying its own `ExposureContrast` refuses an
  exposure, because the two would contend for one property.
- The exposure leads any grade as well as the render, so a graded render
  takes both.

`compile --exposure` holds the kernel at 0 and at ±2.5 stops before writing
it, and `verify --exposure` holds every transform in the config at the same
settings.

**The exposure is not part of the processor.** OCIO folds an exposure at its
identity into nothing and bakes any other setting into the op, as it does a
CDL (§spec:graded-render). So the request names the exposure rather than a
transform, and the resolved processor carries the render alone.

*Why the linear style*: the gain applies to scene-linear light, where 2^e
stops is the photometric meaning of exposure, and only the linear style
multiplies by it with no curve. *Rejected*: the graded render's CDL slope,
which carries the same gain but in the `ASC` style clamps to the unit
interval and discards every highlight above scene white
(§road:unclamped-grade).

## Further compute targets §spec:compute-targets
*Status: not started*

CUDA is the one target. Other vendors' compute APIs follow only when a
consumer needs one, and both candidates rank well behind CUDA:

- **Metal compute**, for developing on an Apple laptop. OCIO emits MSL, so
  the kernel is OCIO's MSL function behind a compute entry point, compiled
  at run time by Metal.
- **HIP**, for AMD devices. The CUDA source's dialect is close to HIP's, so
  the target is the same transpiled source compiled by hipRTC.

Each target is verified the way the CUDA kernel is, against the same
oracle, on its own device (§spec:verification), and carries the same record
(§spec:cuda-kernel). *Why per vendor rather than one portable API*: a
pipeline already runs on one vendor's compute API, and a portable layer
between it and the kernel would add an interop step on every frame, which
is the cost this project exists to remove (§spec:problem-statement).

## Non-goals §spec:non-goals
*Status: complete*

- **Not a LUT baker.** OCIO already has `Baker` and `ociobakelut`. This
  project exists because a table cannot carry a live parameter.
- **Not an OCIO fork, backend, or reimplementation.** It consumes OCIO's
  public API and holds no opinion its config does not already state.
- **Not a color science library.** It defines no transform. Every
  coefficient originates in an OCIO config.
- **Not an inference-graph emitter.** Color meets a model at its boundary,
  as a converted tensor (§spec:execution-model).
- **Not an executor.** It emits an artifact; running it is the consumer's
  concern.
