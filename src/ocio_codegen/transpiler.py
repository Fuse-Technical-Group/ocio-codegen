"""Transpile a processor's GPU shader to one fused CUDA kernel (§spec:cuda-kernel).

OCIO's own GPU renderer already fuses: it emits the whole transform as one
shader function with its tables published as textures. This module asks OCIO
for that shader and rewrites it into a self-contained ``.cu`` file — tables
embedded, no includes, a per-pixel device function and two planar RGB entry
points — that a consumer compiles
with NVRTC and launches on the stream its tensors already live on.

The rewrite is textual and covers the dialect OCIO emits for closed-form
transforms and for tables published as 1D or 2D textures, sampled with GL's
arithmetic. A dynamic property, which the config declares or a grading op
step carries, arrives as a uniform, which the segment's function takes as a
parameter and the entry points as a launch argument
(§spec:dynamic-properties). What falls outside — a uniform holding an
array, a static grading curve, and 3D textures — is refused by name before
anything is emitted (§spec:op-coverage).

Transpiling works on the text and tables OCIO hands over, as plain values. It
needs neither NVRTC nor a device, so compiling and launching live apart, in
``cuda`` (§spec:architecture).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import PyOpenColorIO as OCIO

from ocio_codegen._version import __version__
from ocio_codegen.addressing import (
    DYNAMIC_PROPERTIES,
    GRADE_STYLES,
    IDENTITY_GRADE,
    LIVE_STEPS,
    OPTIMIZATION_FLAGS,
    Grade,
    Resolved,
    Step,
)
from ocio_codegen.ops import op_name

__all__ = [
    "CHANNELS",
    "Argument",
    "EntryPoint",
    "Kernel",
    "UnsupportedOpError",
    "UnsupportedShaderError",
    "argument_values",
    "launch_settings",
    "split_settings",
    "transpile",
]

#: The kernel's interface carries three channels. Alpha bypasses it rather
#: than flowing through identity arithmetic (§spec:execution-model).
CHANNELS = 3


class UnsupportedOpError(NotImplementedError):
    """A transform, or a part of one, the compiler does not emit.

    One type for every refusal, whichever part of the compiler raised it, so
    a caller catching "this compiler will not emit it" — the CLI's exit code,
    a consumer's fallback — needs no handling per cause (§spec:op-coverage).

    ``blockers`` names each thing that blocks the transform, so a report
    counts them without parsing the message. A refusal with one cause names
    its message. ``textures`` counts the ``(1D, 3D)`` textures of the shader
    the refusal read, as `Kernel.textures` does, and is ``None`` where it
    read none.
    """

    def __init__(
        self,
        message: str,
        blockers: Sequence[str] = (),
        *,
        textures: tuple[int, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.blockers = tuple(blockers) or (message,)
        self.textures = textures


class UnsupportedShaderError(UnsupportedOpError):
    """A shader whose dialect this transpiler has no path for."""


#: The shader language the transpiler reads. GLSL 4.0 is the dialect the
#: rewrites below were written against; other languages name the same math
#: with different types.
LANGUAGE = OCIO.GPU_LANGUAGE_GLSL_4_0

#: GLSL float literals are float32; the same spelling in C++ is a double,
#: and one double in a chain drops the whole expression to double-precision
#: arithmetic — a 64x throughput cliff on a consumer die, not a wrong answer.
_UNSUFFIXED_FLOAT = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])"
)

#: OCIO's shader spells a non-finite coefficient as GLSL reads it, ``nan``
#: and ``inf``, and CUDA C++ has no literal for either. Each becomes the
#: float its bits spell; a leading ``-`` stays the negation it already is.
_NON_FINITE = re.compile(r"(?<![\w.])(nan|inf)(?![\w.])")
_NON_FINITE_BITS = {
    "nan": "__int_as_float(0x7fc00000)",
    "inf": "__int_as_float(0x7f800000)",
}

#: Ops whose static shader declares int arrays and ``in``-qualified
#: parameters, which the rewrite does not carry, so each is refused by name.
#: A dynamic one is refused by the array uniforms it passes instead.
_STATIC_CURVES = frozenset({"GradingRGBCurve", "GradingHueCurve"})

_UNIFORM_SAMPLER = re.compile(r"^uniform sampler\dD \w+Sampler;\n", re.M)

#: ``const float name[N] = float[N](...);`` — GLSL's array constructor,
#: rewritten to an aggregate initializer in global memory.
_CONST_ARRAY = re.compile(r"const float (\w+)\[(\d+)\] = float\[\d+\]\((.*?)\);", re.S)

#: A file-scope function definition, which device code must mark.
_FUNCTION = re.compile(r"^((?:float|int|bool|void|vec[234]|mat[34]) \w+\()", re.M)

#: GLSL's vector types over plain floats. Swizzle field reads and writes
#: become the ``rgb()``/``set_rgb()`` calls the rewrites produce — ``x/y/z/w``
#: and ``r/g/b/a`` stay plain members via the union.
_TYPES = r"""
struct vec2 {
    union { struct { float x, y; }; struct { float r, g; }; };
    __device__ vec2() { x = 0.f; y = 0.f; }
    __device__ explicit vec2(float s) { x = s; y = s; }
    __device__ vec2(float x_, float y_) { x = x_; y = y_; }
};

struct vec3 {
    union { struct { float x, y, z; }; struct { float r, g, b; }; };
    __device__ vec3() { x = 0.f; y = 0.f; z = 0.f; }
    __device__ explicit vec3(float s) { x = s; y = s; z = s; }
    __device__ vec3(float x_, float y_, float z_) { x = x_; y = y_; z = z_; }
    __device__ vec3 rgb() const { return *this; }
    __device__ void set_rgb(vec3 v) { x = v.x; y = v.y; z = v.z; }
    __device__ vec2 rg() const { return vec2(x, y); }
};

struct vec4 {
    union { struct { float x, y, z, w; }; struct { float r, g, b, a; }; };
    __device__ vec4() { x = 0.f; y = 0.f; z = 0.f; w = 0.f; }
    __device__ explicit vec4(float s) { x = s; y = s; z = s; w = s; }
    __device__ vec4(float x_, float y_, float z_, float w_) {
        x = x_; y = y_; z = z_; w = w_;
    }
    __device__ vec4(vec3 v, float w_) { x = v.x; y = v.y; z = v.z; w = w_; }
    __device__ vec3 rgb() const { return vec3(x, y, z); }
    __device__ void set_rgb(vec3 v) { x = v.x; y = v.y; z = v.z; }
    __device__ vec2 rg() const { return vec2(x, y); }
};
"""

#: GLSL's matrices, and the scalar builtins `_vector_code` does not generate.
#: sign(0) is 0, which copysign is not.
_MATRICES_AND_SCALARS = r"""
// GLSL matrix constructors are column-major; storage keeps that order.
struct mat3 {
    float m[9];
    __device__ mat3(float a0, float a1, float a2, float a3, float a4,
                    float a5, float a6, float a7, float a8) {
        m[0] = a0; m[1] = a1; m[2] = a2; m[3] = a3; m[4] = a4;
        m[5] = a5; m[6] = a6; m[7] = a7; m[8] = a8;
    }
};
__device__ vec3 operator*(mat3 a, vec3 v) {
    return vec3(a.m[0] * v.x + a.m[3] * v.y + a.m[6] * v.z,
                a.m[1] * v.x + a.m[4] * v.y + a.m[7] * v.z,
                a.m[2] * v.x + a.m[5] * v.y + a.m[8] * v.z);
}
struct mat4 {
    float m[16];
    __device__ mat4(float a0, float a1, float a2, float a3, float a4,
                    float a5, float a6, float a7, float a8, float a9,
                    float a10, float a11, float a12, float a13, float a14,
                    float a15) {
        m[0] = a0; m[1] = a1; m[2] = a2; m[3] = a3;
        m[4] = a4; m[5] = a5; m[6] = a6; m[7] = a7;
        m[8] = a8; m[9] = a9; m[10] = a10; m[11] = a11;
        m[12] = a12; m[13] = a13; m[14] = a14; m[15] = a15;
    }
};
__device__ vec4 operator*(mat4 a, vec4 v) {
    return vec4(a.m[0] * v.x + a.m[4] * v.y + a.m[8] * v.z + a.m[12] * v.w,
                a.m[1] * v.x + a.m[5] * v.y + a.m[9] * v.z + a.m[13] * v.w,
                a.m[2] * v.x + a.m[6] * v.y + a.m[10] * v.z + a.m[14] * v.w,
                a.m[3] * v.x + a.m[7] * v.y + a.m[11] * v.z + a.m[15] * v.w);
}

__device__ float sign(float x) { return (float)((x > 0.f) - (x < 0.f)); }
__device__ float step(float edge, float x) { return x < edge ? 0.f : 1.f; }
__device__ float clamp(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ float mix(float a, float b, float t) { return a + (b - a) * t; }
__device__ float atan(float y, float x) { return atan2f(y, x); }
__device__ float pow(float x, float y) { return powf(x, y); }
__device__ float min(float a, float b) { return fminf(a, b); }
__device__ float max(float a, float b) { return fmaxf(a, b); }
// GL's clamp-to-edge on a texel index, for the table samplers.
__device__ int edge(int i, int last) { return i < 0 ? 0 : (i > last ? last : i); }
"""

_HALF = r"""
__device__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}
__device__ unsigned short float_to_half(float f) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}
"""

#: Each vector type and its components.
_VECTORS = {"vec2": "xy", "vec3": "xyz", "vec4": "xyzw"}

#: GLSL's componentwise builtins as OCIO's GPU emitters call them: the name,
#: the float function each component reduces to, and the argument shapes —
#: ``v`` a vector, ``s`` a float. The shapes are GLSL 4.0's genType forms,
#: plus the scalar-first ``min``/``max`` OCIO spells ``max(0.01, v)``. A
#: component function spelled as the builtin itself is defined above; each
#: unary one reducing to a libm function also gets its scalar form here.
_COMPONENTWISE = (
    ("abs", "fabsf", ("v",)),
    ("sign", "sign", ("v",)),
    ("floor", "floorf", ("v",)),
    ("ceil", "ceilf", ("v",)),
    ("sqrt", "sqrtf", ("v",)),
    ("exp", "expf", ("v",)),
    ("exp2", "exp2f", ("v",)),
    ("log", "logf", ("v",)),
    ("log2", "log2f", ("v",)),
    ("sin", "sinf", ("v",)),
    ("cos", "cosf", ("v",)),
    ("atan", "atanf", ("v",)),
    ("atan", "atan2f", ("vv",)),
    ("pow", "powf", ("vv",)),
    ("min", "fminf", ("vv", "vs", "sv")),
    ("max", "fmaxf", ("vv", "vs", "sv")),
    ("step", "step", ("vv", "sv")),
    ("clamp", "clamp", ("vvv", "vss")),
    ("mix", "mix", ("vvv", "vvs")),
)

#: GLSL's vector comparisons return a bool vector that OCIO's shaders only
#: ever convert to a float one; returning the float vector directly is the
#: same value.
_COMPARISONS = {
    "greaterThan": ">",
    "lessThan": "<",
    "greaterThanEqual": ">=",
    "lessThanEqual": "<=",
}

_ARGUMENTS = "abc"


def _vector_code() -> str:
    """The arithmetic and builtins over every vector width, generated.

    One table rather than a hand-written overload per width and shape: the
    shader text decides which forms a transform reaches, and a form missing
    here is an NVRTC error in whichever transform first reaches it.
    """
    lines = [
        f"__device__ float {name}(float a) {{ return {function}(a); }}"
        for name, function, shapes in _COMPONENTWISE
        if shapes == ("v",) and function != name
    ]
    for vector, fields in _VECTORS.items():

        def build(expression: str, fields: str = fields, vector: str = vector) -> str:
            return f"{vector}({', '.join(expression.format(f=f) for f in fields)})"

        for op in "+-*/":
            for left, right in (("v", "v"), ("v", "s"), ("s", "v")):
                a = "a.{f}" if left == "v" else "a"
                b = "b.{f}" if right == "v" else "b"
                lines.append(
                    f"__device__ {vector} operator{op}("
                    f"{vector if left == 'v' else 'float'} a, "
                    f"{vector if right == 'v' else 'float'} b) "
                    f"{{ return {build(f'{a} {op} {b}')}; }}"
                )
            for right in (vector, "float"):
                lines.append(
                    f"__device__ {vector}& operator{op}=({vector}& a, {right} b) "
                    f"{{ a = a {op} b; return a; }}"
                )
        lines.append(
            f"__device__ {vector} operator-({vector} a) {{ return {build('-a.{f}')}; }}"
        )
        for name, function, shapes in _COMPONENTWISE:
            for shape in shapes:
                parameters = ", ".join(
                    f"{vector if kind == 'v' else 'float'} {argument}"
                    for kind, argument in zip(shape, _ARGUMENTS, strict=False)
                )
                call = ", ".join(
                    argument + (".{f}" if kind == "v" else "")
                    for kind, argument in zip(shape, _ARGUMENTS, strict=False)
                )
                lines.append(
                    f"__device__ {vector} {name}({parameters}) "
                    f"{{ return {build(f'{function}({call})')}; }}"
                )
        for name, op in _COMPARISONS.items():
            lines.append(
                f"__device__ {vector} {name}({vector} a, {vector} b) "
                f"{{ return {build(f'(float)(a.{{f}} {op} b.{{f}})')}; }}"
            )
        dot = " + ".join(f"a.{f} * b.{f}" for f in fields)
        anything = " || ".join(f"a.{f} != 0.f" for f in fields)
        # GLSL's == on vectors holds where every component does.
        equal = " && ".join(f"a.{f} == b.{f}" for f in fields)
        pair = f"({vector} a, {vector} b)"
        lines.append(f"__device__ bool operator=={pair} {{ return {equal}; }}")
        lines.append(f"__device__ bool operator!={pair} {{ return !(a == b); }}")
        lines.append(
            f"__device__ float dot({vector} a, {vector} b) {{ return {dot}; }}"
        )
        lines.append(f"__device__ bool any({vector} a) {{ return {anything}; }}")
    return "\n".join(lines) + "\n"


#: The support code every generated kernel carries: GLSL's vector and matrix
#: types over CUDA's, the builtins the emitted dialect calls, and half
#: conversion by PTX so the file needs no header. Tables are global memory
#: deliberately: divergent indices (the cusp search) serialize the constant
#: cache 32-way, measured at 5x the whole kernel's cost.
_PRELUDE = _TYPES + _MATRICES_AND_SCALARS + _vector_code() + _HALF

#: A CDL step's argument (§spec:graded-render). The grade arrives by value —
#: ten floats, slope, offset, and power per channel then saturation — so a
#: consumer changes it between launches with nothing to upload.
_GRADE_STRUCT = r"""
struct Grade {
    float slope[3];
    float offset[3];
    float power[3];
    float saturation;
};
"""

#: A CDL step's arithmetic in one style. ``@STYLE@`` names the function,
#: ``@CLAMPS@`` selects the style and ``@LUMA_*@`` the saturation weights, all
#: read off OCIO's own CDL transform.
_GRADE = r"""
__device__ vec4 grade_@STYLE@(vec4 c, const Grade& g) {
    const bool clamps = @CLAMPS@;
    float v[3] = {c.x, c.y, c.z};
    for (int k = 0; k < 3; ++k) {
        float y = v[k] * g.slope[k] + g.offset[k];
        if (clamps) {
            y = powf(fminf(fmaxf(y, 0.f), 1.f), g.power[k]);
        } else if (y >= 0.f) {
            y = powf(y, g.power[k]);
        }
        v[k] = y;
    }
    float luma = @LUMA_R@ * v[0] + @LUMA_G@ * v[1] + @LUMA_B@ * v[2];
    for (int k = 0; k < 3; ++k) {
        float y = luma + g.saturation * (v[k] - luma);
        v[k] = clamps ? fminf(fmaxf(y, 0.f), 1.f) : y;
    }
    return vec4(v[0], v[1], v[2], c.w);
}
"""

#: An exposure step's arithmetic (§spec:exposed-render): OCIO's linear
#: ``ExposureContrast`` at contrast and gamma 1 scales each channel by
#: ``2 ** stops``. The stops arrive by value, as the grade does, so a consumer
#: changes them between launches with nothing to upload.
_EXPOSE = r"""
__device__ vec4 expose(vec4 c, float stops) {
    const float gain = exp2f(stops);
    return vec4(c.x * gain, c.y * gain, c.z * gain, c.w);
}
"""

#: The per-pixel device function every kernel defines. The entry points call
#: it, and a consumer compiling the source into a kernel of its own calls it
#: in place of a launch (§spec:cuda-kernel). It takes and returns RGB, because
#: alpha bypasses the kernel (§spec:execution-model); the fourth channel
#: exists only inside the call, at zero. ``@ARGS@`` and ``@CALL@`` are filled
#: per chain; ``@CALL@`` runs the pixel ``p`` through every segment and live
#: step in the chain's order (§spec:chain).
_PIXEL = r"""
__device__ vec3 @NAME@(vec3 rgb@ARGS@) {
    vec4 p = vec4(rgb, 0.f);
    vec4 c = @CALL@;
    return vec3(c.x, c.y, c.z);
}
"""

#: An entry point's shape, by precision: planar RGB in and out, one thread per
#: pixel, each pixel through the device function. ``@NAME@``, ``@ARGS@`` and
#: ``@PASS@`` are filled per request.
_ENTRY = {
    "f32": r"""
extern "C" __global__ void @NAME@(const float* __restrict__ in,
                                  float* __restrict__ out, int n@ARGS@) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    vec3 c = @PIXEL@(vec3(in[i], in[i + n], in[i + 2 * n])@PASS@);
    out[i] = c.x;
    out[i + n] = c.y;
    out[i + 2 * n] = c.z;
}
""",
    "f16": r"""
extern "C" __global__ void @NAME@(const unsigned short* __restrict__ in,
                                  unsigned short* __restrict__ out, int n@ARGS@) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    vec3 c = @PIXEL@(vec3(half_to_float(in[i]), half_to_float(in[i + n]),
                          half_to_float(in[i + 2 * n]))@PASS@);
    out[i] = float_to_half(c.x);
    out[i + n] = float_to_half(c.y);
    out[i + 2 * n] = float_to_half(c.z);
}
""",
}

#: The precisions a kernel publishes an entry point for (§spec:precision).
PRECISIONS = tuple(_ENTRY)

#: The name of the device function `_PIXEL` defines.
DEVICE_FUNCTION = "apply_pixel"

#: Namespace for the keys of a kernel's header comment: the package's name, so
#: a stored file's provenance names the tool that wrote it (§spec:cuda-kernel).
HEADER_PREFIX = "ocio_codegen."


@dataclasses.dataclass(frozen=True)
class Argument:
    """One live argument an entry point takes after the pixel count, by value
    (§spec:dynamic-properties).

    ``step`` names what it drives: the kind of a live step, or the
    `addressing.DYNAMIC_PROPERTIES` kind of a dynamic property OCIO's shader
    passes as uniforms, such as ``EXPOSURE``. ``position`` is the index in
    `Kernel.steps` of that step, or of the first step of the segment whose
    shader takes the property. ``type`` is its C++ type in the source, and
    ``default`` the setting the step authors or the config's value, laid out
    as the argument is, a flag as 0 or 1. ``style`` is a step's style, which decides its
    arithmetic: a CDL's in `GRADE_STYLES` clamps or does not. A property has
    none, so its style is empty.
    """

    step: str
    name: str
    type: str
    default: tuple[float, ...]
    style: str
    position: int

    @property
    def from_uniform(self) -> bool:
        """Returns whether the argument is a uniform of OCIO's shader for a
        dynamic property, rather than a live step's."""
        return self.step in DYNAMIC_PROPERTIES

    @property
    def dtype(self) -> type:
        """Returns the type a launch packs each of the argument's values as:
        a flag's one byte, and float32 for every other."""
        layout = _ARGUMENT_TYPES.get(self.type)
        return np.float32 if layout is None else layout.dtype

    def __str__(self) -> str:
        """Returns the argument as a header line lists it."""
        default = " ".join(f"{value:g}" for value in self.default)
        source = " ".join(part for part in (self.step, self.style) if part)
        return f"{self.type} {self.name} = {default} ({source})"


@dataclasses.dataclass(frozen=True)
class EntryPoint:
    """One ``extern "C"`` kernel a consumer launches, and its live arguments
    in launch order."""

    precision: str
    name: str
    arguments: tuple[Argument, ...]


@dataclasses.dataclass(frozen=True)
class Kernel:
    """The compiled transform: the ``.cu`` source, and what a consumer needs
    to place it (§spec:cuda-kernel).

    ``code`` is the source. ``source`` and ``target`` are the chain's first
    space and its last space or display, and ``steps`` the chain itself
    (§spec:chain). ``encoding`` is the target's OCIO encoding, ``""`` when the
    config declares none. ``textures`` counts the ``(1D, 3D)`` textures
    OCIO's shader published across every segment: where OCIO could not
    express an op analytically and baked it into a table.
    """

    code: str
    source: str
    target: str
    steps: tuple[Step, ...]
    config_name: str
    config_uri: str
    encoding: str
    ocio_version: str
    #: The live arguments every entry point takes, in launch order.
    arguments: tuple[Argument, ...]
    textures: tuple[int, int]

    @property
    def device_function(self) -> str:
        """Returns the per-pixel device function's name."""
        return DEVICE_FUNCTION

    @property
    def entry_points(self) -> tuple[EntryPoint, ...]:
        """Returns the entry points, one per precision."""
        return tuple(
            EntryPoint(
                precision, _entry_name(precision, self.arguments), self.arguments
            )
            for precision in PRECISIONS
        )

    def entry(self, precision: str) -> str:
        """Returns the name of the entry point for ``precision``."""
        for entry in self.entry_points:
            if entry.precision == precision:
                return entry.name
        raise ValueError(f"no {precision!r} entry point; name one of {PRECISIONS}")

    def values(self, settings: Sequence[Any] | None = None) -> list[tuple[float, ...]]:
        """Returns each live argument's value, in launch order: its entry of
        ``settings`` laid out as the argument is, or its default where the
        entry, or ``settings`` itself, is ``None``, as `oracle.checks` leaves a
        setting it holds at the authored value. Raises ``ValueError`` when
        ``settings`` holds a different count."""
        if settings is None:
            return [argument.default for argument in self.arguments]
        self._require_one_per_argument(settings)
        return [
            argument.default if setting is None else argument_values(argument, setting)
            for argument, setting in zip(self.arguments, settings, strict=True)
        ]

    def _require_one_per_argument(self, settings: Sequence[Any]) -> None:
        """Raises ``ValueError`` when ``settings`` holds other than one
        setting per argument."""
        if len(settings) != len(self.arguments):
            names = ", ".join(argument.name for argument in self.arguments) or "none"
            raise ValueError(
                f"this kernel takes {len(self.arguments)} live settings, one per "
                f"argument ({names}), given {len(settings)}"
            )


def _entry_name(precision: str, arguments: tuple[Argument, ...]) -> str:
    """Returns ``apply``, a tag per live step and per property, then
    ``precision``. Each changes the name, so a consumer launching an entry
    with its arguments missing fails to find it. A property passes several
    uniforms, and tags the name once."""
    sources = {(a.step, a.position): a for a in arguments}
    return "_".join(["apply", *(_tag(a) for a in sources.values()), precision])


def _tag(argument: Argument) -> str:
    """Returns the tag ``argument``'s live step kind, or its property's, adds
    to an entry point's name."""
    if argument.from_uniform:
        return DYNAMIC_PROPERTIES[argument.step].tag
    return _STEPS[argument.step].tag


def _grade_values(grade: Grade) -> tuple[float, ...]:
    """Returns ``grade`` as the kernel's ``Grade`` lays it out: slope, offset
    and power per channel, then saturation."""
    return (*grade.slope, *grade.offset, *grade.power, grade.saturation)


def _arguments(steps: tuple[Step, ...]) -> tuple[Argument, ...]:
    """Returns the live arguments of a chain's ``steps``, in chain order, each
    at the setting its step authors. A kind repeated in the chain numbers its
    later arguments from 2, so every argument has a name of its own."""
    arguments = []
    seen: dict[str, int] = {}
    for position, step in enumerate(steps):
        if not isinstance(step, LIVE_STEPS):
            continue
        kind = step.kind
        recipe = _STEPS[kind]
        seen[kind] = seen.get(kind, 0) + 1
        name = recipe.name + (str(seen[kind]) if seen[kind] > 1 else "")
        arguments.append(
            Argument(
                kind,
                name,
                recipe.type,
                recipe.values(step.setting),
                step.style,
                position,
            )
        )
    return tuple(arguments)


def _grade_code(style: str) -> str:
    """The grade's arithmetic for ``style``, with the saturation weights
    OCIO's own CDL carries rather than ones assumed here."""
    luma = IDENTITY_GRADE.transform(style).getSatLumaCoefs()
    code = _GRADE.replace("@STYLE@", style.lower()).replace(
        "@CLAMPS@", "true" if GRADE_STYLES[style] == OCIO.CDL_ASC else "false"
    )
    for channel, weight in zip("RGB", luma, strict=True):
        code = code.replace(f"@LUMA_{channel}@", f"{float(weight)!r}f")
    return code


@dataclasses.dataclass(frozen=True)
class _Step:
    """How one kind of live step reaches the source: the tag it adds to the
    entry points' names, its argument's base name and C++ type, how it
    applies to the pixel ``@P@`` with its argument ``@A@`` in style
    ``@STYLE@``, how a setting is laid out as its argument, and the support
    code a kernel carries for the styles of the kind its chain holds."""

    tag: str
    name: str
    type: str
    apply: str
    values: Callable[[Any], tuple[float, ...]]
    support: Callable[[list[str]], list[str]]


#: Every kind of live step the transpiler emits, keyed by `Argument.step`,
#: which is the step's ``kind``. The order is the order their support code
#: appears in the source.
_STEPS = {
    "exposure": _Step(
        "exp",
        "stops",
        "float",
        "expose(@P@, @A@)",
        lambda stops: (float(stops),),
        lambda styles: [_EXPOSE],
    ),
    "cdl": _Step(
        "cdl",
        "g",
        "Grade",
        "grade_@STYLE@(@P@, @A@)",
        _grade_values,
        lambda styles: [_GRADE_STRUCT, *map(_grade_code, styles)],
    ),
}


def argument_values(argument: Argument, value: Any) -> tuple[float, ...]:
    """Returns the setting ``value`` laid out as ``argument`` is: stops for an
    exposure, a `Grade` for a CDL, and for a property a number, three numbers
    or a flag as its type is. Raises ``ValueError`` when a property's setting
    holds a different count."""
    if not argument.from_uniform:
        return _STEPS[argument.step].values(value)
    values = tuple(float(v) for v in np.ravel(np.asarray(value, dtype=np.float64)))
    width = _ARGUMENT_TYPES[argument.type].width
    if len(values) != width:
        raise ValueError(
            f"{argument.name} takes {width} value{'s' if width > 1 else ''}, "
            f"given {len(values)}"
        )
    return (
        tuple(float(v != 0.0) for v in values) if argument.dtype == np.bool_ else values
    )


def _float32(value: float) -> float:
    """Returns ``value`` as the float32 a uniform carries. OCIO passes an
    unbounded clamp as the largest double, which float32 holds as infinity,
    as OCIO's own GPU path does."""
    with np.errstate(over="ignore"):
        return float(np.float32(value))


@dataclasses.dataclass(frozen=True)
class _UniformType:
    """How one type of uniform reaches the kernel as an argument: its C++
    type, how many values it holds, the type a launch packs each value as,
    and how OCIO's value is laid out as the argument is."""

    type: str
    width: int
    dtype: type
    read: Callable[[Any], tuple[float, ...]]


#: The uniform types the kernel takes as arguments, by OCIO's uniform type. A
#: flag is 0 or 1 laid out, and one byte packed, as a C++ ``bool`` is.
_UNIFORM_TYPES = {
    OCIO.UNIFORM_DOUBLE: _UniformType(
        "float", 1, np.float32, lambda u: (_float32(u.getDouble()),)
    ),
    OCIO.UNIFORM_FLOAT3: _UniformType(
        "vec3", 3, np.float32, lambda u: tuple(map(_float32, u.getFloat3()))
    ),
    OCIO.UNIFORM_BOOL: _UniformType(
        "bool", 1, np.bool_, lambda u: (float(u.getBool()),)
    ),
}

#: `_UNIFORM_TYPES` by C++ type, as an `Argument` names it.
_ARGUMENT_TYPES = {uniform.type: uniform for uniform in _UNIFORM_TYPES.values()}

#: A uniform's declaration of a type in `_UNIFORM_TYPES`, which becomes a
#: parameter of the segment's function.
_UNIFORM_VALUE = re.compile(rf"^uniform (?:{'|'.join(_ARGUMENT_TYPES)}) \w+;\n", re.M)


def _property_of(name: str) -> tuple[str, str] | None:
    """Returns the kind of property a uniform named ``name`` belongs to and
    the name without its resource prefix, or ``None`` for a uniform no kind
    in `addressing.DYNAMIC_PROPERTIES` claims."""
    for kind in DYNAMIC_PROPERTIES:
        suffix = _suffix(name, kind)
        if suffix is not None:
            return kind, suffix
    return None


def _suffix(name: str, kind: str) -> str | None:
    """Returns a uniform named ``name`` without its resource prefix where it
    belongs to the property ``kind``, or ``None`` where it does not. The
    suffix is what names one uniform alike in shaders extracted with
    different prefixes."""
    start = name.find(f"_{DYNAMIC_PROPERTIES[kind].uniform}")
    return None if start < 0 else name[start + 1 :]


def _property_arguments(desc, position: int) -> list[Argument]:
    """Returns the arguments a segment's shader takes for its uniforms, at
    the config's value, each belonging to the chain step at ``position``."""
    arguments = []
    for name, uniform in desc.getUniforms():
        kind, _ = _property_of(name)
        layout = _UNIFORM_TYPES[uniform.type]
        arguments.append(
            Argument(kind, name, layout.type, layout.read(uniform), "", position)
        )
    return arguments


def split_settings(
    kernel: Kernel, settings: Sequence[Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Returns ``settings``, one per argument of ``kernel``, as OCIO's
    processor takes them: each live step's, in chain order, and each
    property's by kind. ``None`` holds a live step at the setting it authors,
    and leaves a property out, at the config's value. Raises ``ValueError``
    when ``settings`` holds a different count."""
    kernel._require_one_per_argument(settings)
    steps = []
    properties = {}
    for argument, setting in zip(kernel.arguments, settings, strict=True):
        if not argument.from_uniform:
            steps.append(setting)
        elif setting is not None:
            properties[argument.step] = setting
    return steps, properties


def launch_settings(
    kernel: Kernel, settings: Sequence[Any], processor: OCIO.Processor
) -> list[Any]:
    """Returns ``settings``, one per argument of ``kernel``, as a launch takes
    them: ``None`` at the live step's authored setting or the config's value,
    and a grading property's at its value in ``processor``, read off the
    uniform OCIO's shader for it carries. So a kernel launched with them runs
    as ``processor`` does where a property is set off the config's value."""

    def read_back(argument: Argument) -> bool:
        return argument.from_uniform and DYNAMIC_PROPERTIES[argument.step].read_back

    held = {}
    # Extracting a shader costs a GPU processor, which only a grading
    # property's setting needs: any other is the number its uniform carries.
    if any(map(read_back, kernel.arguments)):
        desc = OCIO.GpuShaderDesc.CreateShaderDesc(language=LANGUAGE)
        processor.getOptimizedGPUProcessor(OPTIMIZATION_FLAGS).extractGpuShaderInfo(
            desc
        )
        for name, uniform in desc.getUniforms():
            claimed = _property_of(name)
            if claimed is not None and uniform.type in _UNIFORM_TYPES:
                held[claimed[1]] = _UNIFORM_TYPES[uniform.type].read(uniform)

    if missing := [
        a.name
        for a in kernel.arguments
        if read_back(a) and _suffix(a.name, a.step) not in held
    ]:
        raise UnsupportedShaderError(
            "the reference's shader carries no uniform for "
            f"{', '.join(missing)}, so its setting cannot be read back",
            textures=_textures([desc]),
        )

    def launched(argument: Argument, setting: Any) -> Any:
        if read_back(argument):
            return held[_suffix(argument.name, argument.step)]
        if setting is not None:
            return setting
        if argument.from_uniform:
            return argument.default
        return kernel.steps[argument.position].setting

    return [
        launched(a, setting)
        for a, setting in zip(kernel.arguments, settings, strict=True)
    ]


def _functions(call: str, arguments: tuple[Argument, ...]) -> str:
    """Returns the device function and the entry points calling it, the
    device function rendering the pixel ``p`` as ``call``."""
    declared = "".join(f", {a.type} {a.name}" for a in arguments)
    passed = "".join(f", {a.name}" for a in arguments)
    code = (
        _PIXEL.replace("@NAME@", DEVICE_FUNCTION)
        .replace("@ARGS@", declared)
        .replace("@CALL@", call)
    )
    for precision, template in _ENTRY.items():
        code += (
            template.replace("@NAME@", _entry_name(precision, arguments))
            .replace("@ARGS@", declared)
            .replace("@PIXEL@", DEVICE_FUNCTION)
            .replace("@PASS@", passed)
        )
    return code


def _header(resolved: Resolved, arguments: tuple[Argument, ...]) -> str:
    """Returns the comment that heads the source: how to compile it, then the
    record's facts under `HEADER_PREFIX`, so a file stored long before it runs
    still says what it was compiled from."""
    facts = {
        "version": __version__,
        "ocio.version": OCIO.GetVersion(),
        "config.name": resolved.config_name,
        "config.uri": resolved.config_uri,
        "source": resolved.source,
        "target": resolved.target,
        "steps": "; ".join(str(step) for step in resolved.chain.steps),
        "target.encoding": resolved.target_encoding,
        **{f"entry.{p}": _entry_name(p, arguments) for p in PRECISIONS},
        "arguments": ", ".join(str(a) for a in arguments) or None,
        "device_function": DEVICE_FUNCTION,
    }
    return "\n".join(
        [
            "// Fused CUDA kernel. Compile with NVRTC; --use_fast_math holds the",
            "// tolerance this file was verified at (§spec:cuda-kernel).",
            *(
                f"// {HEADER_PREFIX}{key}: {_comment_safe(str(value))}"
                for key, value in facts.items()
                if value is not None
            ),
        ]
    )


def _comment_safe(value: str) -> str:
    """Returns ``value`` with the characters that end or extend a ``//`` line
    escaped. A config file names its spaces and itself, so a line break there
    would otherwise end the comment and compile what follows."""
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")


#: The name a lone segment's shader takes: OCIO's own defaults, so a one-step
#: chain's source reads as OCIO's shader does.
_LONE_SEGMENT = ("OCIOMain", "ocio")


def _segment_names(index: int, count: int) -> tuple[str, str]:
    """Returns the function name and resource prefix of segment ``index`` of
    ``count``. Every segment's shader defines its own helpers and tables, so
    each of several takes a prefix of its own and none collides."""
    if count == 1:
        return _LONE_SEGMENT
    name = f"ocio_segment{index}"
    return name, name


def transpile(resolved: Resolved) -> Kernel:
    """Returns the kernel record for a resolved chain, or refuses.

    The chain is cut at each grading step (§spec:chain): each run of
    definitions, and each grading op, is OCIO's shader for it, extracted at
    the same optimization level the oracle runs
    (`addressing.OPTIMIZATION_FLAGS`), and each live step is arithmetic of
    the transpiler's taking a launch argument (§spec:graded-render,
    §spec:exposed-render). The device function calls them in the chain's
    order.

    A dynamic property, which the config declares or a grading op carries,
    is a uniform in its segment's shader, which the segment's function takes
    as a parameter and the kernel as an argument at the value the config or
    the step authors (§spec:dynamic-properties).

    Raises `UnsupportedShaderError` naming every uniform and texture the
    transpiler has no path for, across every segment, before anything is
    emitted.
    """
    segments = resolved.segments()
    processors = [s for s in segments if isinstance(s, OCIO.Processor)]
    descs = []
    for index, processor in enumerate(processors):
        function, prefix = _segment_names(index, len(processors))
        desc = OCIO.GpuShaderDesc.CreateShaderDesc(
            language=LANGUAGE, functionName=function, resourcePrefix=prefix
        )
        processor.getOptimizedGPUProcessor(OPTIMIZATION_FLAGS).extractGpuShaderInfo(
            desc
        )
        descs.append(desc)
    _refuse_unsupported(processors, descs)

    steps = resolved.chain.steps
    # Each segment's properties belong to the first step of its run.
    starts = [
        start
        for start, segment in zip(resolved.segment_starts(), segments, strict=True)
        if isinstance(segment, OCIO.Processor)
    ]
    properties = [_property_arguments(d, i) for d, i in zip(descs, starts, strict=True)]
    step_arguments = _arguments(steps)
    arguments = tuple(
        sorted(
            [*step_arguments, *(a for each in properties for a in each)],
            key=lambda a: a.position,
        )
    )
    # The live segments come in chain order, as the arguments do.
    shaders = iter(zip(descs, properties, strict=True))
    live_arguments = iter(step_arguments)
    pixel = "p"
    for segment in segments:
        if isinstance(segment, OCIO.Processor):
            desc, taken = next(shaders)
            passed = "".join(f", {a.name}" for a in taken)
            pixel = f"{desc.getFunctionName()}({pixel}{passed})"
            continue
        argument = next(live_arguments)
        pixel = (
            _STEPS[argument.step]
            .apply.replace("@P@", pixel)
            .replace("@A@", argument.name)
            .replace("@STYLE@", argument.style.lower())
        )

    live = resolved.chain.live
    support = [
        code
        for kind, recipe in _STEPS.items()
        if (styles := sorted({s.style for s in live if s.kind == kind}))
        for code in recipe.support(styles)
    ]
    code = "\n".join(
        [
            _header(resolved, arguments),
            _PRELUDE,
            *("".join(_table(texture) for texture in d.getTextures()) for d in descs),
            *(
                _transpile(_bind_uniforms(d, t))
                for d, t in zip(descs, properties, strict=True)
            ),
            *support,
            _functions(pixel, arguments),
        ]
    )
    return Kernel(
        code=code,
        source=resolved.source,
        target=resolved.target,
        steps=resolved.chain.steps,
        config_name=resolved.config_name,
        config_uri=resolved.config_uri,
        encoding=resolved.target_encoding,
        ocio_version=OCIO.GetVersion(),
        arguments=arguments,
        textures=_textures(descs),
    )


def _textures(descs) -> tuple[int, int]:
    """Returns the ``(1D, 3D)`` texture counts across every segment's
    shader."""
    return (
        sum(len(list(d.getTextures())) for d in descs),
        sum(len(list(d.get3DTextures())) for d in descs),
    )


def _bind_uniforms(desc, arguments: list[Argument]) -> str:
    """Returns the segment's shader with its uniforms as parameters of its
    function, so each is a launch argument passed down by value rather than
    file-scope state a launch would have to upload. `_refuse_unsupported`
    has refused a shader with uniforms whose function `_signature` does not
    declare."""
    text = desc.getShaderText()
    if not arguments:
        return text
    declared = "".join(f", {a.type} {a.name}" for a in arguments)
    signature = _signature(desc)
    text = text.replace(signature, signature.replace(")", f"{declared})"))
    return _UNIFORM_VALUE.sub("", text)


def _signature(desc) -> str:
    """Returns the declaration of the segment's function as OCIO's shader
    spells it, which `_bind_uniforms` extends with the uniforms' parameters."""
    return f"vec4 {desc.getFunctionName()}(vec4 inPixel)"


def _refuse_unsupported(processors, descs) -> None:
    """Name everything the transpiler has no path for, across every
    segment's ops and shader, then refuse once.

    Refusing before emission names them all, as the compiler does for ops
    (§spec:op-coverage).
    """
    blocked: list[str] = []
    for processor in processors:
        for transform in processor.createGroupTransform():
            name = op_name(transform)
            if name in _STATIC_CURVES and not transform.isDynamic():
                static = f"{name} (static, whose shader declares int arrays)"
                if static not in blocked:
                    blocked.append(static)
    segments: dict[str, int] = {}
    for desc in descs:
        uniforms = list(desc.getUniforms())
        # Helpers precede the function and take no parameters for uniforms.
        helpers, found, _ = desc.getShaderText().partition(_signature(desc))
        if uniforms and not found:
            blocked.append(
                f"function {desc.getFunctionName()!r} (not declared as "
                f"{_signature(desc)!r}, so its uniforms have no parameters to "
                "become)"
            )
        helpers = _UNIFORM_VALUE.sub("", helpers) if found else ""
        kinds = set()
        for name, uniform in uniforms:
            claimed = _property_of(name)
            if uniform.type not in _UNIFORM_TYPES:
                blocked.append(f"uniform {name!r} (an array, which a curve passes)")
            elif claimed is None:
                blocked.append(
                    f"uniform {name!r} (no dynamic property this compiler takes)"
                )
            elif re.search(rf"\b{name}\b", helpers):
                blocked.append(f"uniform {name!r} (read outside the shader's function)")
            else:
                kinds.add(claimed[0])
        for kind in kinds:
            segments[kind] = segments.get(kind, 0) + 1
        for texture in desc.getTextures():
            if texture.interpolation not in _SAMPLED:
                blocked.append(
                    f"texture {texture.textureName!r} ({texture.interpolation.name})"
                )
        for texture in desc.get3DTextures():
            blocked.append(f"texture {texture.textureName!r} (three-dimensional)")
    # OCIO drives one property of each kind per processor, so the whole
    # chain's reference could hold only one of the segments' arguments.
    for kind, count in segments.items():
        if count > 1:
            blocked.append(f"dynamic property {kind} (in {count} segments)")
    if blocked:
        raise UnsupportedShaderError(
            f"{', '.join(blocked)} {'is' if len(blocked) == 1 else 'are'} not "
            "transpiled by this compiler",
            blocked,
            textures=_textures(descs),
        )


#: The filters `_table` reproduces. OCIO publishes a 1D or 2D texture with one
#: of these two; any other is refused rather than sampled as if it were.
_SAMPLED = (OCIO.INTERP_NEAREST, OCIO.INTERP_LINEAR)


def _table(texture) -> str:
    """Returns one texture as a global array and the sampler the rewrite calls.

    The sampler is GL's arithmetic over that array, because OCIO's shader
    addresses the texture itself (§spec:cuda-kernel): texel centres sit at
    half-integer coordinates, coordinates clamp to the edge, and the weights
    are nearest or bilinear as the texture declares. A 2D texture is OCIO's
    wrapping of one long table into rows, stored row-major. The weights are
    float32 where texture hardware keeps 8-bit fractions, which places the
    kernel nearer the CPU reference than OCIO's own GPU path.
    """
    values = np.asarray(texture.getValues(), dtype=np.float32)
    name = texture.textureName
    width = texture.width
    two_d = texture.dimensions == OCIO.GpuShaderDesc.TEXTURE_2D
    height = texture.height if two_d else 1
    if texture.channel == OCIO.GpuShaderDesc.TEXTURE_RED_CHANNEL:
        fetch = f"return vec4({name}_data[k], 0.f, 0.f, 1.f);"
    else:
        fetch = (
            f"return vec4({name}_data[3 * k], {name}_data[3 * k + 1], "
            f"{name}_data[3 * k + 2], 1.f);"
        )
    entries = ", ".join(f"{value!r}f" for value in values.tolist())
    parameter = "vec2 uv" if two_d else "float u"
    if texture.interpolation == OCIO.INTERP_NEAREST:
        body = _nearest(name, width, height, two_d)
    else:
        body = _bilinear(name, width, height, two_d)
    return (
        f"__device__ const float {name}_data[{len(values)}] = {{ {entries} }};\n"
        f"__device__ vec4 {name}_at(int k) {{ {fetch} }}\n"
        f"__device__ vec4 {name}_texel({parameter}) {{\n{body}}}\n"
    )


def _edge(index: str, size: int) -> str:
    """GL's clamp-to-edge on an integer texel ``index`` along ``size``."""
    return f"edge({index}, {size - 1})"


def _nearest(name: str, width: int, height: int, two_d: bool) -> str:
    """The texel whose cell holds the coordinate: ``floor(u * width)``."""
    row = _edge(f"(int)floorf(uv.y * {height}.f)", height) if two_d else "0"
    u = "uv.x" if two_d else "u"
    return (
        f"    int i = {_edge(f'(int)floorf({u} * {width}.f)', width)};\n"
        f"    int j = {row};\n"
        f"    return {name}_at(j * {width} + i);\n"
    )


def _bilinear(name: str, width: int, height: int, two_d: bool) -> str:
    """The four texels around the coordinate, weighted by its distance from
    their centres. A 1D texture is one row, so its second weight is zero."""
    u = "uv.x" if two_d else "u"
    lines = [
        f"    float x = {u} * {width}.f - 0.5f;",
        "    float fx = floorf(x);",
        "    float a = x - fx;",
        f"    int i0 = {_edge('(int)fx', width)};",
        f"    int i1 = {_edge('(int)fx + 1', width)};",
    ]
    if two_d:
        lines += [
            f"    float y = uv.y * {height}.f - 0.5f;",
            "    float fy = floorf(y);",
            "    float b = y - fy;",
            f"    int j0 = {_edge('(int)fy', height)} * {width};",
            f"    int j1 = {_edge('(int)fy + 1', height)} * {width};",
        ]
    else:
        lines += ["    float b = 0.f;", "    int j0 = 0;", "    int j1 = 0;"]
    lines += [
        f"    vec4 lo = mix({name}_at(j0 + i0), {name}_at(j0 + i1), a);",
        f"    vec4 hi = mix({name}_at(j1 + i0), {name}_at(j1 + i1), a);",
        "    return mix(lo, hi, b);",
    ]
    return "\n".join(lines) + "\n"


def _transpile(glsl: str) -> str:
    """GLSL to CUDA C++, textually.

    The prelude carries the types, so most of the shader is already valid;
    what remains is sampler plumbing, GLSL's array constructor, ``__device__``
    marks, the two compound swizzles the dialect uses, non-finite literals,
    and literal suffixes.
    Order matters twice: swizzle writes before swizzle reads, so the
    assignment's own target is not first rewritten into an rvalue, and
    literals last, so no earlier pattern has to anticipate the suffix.
    """
    out = _UNIFORM_SAMPLER.sub("", glsl)
    out = _CONST_ARRAY.sub(r"__device__ const float \1[\2] = {\3};", out)
    out = re.sub(r"texture\((\w+)Sampler,\s*", r"\1_texel(", out)
    out = _FUNCTION.sub(r"__device__ \1", out)
    # A compound write to a swizzle reads it first, so it becomes a write of
    # the read before the plain writes below are rewritten.
    out = re.sub(
        r"^(\s*)([A-Za-z_]\w*)\.rgb\s*([-+*/])=\s*(.*);",
        r"\1\2.set_rgb(\2.rgb \3 (\4));",
        out,
        flags=re.M,
    )
    out = re.sub(
        r"^(\s*)([A-Za-z_]\w*)\.rgb\s*=\s*(.*);",
        r"\1\2.set_rgb(\3);",
        out,
        flags=re.M,
    )
    # A component of the swizzle is the vector's own component.
    out = re.sub(r"\.rgb\.([rgb])\b", r".\1", out)
    out = re.sub(r"\.rgb\b", ".rgb()", out)
    out = re.sub(r"\.rg\b", ".rg()", out)
    out = _NON_FINITE.sub(lambda m: _NON_FINITE_BITS[m.group(1)], out)
    return _UNSUFFIXED_FLOAT.sub(r"\1f", out)
