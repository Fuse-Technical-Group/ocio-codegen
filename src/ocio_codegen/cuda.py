"""Transpile a processor's GPU shader to one fused CUDA kernel (§spec:cuda-kernel).

The kernel is the compiler's second target beside the graph
(§spec:emitted-graph). A graph executor pays a full-frame memory pass per
fusion segment, and the ACES 2.0 display renders carry a
fusion-hostile op chain — measured at 4K on TensorRT, 9 ms against the
0.3 ms a single pass costs. OCIO's own GPU renderer already fuses: it emits
the whole transform as one shader function with its tables published as
textures. This module asks OCIO for that shader and rewrites it into a
self-contained ``.cu`` file — tables embedded, no includes, two planar RGB
entry points — that a consumer compiles with NVRTC and launches on the
stream its tensors already live on.

The rewrite is textual and covers the dialect OCIO emits for closed-form
transforms and for tables published as 1D or 2D textures, sampled with GL's
arithmetic. What falls outside — dynamic properties, which arrive as
uniforms, and 3D textures — is refused by name before anything is emitted,
by the same philosophy as ``compiler.unsupported_ops`` (§spec:op-coverage).
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterator

import numpy as np
import PyOpenColorIO as OCIO

from ocio_codegen.addressing import (
    GRADE_STYLES,
    IDENTITY_GRADE,
    OPTIMIZATION_FLAGS,
    Grade,
    Resolved,
)
from ocio_codegen.builder import CHANNELS
from ocio_codegen.emitters import UnsupportedOpError
from ocio_codegen.oracle import (
    Comparison,
    Tolerance,
    compare,
    cpu_reference,
    lattice,
    reference_band,
)

__all__ = [
    "GPU_TOLERANCE",
    "GRADED_ENTRY",
    "UnsupportedShaderError",
    "device_arch",
    "device_name",
    "device_planes",
    "entry_name",
    "grade_argument",
    "kernel_source",
    "launch",
    "loaded",
    "run_kernel",
    "synchronize",
    "verify",
]


class UnsupportedShaderError(UnsupportedOpError):
    """A shader whose dialect this transpiler has no path for.

    An `emitters.UnsupportedOpError`, so a caller that already routes "this
    compiler will not emit it" — the CLI's exit code, a consumer's retry on
    the graph — routes this refusal the same way without new handling.
    """


#: What the kernel is held to (§spec:cuda-kernel). Wider than the graph's
#: ``oracle.TOLERANCE`` because GPU transcendentals are not libm: OCIO's own
#: GPU renderer lands ~3e-5 from its CPU renderer on these transforms, and
#: this kernel was measured at 5.8e-5 worst-case over two million stress
#: samples (1.2e-6 across the verification lattice). The band still catches
#: what verification exists to catch — a transposed matrix, an off-by-one
#: table index — which miss by orders of magnitude.
GPU_TOLERANCE = Tolerance(absolute=2e-4, relative=1e-3)

#: The shader language the transpiler reads. GLSL 4.0 is the dialect the
#: rewrites below were written against; other languages name the same math
#: with different types.
LANGUAGE = OCIO.GPU_LANGUAGE_GLSL_4_0

#: Threads per block for both entry points. One thread per pixel, no shared
#: memory, so occupancy is insensitive to this within the usual range.
BLOCK = 256

#: GLSL float literals are float32; the same spelling in C++ is a double,
#: and one double in a chain drops the whole expression to double-precision
#: arithmetic — a 64x throughput cliff on a consumer die, not a wrong answer.
_UNSUFFIXED_FLOAT = re.compile(
    r"(?<![\w.])((?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|\d+[eE][+-]?\d+)(?![\w.])"
)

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

#: A graded render's argument and its arithmetic (§spec:graded-render). The
#: grade arrives by value — ten floats, slope, offset, and power per channel
#: then saturation — so a consumer changes it between launches with nothing to
#: upload. ``@CLAMPS@`` selects the style and ``@LUMA_*@`` the saturation
#: weights, both read off the CDL emitter's own transform; the order of the
#: operations is the graph's (``emitters.emit_cdl``).
_GRADE = r"""
struct Grade {
    float slope[3];
    float offset[3];
    float power[3];
    float saturation;
};

__device__ vec4 grade_cdl(vec4 c, const Grade& g) {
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

#: A live exposure's arithmetic (§spec:exposed-render): OCIO's linear
#: ``ExposureContrast`` at contrast and gamma 1 scales each channel by
#: ``2 ** stops``. The stops arrive by value, as the grade does, so a consumer
#: changes them between launches with nothing to upload.
_EXPOSE = r"""
__device__ vec4 expose(vec4 c, float stops) {
    const float gain = exp2f(stops);
    return vec4(c.x * gain, c.y * gain, c.z * gain, c.w);
}
"""

#: An entry point's shape, by precision. Planar RGB in and out, one thread
#: per pixel; the fourth channel exists only inside the call, at zero, and is
#: never read back — alpha bypasses the kernel exactly as it bypasses the
#: graph (§spec:emitted-graph).
#: ``@NAME@``, ``@ARGS@`` and ``@CALL@`` are filled per request; ``@CALL@``
#: renders the pixel ``p`` read from the input planes.
_ENTRY = {
    "f32": r"""
extern "C" __global__ void @NAME@(const float* __restrict__ in,
                                  float* __restrict__ out, int n@ARGS@) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    vec4 p = vec4(in[i], in[i + n], in[i + 2 * n], 0.f);
    vec4 c = @CALL@;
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
    vec4 p = vec4(half_to_float(in[i]), half_to_float(in[i + n]),
                  half_to_float(in[i + 2 * n]), 0.f);
    vec4 c = @CALL@;
    out[i] = float_to_half(c.x);
    out[i + n] = float_to_half(c.y);
    out[i + 2 * n] = float_to_half(c.z);
}
""",
}


def entry_name(precision: str, *, exposure: bool = False, graded: bool = False) -> str:
    """Returns the entry point a kernel publishes for ``precision``: ``apply``,
    then ``exp`` for a live exposure and ``cdl`` for a grade, in the order
    they lead the render. Each live input changes the name, so a consumer
    launching an entry with an argument missing fails to find it."""
    parts = ["apply"] + (["exp"] if exposure else []) + (["cdl"] if graded else [])
    return "_".join([*parts, precision])


def _entries(function: str, *, exposure: bool, graded: bool) -> str:
    """The f32 and f16 entry points of a render led by the live inputs a
    request carries: the exposure, then the grade (§spec:exposed-render,
    §spec:graded-render)."""
    args = (", float stops" if exposure else "") + (", Grade g" if graded else "")
    pixel = "p"
    if exposure:
        pixel = f"expose({pixel}, stops)"
    if graded:
        pixel = f"grade_cdl({pixel}, g)"
    call = f"{function}({pixel})"
    return "".join(
        template.replace(
            "@NAME@", entry_name(precision, exposure=exposure, graded=graded)
        )
        .replace("@ARGS@", args)
        .replace("@CALL@", call)
        for precision, template in _ENTRY.items()
    )


#: The entry point names a graded kernel publishes, by precision.
GRADED_ENTRY = "apply_cdl_{precision}"
PLAIN_ENTRY = "apply_{precision}"


def _grade_code(style: str) -> str:
    """The grade's struct and arithmetic for ``style``, with the saturation
    weights OCIO's own CDL carries rather than ones assumed here."""
    luma = IDENTITY_GRADE.transform(style).getSatLumaCoefs()
    code = _GRADE.replace(
        "@CLAMPS@", "true" if GRADE_STYLES[style] == OCIO.CDL_ASC else "false"
    )
    for channel, weight in zip("RGB", luma, strict=True):
        code = code.replace(f"@LUMA_{channel}@", f"{float(weight)!r}f")
    return code


def grade_argument(grade: Grade) -> np.ndarray:
    """``grade`` laid out as the kernel's ``Grade`` argument: ten float32s."""
    return np.array(
        [*grade.slope, *grade.offset, *grade.power, grade.saturation],
        dtype=np.float32,
    )


def kernel_source(resolved: Resolved) -> str:
    """One self-contained ``.cu`` for a resolved transform, or a refusal.

    The shader is extracted at the same optimization level the oracle runs
    (`addressing.OPTIMIZATION_FLAGS`), so the kernel and the reference
    disagree only on arithmetic, never on which ops ran. A graded request
    leads the shader with the grade, taken as an argument
    (§spec:graded-render), and an exposed request leads it with the exposure,
    taken the same way (§spec:exposed-render).
    """
    desc = OCIO.GpuShaderDesc.CreateShaderDesc(language=LANGUAGE)
    resolved.processor.getOptimizedGPUProcessor(
        OPTIMIZATION_FLAGS
    ).extractGpuShaderInfo(desc)
    _refuse_unsupported(desc)

    header = "\n".join(
        ["// Fused CUDA kernel. Compile with NVRTC; --use_fast_math holds the"]
        + ["// tolerance this file was verified at (§spec:cuda-kernel)."]
        + [f"// {key}: {value}" for key, value in sorted(resolved.metadata.items())]
    )
    tables = "".join(_table(texture) for texture in desc.getTextures())
    body = _transpile(desc.getShaderText())
    graded = resolved.grade is not None
    leading = [_EXPOSE] if resolved.exposure else []
    if graded:
        leading.append(_grade_code(resolved.grade))
    kernels = _entries(
        desc.getFunctionName(), exposure=resolved.exposure, graded=graded
    )
    return "\n".join([header, _PRELUDE, tables, body, *leading, kernels])


def _refuse_unsupported(desc) -> None:
    """Name everything the transpiler has no path for, then refuse once.

    Refusing before emission names them all, as the compiler does for ops
    (§spec:op-coverage).
    """
    blocked: list[str] = []
    for name, _ in desc.getUniforms():
        blocked.append(f"uniform {name!r} (a dynamic property the graph takes)")
    for texture in desc.getTextures():
        if texture.interpolation not in _SAMPLED:
            blocked.append(
                f"texture {texture.textureName!r} ({texture.interpolation.name})"
            )
    for texture in desc.get3DTextures():
        blocked.append(f"texture {texture.textureName!r} (three-dimensional)")
    if blocked:
        raise UnsupportedShaderError(
            f"{', '.join(blocked)} {'is' if len(blocked) == 1 else 'are'} not "
            "transpiled by this compiler"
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
    marks, the two compound swizzles the dialect uses, and literal suffixes.
    Order matters twice: swizzle writes before swizzle reads, so the
    assignment's own target is not first rewritten into an rvalue, and
    literals last, so no earlier pattern has to anticipate the suffix.
    """
    out = _UNIFORM_SAMPLER.sub("", glsl)
    out = _CONST_ARRAY.sub(r"__device__ const float \1[\2] = {\3};", out)
    out = re.sub(r"texture\((\w+)Sampler,\s*", r"\1_texel(", out)
    out = _FUNCTION.sub(r"__device__ \1", out)
    out = re.sub(
        r"^(\s*)([A-Za-z_]\w*)\.rgb\s*=\s*(.*);",
        r"\1\2.set_rgb(\3);",
        out,
        flags=re.M,
    )
    out = re.sub(r"\.rgb\b", ".rgb()", out)
    out = re.sub(r"\.rg\b", ".rg()", out)
    return _UNSUFFIXED_FLOAT.sub(r"\1f", out)


def device_arch() -> str:
    """The compute capability NVRTC should target, read off device zero."""
    from cuda.bindings import driver as cu

    _check(cu.cuInit(0))
    device = _check(cu.cuDeviceGet(0))
    major = _check(
        cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device
        )
    )
    minor = _check(
        cu.cuDeviceGetAttribute(
            cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device
        )
    )
    return f"compute_{major}{minor}"


def device_name() -> str:
    """Returns device zero's name, as the driver reports it."""
    from cuda.bindings import driver as cu

    _check(cu.cuInit(0))
    name = _check(cu.cuDeviceGetName(64, _check(cu.cuDeviceGet(0))))
    return name.split(b"\0", 1)[0].decode()


def compile_ptx(source: str, arch: str | None = None) -> bytes:
    """Compile a generated kernel to PTX, or fail with NVRTC's own log.

    ``arch`` is a virtual architecture (``compute_75``). PTX is what the
    census compiles, with no device present.
    """
    return _compile(source, arch or device_arch(), cubin=False)


def compile_cubin(source: str, arch: str | None = None) -> bytes:
    """Compile a generated kernel to a cubin for one real architecture
    (``sm_89``; the device's by default), or fail with NVRTC's own log.

    Execution loads this rather than PTX. The driver JIT-compiles PTX, and a
    driver older than the NVRTC that emitted it refuses that PTX even within
    one CUDA major (minor-version compatibility covers binaries, not the
    JIT), so verifying through PTX fails wherever the driver trails the
    toolkit. A cubin needs no JIT.
    """
    return _compile(
        source, arch or device_arch().replace("compute_", "sm_"), cubin=True
    )


def _compile(source: str, arch: str, *, cubin: bool) -> bytes:
    """NVRTC over ``source`` for ``arch``, returning the PTX or the cubin.

    ``--use_fast_math`` is not an option here but the contract: it selects
    the hardware log2/exp2 paths GLSL's ``pow`` uses, `GPU_TOLERANCE` was
    measured under it, and the accurate paths cost 3x for a difference the
    tolerance cannot see.
    """
    from cuda.bindings import nvrtc

    err, program = nvrtc.nvrtcCreateProgram(
        source.encode(), b"ocio_codegen.cu", 0, [], []
    )
    if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        raise RuntimeError(f"NVRTC: {err}")
    options = [f"--gpu-architecture={arch}".encode(), b"--use_fast_math"]
    (result,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
    if result != nvrtc.nvrtcResult.NVRTC_SUCCESS:
        _, size = nvrtc.nvrtcGetProgramLogSize(program)
        log = b" " * size
        nvrtc.nvrtcGetProgramLog(program, log)
        raise RuntimeError(f"NVRTC refused the generated kernel:\n{log.decode()}")
    if cubin:
        _, size = nvrtc.nvrtcGetCUBINSize(program)
        code = b" " * size
        nvrtc.nvrtcGetCUBIN(program, code)
    else:
        _, size = nvrtc.nvrtcGetPTXSize(program)
        code = b" " * size
        nvrtc.nvrtcGetPTX(program, code)
    return code


def run_kernel(
    source: str,
    samples: np.ndarray,
    precision: str = "f32",
    *,
    grade: Grade | None = None,
    exposure: float | None = None,
) -> np.ndarray:
    """Executes a generated kernel over lattice-shaped samples, on device zero.

    ``precision`` names the entry point. The half path quantizes the samples
    to float16 on the way in, which is the claim that entry point makes: the
    same arithmetic behind half-precision edges. A graded kernel runs at
    ``grade``, which it needs, and a plain one refuses one it cannot take; an
    exposed kernel runs at ``exposure``, in stops, the same way.
    """
    exposed = "float stops" in source
    graded = "Grade g" in source
    if graded and grade is None:
        raise ValueError("a graded kernel needs the grade it runs at")
    if grade is not None and not graded:
        raise ValueError("this kernel takes no grade")
    if exposed and exposure is None:
        raise ValueError("an exposed kernel needs the exposure it runs at")
    if exposure is not None and not exposed:
        raise ValueError("this kernel takes no exposure")
    entry = entry_name(precision, exposure=exposed, graded=graded)
    from cuda.bindings import driver as cu

    shape = np.shape(samples)
    planes = np.ascontiguousarray(np.reshape(samples, (CHANNELS, -1)), dtype=np.float32)
    host_in = planes if precision == "f32" else planes.astype(np.float16)

    with loaded(source, entry) as kernel, device_planes(host_in) as (d_in, d_out):
        launch(kernel, d_in, d_out, planes.shape[1], exposure=exposure, grade=grade)
        host_out = np.empty_like(host_in)
        _check(cu.cuMemcpyDtoH(host_out.ctypes.data, d_out, host_out.nbytes))
    return np.reshape(host_out.astype(np.float32), shape)


@contextlib.contextmanager
def loaded(source: str, entry: str) -> Iterator[object]:
    """Yields ``entry`` of ``source``, compiled to a cubin for device zero and
    loaded into its primary context, which stays current for the caller."""
    from cuda.bindings import driver as cu

    code = compile_cubin(source)
    context = _check(cu.cuDevicePrimaryCtxRetain(_check(cu.cuDeviceGet(0))))
    _check(cu.cuCtxSetCurrent(context))
    module = _check(cu.cuModuleLoadData(code))
    try:
        yield _check(cu.cuModuleGetFunction(module, entry.encode()))
    finally:
        cu.cuModuleUnload(module)


@contextlib.contextmanager
def device_planes(host_in: np.ndarray) -> Iterator[tuple[object, object]]:
    """Yields an input and an output buffer on the current device, each the
    size of ``host_in``, with ``host_in`` copied into the first."""
    from cuda.bindings import driver as cu

    d_in = _check(cu.cuMemAlloc(host_in.nbytes))
    d_out = _check(cu.cuMemAlloc(host_in.nbytes))
    try:
        _check(cu.cuMemcpyHtoD(d_in, host_in.ctypes.data, host_in.nbytes))
        yield d_in, d_out
    finally:
        cu.cuMemFree(d_in)
        cu.cuMemFree(d_out)


def launch(
    kernel,
    d_in,
    d_out,
    count: int,
    *,
    exposure: float | None = None,
    grade: Grade | None = None,
) -> None:
    """Launches ``kernel`` over ``count`` planar pixels on the default stream,
    one thread per pixel, with the by-value arguments its entry point takes."""
    from cuda.bindings import driver as cu

    arguments = [
        np.array([int(d_in)], dtype=np.uint64),
        np.array([int(d_out)], dtype=np.uint64),
        np.array([count], dtype=np.int32),
    ]
    if exposure is not None:
        arguments.append(np.array([exposure], dtype=np.float32))
    if grade is not None:
        arguments.append(grade_argument(grade))
    pointers = np.array([a.ctypes.data for a in arguments], dtype=np.uint64)
    blocks = (count + BLOCK - 1) // BLOCK
    _check(
        cu.cuLaunchKernel(
            kernel, blocks, 1, 1, BLOCK, 1, 1, 0, 0, pointers.ctypes.data, 0
        )
    )


def synchronize() -> None:
    """Waits for every launch on the current context to finish."""
    from cuda.bindings import driver as cu

    _check(cu.cuCtxSynchronize())


def verify(
    resolved: Resolved,
    source: str | None = None,
    *,
    grade: Grade | None = None,
    exposure: float | None = None,
) -> Comparison:
    """Hold a kernel against the oracle at `GPU_TOLERANCE`.

    The same lattice and the same reference as the graph's verification
    (§spec:verification); only the tolerance differs, for the reason it
    documents. A caller holding the source it is about to write hands it
    over, so what is verified is the artifact. A graded request is held at
    ``grade``, its identity when none is given, against OCIO's processor led by
    the same CDL (§spec:graded-render), and an exposed one at ``exposure``, its
    identity when none is given, against the processor led by the same gain
    (§spec:exposed-render).
    """
    reference = resolved.led(grade=grade, exposure=exposure)
    grade, exposure = resolved.settings(grade=grade, exposure=exposure)
    samples = lattice(reference)
    return compare(
        cpu_reference(reference, samples),
        run_kernel(
            kernel_source(resolved) if source is None else source,
            samples,
            grade=grade,
            exposure=exposure,
        ),
        samples,
        tolerance=GPU_TOLERANCE,
        band=reference_band(reference, samples),
    )


def _check(result):
    """Unpack a cuda-python result tuple, raising on any error code."""
    from cuda.bindings import driver as cu

    error, *rest = result if isinstance(result, tuple) else (result,)
    if error != cu.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"CUDA driver: {error}")
    return rest[0] if len(rest) == 1 else rest
