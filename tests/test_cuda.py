"""The fused CUDA kernel artifact (§spec:cuda-kernel).

The kernel is the compiler's artifact
(§spec:execution-model): the whole transform as one fused pass, which is what
the ACES 2.0 display renders need. It is
transpiled from the shader OCIO's own GPU renderer emits, so
the tests hold three claims: the source is self-contained, the transpiler
refuses what it cannot carry, and the compiled kernel agrees with the same
oracle — at a tolerance wide enough for the band
OCIO's own GPU renderer occupies against its CPU renderer.
"""

import re
import sys

import numpy as np
import PyOpenColorIO as OCIO
import pytest

from ocio_codegen import CDL, Conversion, Exposure, compile_chain, cuda, transpiler
from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    enumerate_requests,
    reference_space,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.oracle import verify

#: The transform the kernel exists for: the heaviest display render in the
#: pinned config, and the one §spec:cuda-kernel names.
DISPLAY = "sRGB - Display"
ACES2_VIEW = "ACES 2.0 - SDR 100 nits (Rec.709)"

#: A closed-form display render, so the transpiler is held on a shader with
#: no textures at all.
PLAIN_VIEW = "Un-tone-mapped"


#: The architecture the census compiles for: the oldest NVRTC 13 targets, so
#: a kernel that compiles here compiles for every device the toolkit serves.
#: NVRTC needs no device to compile, so the census runs in CPU-only CI.
CENSUS_ARCH = "compute_75"

#: The fused-kernel partition of the pinned config's 159 transforms
#: (§spec:cuda-kernel): every one compiles through NVRTC, the 40 whose
#: ``Lut1D`` OCIO publishes as a two-dimensional texture included. Pinned the
#: way ``test_census.OP_CENSUS`` is: a builtin form the prelude lacks, or a
#: texture shape the sampler lacks, moves a transform out of ``compiled``.
KERNEL_CENSUS = {"compiled": 159, "refused": 0}

#: A half-domain ``Lut1D``: OCIO publishes its 65536 entries as a 4096-wide
#: two-dimensional texture, addressed from the input's float16 decomposition
#: and sampled bilinearly.
HALF_DOMAIN = ("Rec.2100-HLG - Display", "Video (colorimetric)")

#: A uniform-domain ``Lut1D`` longer than one texture row: 4096 x 2.
UNIFORM_DOMAIN = "ACEScc"

#: Every closed-form curve family the pinned config carries, each named by
#: one color space: the camera log curves (``LogCamera``, ``Log``) and the
#: display gammas (``ExponentWithLinear``, ``Exponent``). Their shaders mix
#: vector and scalar builtin arguments that the ACES chain does not.
CURVES = [
    "Log3G10 REDWideGamutRGB",
    "ACEScct",
    "ARRI LogC3 (EI800)",
    "ARRI LogC4",
    "BMDFilm WideGamut Gen5",
    "DaVinci Intermediate WideGamut",
    "D-Log D-Gamut",
    "V-Log V-Gamut",
    "S-Log3 S-Gamut3",
    "sRGB Encoded Rec.709 (sRGB)",
    "Gamma 2.4 Encoded Rec.709",
    "Camera Rec.709",
]

UNARY_BUILTINS = (
    "abs",
    "sign",
    "floor",
    "ceil",
    "sqrt",
    "exp",
    "exp2",
    "log",
    "log2",
    "sin",
    "cos",
    "atan",
)

#: One call per GLSL builtin form OCIO's GPU emitters write, over every
#: vector width: componentwise math, the mixed vector/scalar forms GLSL 4.0
#: defines for ``min``/``max``/``clamp``/``mix``/``step``, the scalar-first
#: ``max(0.01, v)`` spelling OCIO emits, and the comparisons it wraps in a
#: vector constructor. ``V`` stands for the width under test.
BUILTIN_FORMS = [
    *(f"{name}(v)" for name in UNARY_BUILTINS),
    "pow(v, v)",
    "atan(v, v)",
    "min(v, v)",
    "min(v, s)",
    "min(s, v)",
    "max(v, v)",
    "max(v, s)",
    "max(s, v)",
    "step(v, v)",
    "step(s, v)",
    "clamp(v, v, v)",
    "clamp(v, s, s)",
    "mix(v, v, v)",
    "mix(v, v, s)",
    "V(greaterThan(v, v))",
    "V(lessThan(v, v))",
    "V(greaterThanEqual(v, v))",
    "V(lessThanEqual(v, v))",
    "V(any(greaterThan(v, v)) ? s : dot(v, v))",
    "v + v * v - v / v",
    "s + v * s - v / s",
    "s * v - s / v",
    "-v",
    "V(s)",
]


def compiles(source):
    """NVRTC's verdict on a source, at the census architecture, on no device."""
    cuda.compile_ptx(source, CENSUS_ARCH)


def kernel_census(config):
    """Each transform in the pinned config with its kernel source, or with
    the transpiler's refusal in place of one."""
    for label, resolved in enumerate_requests(config, uri=DEFAULT_CONFIG):
        try:
            kernel = transpiler.transpile(resolved)
        except transpiler.UnsupportedShaderError as refusal:
            yield label, resolved, None, refusal
        else:
            yield label, resolved, kernel, None


@pytest.fixture(scope="module")
def nvrtc():
    """NVRTC, which the dev extra installs wherever NVIDIA publishes it.

    Absent only on macOS, where no wheel exists; anywhere else a missing
    library is a broken environment, and the census fails rather than skips.
    """
    if sys.platform == "darwin":
        pytest.importorskip("cuda.bindings.nvrtc")
    from cuda.bindings import nvrtc

    return nvrtc


@pytest.fixture(scope="module")
def aces2_sdr(config, config_uri):
    return resolve_display_view(
        config, DISPLAY, ACES2_VIEW, src="ACEScg", uri=config_uri
    )


@pytest.fixture(scope="module")
def untonemapped(config, config_uri):
    return resolve_display_view(
        config, DISPLAY, PLAIN_VIEW, src="ACEScg", uri=config_uri
    )


@pytest.fixture(scope="module")
def red_log_camera(config, config_uri):
    """A camera log source into the ACES 2.0 render: the shader's LogCamera
    segment compares three-component vectors, where the ACES chain alone
    compares only four."""
    return resolve_display_view(
        config, DISPLAY, ACES2_VIEW, src="Log3G10 REDWideGamutRGB", uri=config_uri
    )


@pytest.fixture(scope="module")
def kernel(aces2_sdr):
    return transpiler.transpile(aces2_sdr)


@pytest.fixture(scope="module")
def source(kernel):
    return kernel.code


class TestSource:
    def test_self_contained(self, source):
        """No include, no sampler, no GL call survives: a consumer compiles
        the file with NVRTC and nothing else."""
        assert "#include" not in source
        assert "uniform" not in source
        assert "texture(" not in source
        assert 'extern "C"' in source

    def test_both_entry_points(self, source):
        """Planar RGB at float32 and float16 (§spec:cuda-kernel). Alpha is
        absent, not passed through (§spec:execution-model)."""
        assert "apply_f32" in source
        assert "apply_f16" in source
        assert "alpha" not in source.lower()

    def test_tables_are_embedded(self, source):
        """Both published textures land as global arrays — global rather than
        constant memory, which serializes on divergent indices."""
        assert "__device__ const float ocio_reach_m_table_0_data[363]" in source
        assert "__device__ const float ocio_gamut_cusp_table_0_data[1089]" in source
        assert "__constant__" not in source

    def test_metadata_header(self, source, config_uri):
        """The artifact says what produced it."""
        assert f"// ocio_codegen.config.uri: {config_uri}\n" in source
        assert f"// ocio_codegen.target: {DISPLAY}\n" in source
        steps = f"ACEScg -> {DISPLAY} / {ACES2_VIEW}"
        assert f"// ocio_codegen.steps: {steps}\n" in source

    def test_float_literals_are_float(self, source):
        """An unsuffixed literal is a double, and one double in a chain drops
        the whole expression to double-precision arithmetic."""
        unsuffixed = re.compile(
            r"(?<![\w.])(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?(?![\w.])"
        )
        for line in source.splitlines():
            code = line.split("//")[0]
            assert not unsuffixed.search(code), line

    def test_closed_form_shader_transpiles(self, untonemapped):
        """A shader with no tables at all comes through the same path."""
        source = transpiler.transpile(untonemapped).code
        assert 'extern "C"' in source
        assert "apply_f32" in source


class TestRefusal:
    def test_array_uniform_refused(self, built):
        """A dynamic curve passes its control points as array uniforms, which
        no by-value argument carries; the refusal names each array
        (§spec:dynamic-properties)."""
        transform = OCIO.GradingRGBCurveTransform(OCIO.GRADING_LOG)
        transform.makeDynamic()
        with pytest.raises(
            transpiler.UnsupportedShaderError,
            match="'ocio_grading_rgbcurve_knots' \\(an array",
        ):
            transpiler.transpile(built(transform))

    @pytest.mark.parametrize("curve", ["GradingRGBCurve", "GradingHueCurve"])
    def test_static_curve_refused_by_name(self, built, curve):
        """A static curve's shader declares int arrays and qualified
        parameters the rewrite does not carry, so NVRTC would reject its
        kernel. The transpiler refuses it by name instead, so a census
        calling it transpiled agrees with the compile."""
        transform = getattr(OCIO, f"{curve}Transform")(OCIO.GRADING_LOG)
        values = transform.getValue()
        if curve == "GradingRGBCurve":
            values.red = OCIO.GradingBSplineCurve([0, 0, 0.5, 0.6, 1, 1])
        else:
            values.hue_hue = OCIO.GradingBSplineCurve(
                [0, 0.1, 0.5, 0.5, 1, 1], OCIO.HUE_HUE
            )
        transform.setValue(values)
        with pytest.raises(transpiler.UnsupportedShaderError) as caught:
            transpiler.transpile(built(transform))
        (blocker,) = caught.value.blockers
        assert blocker.startswith(f"{curve} (static")

    def test_three_dimensional_texture_refused(self, built):
        """A 3D LUT has no sampler here, so the refusal names the texture.
        The lattice is non-identity because an identity ``Lut3D`` optimizes
        away before any texture is published."""
        with pytest.raises(
            transpiler.UnsupportedShaderError, match="three-dimensional"
        ) as caught:
            transpiler.transpile(built(curved_lut3d()))
        assert caught.value.textures == (0, 1)


def curved_lut1d(length=8):
    """A non-identity ``Lut1D``: an identity one optimizes away before any
    texture is published."""
    transform = OCIO.Lut1DTransform(length=length)
    for i in range(length):
        value = (i / (length - 1)) ** 0.5
        transform.setValue(i, value, value, value)
    return transform


def non_finite_matrix():
    """A matrix carrying NaN, +inf and -inf, which OCIO's shader spells
    ``nan``, ``inf`` and ``-inf``. Its red row stays finite, so the oracle
    has finite samples to hold the kernel to."""
    nan, inf = float("nan"), float("inf")
    return OCIO.MatrixTransform([1, 0, 0, 0, 0, inf, 0, 0, -inf, 0, nan, 0, 0, 0, 0, 1])


def curved_lut3d(size=3):
    transform = OCIO.Lut3DTransform(gridSize=size)
    for r in range(size):
        for g in range(size):
            for b in range(size):
                value = [(c / (size - 1)) ** 0.5 for c in (r, g, b)]
                transform.setValue(r, g, b, *value)
    return transform


class TestTables:
    """Every texture shape the pinned config publishes reaches the kernel as
    a global array behind a sampler with GL's arithmetic (§spec:cuda-kernel)."""

    def test_linear_1d_texture_transpiles(self, built):
        source = transpiler.transpile(built(curved_lut1d())).code
        assert "texture(" not in source
        assert "ocio_lut1d_0_data[8]" in source

    def test_kernel_counts_its_textures(self, built):
        """The kernel records the ``(1D, 3D)`` textures OCIO's shader
        published, which the census reads as the LUT partition."""
        assert transpiler.transpile(built(curved_lut1d())).textures == (1, 0)

    def test_half_domain_table_is_one_array(self, config, config_uri):
        """The 2D texture's rows land as one array of width x height texels."""
        source = transpiler.transpile(
            resolve_display_view(config, *HALF_DOMAIN, src="ACES2065-1", uri=config_uri)
        ).code
        assert "texture(" not in source
        assert "ocio_lut1d_0_data[69632]" in source

    def test_uniform_domain_table_is_one_array(self, config, config_uri):
        reference = reference_space(config)
        source = transpiler.transpile(
            resolve_colorspaces(config, UNIFORM_DOMAIN, reference, uri=config_uri)
        ).code
        assert "ocio_lut1d_0_data[8192]" in source


@pytest.mark.usefixtures("nvrtc")
class TestCompile:
    """Every kernel the transpiler emits compiles. NVRTC compiles for a named
    architecture without a device, so this holds in CPU-only CI."""

    @pytest.mark.parametrize("width", ["vec2", "vec3", "vec4"])
    @pytest.mark.parametrize("form", BUILTIN_FORMS)
    def test_prelude_carries_builtin_form(self, form, width):
        expression = form.replace("V(", f"{width}(")
        compiles(
            transpiler._PRELUDE
            + f"__device__ {width} probe({width} v, float s) {{\n"
            + f"    {width} r = v;\n"
            + f"    r = {width}({expression});\n"
            + "    r += v; r -= v; r *= v; r /= v; r *= s; r /= s;\n"
            + "    return r;\n}\n"
        )

    def test_every_transform_compiles_or_is_refused(self, config):
        """The census the specification quotes. A transpiled kernel NVRTC
        rejects is a failure naming the transform and NVRTC's first error."""
        census = {"compiled": 0, "refused": 0}
        failures = []
        for label, _, kernel, refusal in kernel_census(config):
            if refusal is not None:
                census["refused"] += 1
                continue
            try:
                compiles(kernel.code)
            except RuntimeError as exc:
                errors = re.findall(r"error: (.*)", str(exc))
                failures.append((label, errors[:1]))
                continue
            census["compiled"] += 1
        assert failures == []
        assert census == KERNEL_CENSUS

    def test_a_non_finite_coefficient_compiles(self, built):
        """NaN and infinity have no CUDA literal, so the kernel writes each
        as the float its bits spell. OCIO's tables hold none: it publishes a
        LUT's non-finite entries as finite ones."""
        compiles(transpiler.transpile(built(non_finite_matrix())).code)


#: The ELF magic a cubin opens with: native code for one architecture, which
#: the driver loads without the JIT that PTX needs.
ELF_MAGIC = b"\x7fELF"


def test_the_verified_kernel_is_native_code(untonemapped):
    """Execution loads a cubin rather than PTX. The driver JIT-compiles PTX,
    and a driver older than the NVRTC that emitted it refuses that PTX even
    within one CUDA major, so verifying through PTX fails on a host whose
    driver trails the toolkit (§spec:cuda-kernel). NVRTC builds a cubin for
    a named architecture with no device present."""
    cubin = cuda.compile_cubin(transpiler.transpile(untonemapped).code, "sm_75")
    assert cubin.startswith(ELF_MAGIC)


class TestPack:
    def test_one_block_covers_a_partial_tail(self):
        packed = cuda.pack(1, 2, cuda.BLOCK + 1, [], [])
        assert packed.blocks == 2

    def test_lays_out_the_buffers_the_count_and_each_argument(self):
        live = compile_chain([Exposure(), CDL(), Conversion("ACEScg", "ACES2065-1")])
        packed = cuda.pack(1, 2, 10, live.values(), live.arguments)
        assert len(packed.pointers) == 3 + len(live.arguments)

    def test_a_value_count_other_than_the_arguments_is_an_error(self):
        with pytest.raises(ValueError):
            cuda.pack(1, 2, 10, [(1.0,)], [])


@pytest.mark.usefixtures("cuda_runtime")
def test_the_event_timer_times_a_launch_on_the_device(kernel):
    planes = np.zeros((transpiler.CHANNELS, 4096), dtype=np.float32)
    with (
        cuda.loaded(kernel.code, kernel.entry("f32")) as function,
        cuda.device_planes(planes) as (d_in, d_out),
        cuda.event_timer() as timed,
    ):
        packed = cuda.pack(d_in, d_out, planes.shape[1], [], [])
        elapsed = timed(lambda: cuda.launch_packed(function, packed))
    assert elapsed > 0


@pytest.mark.usefixtures("cuda_runtime")
class TestKernel:
    def test_kernel_agrees_with_oracle(self, aces2_sdr):
        result = verify(aces2_sdr)
        assert result.ok, str(result)

    def test_closed_form_kernel_agrees(self, untonemapped):
        result = verify(untonemapped)
        assert result.ok, str(result)

    def test_camera_log_source_compiles_and_agrees(self, red_log_camera):
        """A camera log curve's shader compares vec3s; the kernel compiles and
        agrees with the oracle from that source too."""
        result = verify(red_log_camera)
        assert result.ok, str(result)

    def test_linear_1d_table_agrees(self, built):
        """Bilinear weights at float32, texel centres at half-integers: a
        short table interpolates between its entries as the CPU does."""
        result = verify(built(curved_lut1d()))
        assert result.ok, str(result)

    def test_half_domain_table_agrees(self, config, config_uri):
        """OCIO's float16 decomposition addresses the wrapped rows, both
        signs, denormals and the top of the half range included."""
        result = verify(
            resolve_display_view(config, *HALF_DOMAIN, src="ACES2065-1", uri=config_uri)
        )
        assert result.ok, str(result)

    @pytest.mark.parametrize("direction", ["decode", "encode"])
    def test_uniform_domain_table_agrees(self, config, config_uri, direction):
        reference = reference_space(config)
        src, dst = (
            (UNIFORM_DOMAIN, reference)
            if direction == "decode"
            else (reference, UNIFORM_DOMAIN)
        )
        result = verify(resolve_colorspaces(config, src, dst, uri=config_uri))
        assert result.ok, str(result)

    @pytest.mark.parametrize("direction", ["decode", "encode"])
    @pytest.mark.parametrize("space", CURVES)
    def test_curve_agrees(self, config, config_uri, space, direction):
        """Each curve family both ways against the reference. The encode
        direction takes vector ``log`` and scalar-first ``max``."""
        reference = reference_space(config)
        src, dst = (space, reference) if direction == "decode" else (reference, space)
        result = verify(resolve_colorspaces(config, src, dst, uri=config_uri))
        assert result.ok, str(result)

    def test_a_non_finite_coefficient_agrees(self, built):
        """Each non-finite coefficient reaches the device as the value OCIO
        computes with, so every sample lands on the reference's class."""
        result = verify(built(non_finite_matrix()))
        assert result.ok, str(result)
        assert result.matched

    def test_f16_entry_point_tracks_f32(self, aces2_sdr, kernel):
        """The half kernel is the same arithmetic behind quantized edges, so
        it agrees with the float kernel to half precision, not to the oracle
        tolerance (§spec:cuda-kernel)."""
        from ocio_codegen.oracle import lattice

        samples = lattice(aces2_sdr.processor)
        f32 = cuda.run_kernel(kernel, samples)
        f16 = cuda.run_kernel(kernel, samples, precision="f16")
        assert np.isfinite(f16).all()
        assert np.abs(f16 - f32).max() < 1e-2
