"""The package's public surface (§spec:cuda-kernel).

Three entry points, each loading a config, resolving a chain against it, and
transpiling it into the kernel record. They hold no
logic of their own, so what is worth testing is that the record carries what
a consumer needs to place the kernel, and that its source compiles.
"""

import dataclasses
import re

import PyOpenColorIO as OCIO
import pytest

import ocio_codegen
from ocio_codegen import (
    CDL,
    AddressError,
    DisplayView,
    Exposure,
    Kernel,
    compile_chain,
    compile_colorspaces,
    compile_display_view,
)
from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    Conversion,
    load_config,
    reference_space,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.oracle import verify
from ocio_codegen.transpiler import transpile

#: The pair §spec:verification names: a camera log encoding back to the
#: reference.
PAIR = ("Log3G10 REDWideGamutRGB", "ACES2065-1")

#: The request the section's Verify names: a camera's log encoding rendered
#: through the heaviest view in the pinned config.
RED_TO_DISPLAY = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")
RED = "Log3G10 REDWideGamutRGB"

#: A closed-form display view.
DISPLAY_VIEW = ("sRGB - Display", "Un-tone-mapped")

#: An architecture NVRTC compiles for with no device present.
CENSUS_ARCH = "compute_75"

#: How a header line reads: a comment, a key, a value.
HEADER_LINE = re.compile(r"^// (\S+): (.*)$")


def header(kernel: Kernel) -> dict[str, str]:
    """Returns the keyed lines of the kernel's header comment."""
    keyed = {}
    for line in kernel.code.splitlines():
        if not line.startswith("//"):
            break
        match = HEADER_LINE.match(line)
        if match:
            keyed[match[1]] = match[2]
    return keyed


def compiles(code: str) -> None:
    """Compiles ``code`` under NVRTC, or raises with NVRTC's log."""
    from ocio_codegen import cuda

    cuda.compile_ptx(code, CENSUS_ARCH)


@pytest.fixture(scope="module")
def red_render():
    return compile_display_view(*RED_TO_DISPLAY, src=RED)


def test_the_package_exports_what_it_says_it_does():
    assert set(ocio_codegen.__all__) == {
        "AddressError",
        "CDL",
        "Conversion",
        "DEFAULT_CONFIG",
        "DisplayView",
        "Exposure",
        "Grade",
        "HueCurve",
        "Kernel",
        "Primary",
        "RGBCurve",
        "Tone",
        "UnsupportedOpError",
        "__version__",
        "compile_chain",
        "compile_colorspaces",
        "compile_display_view",
        "verify",
    }
    for name in ocio_codegen.__all__:
        assert getattr(ocio_codegen, name) is not None


def test_the_re_exports_are_the_originals():
    assert ocio_codegen.DEFAULT_CONFIG == DEFAULT_CONFIG
    assert ocio_codegen.verify is verify
    assert issubclass(ocio_codegen.AddressError, ValueError)
    assert issubclass(ocio_codegen.UnsupportedOpError, NotImplementedError)


def test_the_graph_api_is_gone():
    """The compiler emits the kernel alone (§spec:execution-model)."""
    assert not hasattr(ocio_codegen, "parameters")


@pytest.mark.usefixtures("cuda_runtime")
def test_verify_holds_the_kernel_it_is_handed(red_render, config, config_uri):
    resolved = resolve_display_view(config, *RED_TO_DISPLAY, src=RED, uri=config_uri)
    result = ocio_codegen.verify(resolved, red_render)
    assert result.ok, str(result)


def test_a_display_view_returns_the_record_with_separate_endpoints(red_render):
    """The section's Verify: the source and the target are fields a consumer
    reads, not text it parses."""
    assert isinstance(red_render, Kernel)
    assert red_render.source == RED
    assert red_render.target == "sRGB - Display"
    assert red_render.steps == (DisplayView(RED, *RED_TO_DISPLAY),)


def test_a_plain_kernel_names_its_two_entry_points(red_render):
    entries = {entry.precision: entry for entry in red_render.entry_points}
    assert entries["f32"].name == "apply_f32"
    assert entries["f16"].name == "apply_f16"
    assert all(entry.arguments == () for entry in entries.values())
    for entry in entries.values():
        assert f'extern "C" __global__ void {entry.name}(' in red_render.code


def test_the_record_source_compiles_under_nvrtc(red_render):
    compiles(red_render.code)


def test_the_record_carries_its_provenance(red_render):
    assert red_render.config_uri == DEFAULT_CONFIG
    assert red_render.config_name
    assert red_render.ocio_version == OCIO.GetVersion()
    assert red_render.encoding == "sdr-video"


def test_the_record_is_immutable(red_render):
    with pytest.raises(dataclasses.FrozenInstanceError):
        red_render.source = "ACEScg"


def test_the_header_carries_the_records_facts_under_the_package_name(red_render):
    """A file stored long before it runs still says what it was compiled
    from, and the provenance names the tool that wrote it."""
    keyed = header(red_render)
    assert keyed
    assert all(key.startswith("ocio_codegen.") for key in keyed)
    assert keyed["ocio_codegen.source"] == RED
    assert keyed["ocio_codegen.target"] == "sRGB - Display"
    assert keyed["ocio_codegen.steps"] == f"{RED} -> {' / '.join(RED_TO_DISPLAY)}"
    assert keyed["ocio_codegen.config.uri"] == DEFAULT_CONFIG
    assert keyed["ocio_codegen.ocio.version"] == OCIO.GetVersion()
    assert keyed["ocio_codegen.target.encoding"] == "sdr-video"
    assert keyed["ocio_codegen.version"] == ocio_codegen.__version__
    assert keyed["ocio_codegen.entry.f32"] == "apply_f32"
    assert keyed["ocio_codegen.device_function"] == red_render.device_function


def test_a_consumer_kernel_calls_the_device_function_per_pixel(red_render):
    """A consumer compiling the source into a kernel of its own calls the
    transform per pixel, without a launch of its own."""
    consumer = f"""
extern "C" __global__ void consumer(float* rgb, int n) {{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    vec3 c = {red_render.device_function}(
        vec3(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]));
    rgb[3 * i] = c.x;
    rgb[3 * i + 1] = c.y;
    rgb[3 * i + 2] = c.z;
}}
"""
    compiles(red_render.code + consumer)


def test_a_conversion_returns_the_record_of_a_one_step_chain():
    kernel = compile_colorspaces(*PAIR)
    assert (kernel.source, kernel.target) == PAIR
    assert kernel.steps == (Conversion(*PAIR),)
    assert header(kernel)["ocio_codegen.steps"] == f"{PAIR[0]} -> {PAIR[1]}"


def test_a_display_view_defaults_its_source_to_the_reference(config):
    kernel = compile_display_view(*DISPLAY_VIEW)
    assert kernel.source == reference_space(config)


def test_live_arguments_are_listed_in_launch_order():
    """Each live argument names its step, its name and its default, in the
    order the entry point takes them after the pixel count
    (§spec:dynamic-properties)."""
    source = reference_space(load_config(DEFAULT_CONFIG))
    kernel = compile_chain([Exposure(), CDL(), DisplayView(source, *DISPLAY_VIEW)])
    (f32,) = [entry for entry in kernel.entry_points if entry.precision == "f32"]
    assert f32.name == "apply_exp_cdl_f32"
    exposure, grade = f32.arguments
    assert (exposure.step, exposure.name, exposure.type) == (
        "exposure",
        "stops",
        "float",
    )
    assert exposure.default == (0.0,)
    assert (grade.step, grade.name, grade.type) == ("cdl", "g", "Grade")
    assert grade.default == (1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0)
    assert re.search(
        r"void apply_exp_cdl_f32\([^)]*float stops, Grade g\)", kernel.code
    )
    compiles(kernel.code)


def test_both_entry_points_accept_a_config(config_uri):
    assert compile_colorspaces(*PAIR, config=config_uri).config_uri == config_uri
    assert compile_display_view(*DISPLAY_VIEW, config=config_uri).config_uri == (
        config_uri
    )


def test_an_unresolvable_color_space_is_refused_against_the_loaded_config():
    with pytest.raises(AddressError, match="not in config"):
        compile_colorspaces("Not A Color Space", "ACES2065-1")


def test_an_unresolvable_view_is_refused_against_the_loaded_config():
    with pytest.raises(AddressError, match="not a view"):
        compile_display_view("sRGB - Display", "Not A View")


def test_the_entry_points_hold_no_logic_of_their_own(config, config_uri):
    """Each is the composition of loading, resolving, and transpiling — so a
    record built by hand out of those three parts is the same record."""
    resolved = resolve_colorspaces(config, *PAIR, uri=config_uri)
    assert compile_colorspaces(*PAIR) == transpile(resolved)


@pytest.mark.parametrize(
    ("pair", "encoding"),
    [
        (PAIR, "scene-linear"),
        (("ACES2065-1", "CIE XYZ-D65 - Display-referred"), "display-linear"),
        (("ACES2065-1", "ACEScct"), "log"),
    ],
)
def test_a_conversion_records_the_targets_encoding(pair, encoding):
    """A consumer bounds a frame by whether it is an encoded signal or a
    quantity of light, and the config answers that per space: the record
    carries the answer so its consumer needs no config of its own."""
    assert compile_colorspaces(*pair).encoding == encoding


@pytest.mark.parametrize(
    ("display_view", "encoding"),
    [
        (DISPLAY_VIEW, "sdr-video"),
        (("Rec.2100-PQ - Display", "ACES 2.0 - HDR 1000 nits (P3 D65)"), "hdr-video"),
    ],
)
def test_a_display_view_records_the_displays_encoding(display_view, encoding):
    assert compile_display_view(*display_view).encoding == encoding


def test_a_newline_in_a_name_stays_inside_the_header_comment(config, config_uri):
    """A config file names its spaces, and a name is copied into the header,
    so a line break in one would end the comment and compile what follows."""
    resolved = dataclasses.replace(
        resolve_colorspaces(config, "ACEScg", "ACES2065-1", uri=config_uri),
        config_uri="studio\n__device__ int injected = 1;\r",
    )
    lines = transpile(resolved).code.splitlines()
    assert any("injected" in line for line in lines)
    assert all(line.startswith("//") for line in lines if "injected" in line)
