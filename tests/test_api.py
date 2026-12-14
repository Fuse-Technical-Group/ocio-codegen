"""The package's public surface (§spec:op-emission).

Two entry points, each loading a config, resolving a request against it, and
compiling the processor OCIO returns. They hold no logic of their own, so what
is worth testing is that they wire the right modules together and that what
they hand back verifies.
"""

import onnx
import pytest

import ocio_codegen
from ocio_codegen import (
    AddressError,
    compile_colorspaces,
    compile_display_view,
)
from ocio_codegen.addressing import (
    DEFAULT_CONFIG,
    METADATA_PREFIX,
    TARGET_ENCODING_KEY,
    Resolved,
    reference_space,
    resolve_colorspaces,
    resolve_display_view,
)
from ocio_codegen.builder import PRECISION
from ocio_codegen.compiler import compile_processor, op_names
from ocio_codegen.oracle import verify as oracle_verify

#: The pair §spec:verification names: a camera log
#: encoding back to the reference.
PAIR = ("Log3G10 REDWideGamutRGB", "ACES2065-1")

#: A closed-form display view.
DISPLAY_VIEW = ("sRGB - Display", "Un-tone-mapped")

#: A tone-mapped view on the same display, which reaches it through the ACES
#: 2.0 output transform — the heaviest op either entry point emits.
TONE_MAPPED_VIEW = ("sRGB - Display", "ACES 2.0 - SDR 100 nits (Rec.709)")


def metadata(model):
    return {entry.key: entry.value for entry in model.metadata_props}


def test_the_package_exports_what_it_says_it_does():
    assert set(ocio_codegen.__all__) == {
        "AddressError",
        "DEFAULT_CONFIG",
        "UnsupportedOpError",
        "__version__",
        "compile_colorspaces",
        "compile_display_view",
        "parameters",
        "verify",
    }
    for name in ocio_codegen.__all__:
        assert getattr(ocio_codegen, name) is not None


def test_a_graph_without_a_grade_carries_no_live_parameters():
    """``parameters`` answers off the artifact, so a caller asks what it can
    vary rather than assuming (§spec:dynamic-properties). Nothing in the pinned
    config carries a dynamic property, so this pair's answer is empty."""
    assert ocio_codegen.parameters(compile_colorspaces(*PAIR)) == {}


def test_the_re_exports_are_the_originals():
    assert ocio_codegen.DEFAULT_CONFIG == DEFAULT_CONFIG
    assert ocio_codegen.verify is oracle_verify
    assert issubclass(ocio_codegen.AddressError, ValueError)
    assert issubclass(ocio_codegen.UnsupportedOpError, NotImplementedError)


def test_compile_colorspaces_returns_a_model_that_verifies(config, check):
    model = compile_colorspaces(*PAIR)
    assert isinstance(model, onnx.ModelProto)
    result = check(config.getProcessor(*PAIR), model=model)
    assert result.ok, str(result)
    assert result.compared > 0


def test_compile_colorspaces_records_its_provenance_and_precision():
    recorded = metadata(compile_colorspaces(*PAIR))
    assert recorded[f"{METADATA_PREFIX}config.uri"] == DEFAULT_CONFIG
    assert recorded[f"{METADATA_PREFIX}endpoints"] == f"{PAIR[0]} -> {PAIR[1]}"
    assert recorded[f"{METADATA_PREFIX}precision"] == PRECISION == "float32"


def test_compile_display_view_returns_a_model_that_verifies(config, check):
    model = compile_display_view(*DISPLAY_VIEW)
    processor = resolve_display_view(
        config, *DISPLAY_VIEW, uri=DEFAULT_CONFIG
    ).processor
    result = check(processor, model=model)
    assert result.ok, str(result)
    assert result.compared > 0


def test_compile_display_view_defaults_its_source_to_the_reference(config):
    recorded = metadata(compile_display_view(*DISPLAY_VIEW))
    display, view = DISPLAY_VIEW
    expected = f"{reference_space(config)} -> {display} / {view}"
    assert recorded[f"{METADATA_PREFIX}endpoints"] == expected


def test_compile_display_view_takes_an_explicit_source(config):
    recorded = metadata(compile_display_view(*DISPLAY_VIEW, src="ACEScg"))
    display, view = DISPLAY_VIEW
    assert recorded[f"{METADATA_PREFIX}endpoints"] == f"ACEScg -> {display} / {view}"


def test_both_entry_points_accept_a_config(config_uri):
    assert compile_colorspaces(*PAIR, config=config_uri) is not None
    assert compile_display_view(*DISPLAY_VIEW, config=config_uri) is not None


def test_an_unresolvable_color_space_is_refused_against_the_loaded_config():
    with pytest.raises(AddressError, match="not in config"):
        compile_colorspaces("Not A Color Space", "ACES2065-1")


def test_an_unresolvable_view_is_refused_against_the_loaded_config():
    with pytest.raises(AddressError, match="not a view"):
        compile_display_view("sRGB - Display", "Not A View")


def test_a_tone_mapped_display_view_returns_a_model_that_verifies(config, check):
    """The request this entry point used to refuse. It is what a consumer
    running a scene-referred working space actually asks for, so the public
    surface is held against the oracle on it rather than on the closed-form
    view alone."""
    model = compile_display_view(*TONE_MAPPED_VIEW)
    processor = resolve_display_view(
        config, *TONE_MAPPED_VIEW, uri=DEFAULT_CONFIG
    ).processor
    result = check(processor, model=model)
    assert result.ok, str(result)
    assert result.compared > 0


def test_a_view_with_no_ops_compiles_to_a_pass_through(config, check):
    """``Raw`` resolves to an empty op list, which the builder closes over with
    an Identity rather than failing to make a graph."""
    processor = resolve_display_view(
        config, "sRGB - Display", "Raw", uri=DEFAULT_CONFIG
    ).processor
    assert op_names(processor) == []
    result = check(processor, model=compile_display_view("sRGB - Display", "Raw"))
    assert result.ok, str(result)


def test_the_entry_points_hold_no_logic_of_their_own(config, config_uri):
    """Each is the composition of loading, resolving, and compiling — so a
    model built by hand out of those three parts is the same model."""
    resolved = resolve_colorspaces(config, *PAIR, uri=config_uri)
    assert isinstance(resolved, Resolved)
    assert (
        compile_colorspaces(*PAIR).SerializeToString()
        == compile_processor(resolved).SerializeToString()
    )


@pytest.mark.parametrize(
    ("pair", "encoding"),
    [
        (PAIR, "scene-linear"),
        (("ACES2065-1", "CIE XYZ-D65 - Display-referred"), "display-linear"),
        (("ACES2065-1", "ACEScct"), "log"),
    ],
)
def test_compile_colorspaces_records_the_targets_encoding(pair, encoding):
    """A consumer bounds a frame by whether it is an encoded signal or a
    quantity of light, and the config answers that per space: the graph
    carries the answer so its consumer needs no config of its own."""
    recorded = metadata(compile_colorspaces(*pair))
    assert recorded[TARGET_ENCODING_KEY] == encoding


@pytest.mark.parametrize(
    ("display_view", "encoding"),
    [
        (DISPLAY_VIEW, "sdr-video"),
        (("Rec.2100-PQ - Display", "ACES 2.0 - HDR 1000 nits (P3 D65)"), "hdr-video"),
    ],
)
def test_compile_display_view_records_the_displays_encoding(display_view, encoding):
    recorded = metadata(compile_display_view(*display_view))
    assert recorded[TARGET_ENCODING_KEY] == encoding
