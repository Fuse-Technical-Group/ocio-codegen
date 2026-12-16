"""The scaffold builds, its dependencies resolve, and its modules keep their
import boundaries (§spec:architecture)."""

import ast
import pathlib

import onnx
import PyOpenColorIO as OCIO
import pytest

import ocio_codegen

#: Where the package's modules live.
PACKAGE = pathlib.Path(ocio_codegen.__file__).parent

#: The modules that hold the ONNX graph or verify an artifact. Kernel
#: generation and execution reach none of them, so a change to the graph or
#: to the oracle cannot break the kernel (§spec:architecture).
GRAPH_AND_ORACLE = {"oracle", "emitters", "builder", "compiler", "aces2", "gpu_runtime"}


def imported_modules(name: str) -> set[str]:
    """Returns the package modules ``name`` imports, anywhere in its body."""
    tree = ast.parse((PACKAGE / f"{name}.py").read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "ocio_codegen":
                found.update(alias.name for alias in node.names)
            elif node.module.startswith("ocio_codegen."):
                found.add(node.module.removeprefix("ocio_codegen."))
        elif isinstance(node, ast.Import):
            found.update(
                alias.name.removeprefix("ocio_codegen.")
                for alias in node.names
                if alias.name.startswith("ocio_codegen.")
            )
    return found


def test_package_is_installed():
    assert ocio_codegen.__version__


def test_runtime_dependencies_import():
    assert OCIO.GetVersion()
    assert onnx.__version__


@pytest.mark.parametrize("module", ["transpiler", "cuda"])
def test_kernel_modules_import_neither_the_graph_nor_the_oracle(module):
    assert imported_modules(module) & GRAPH_AND_ORACLE == set()


def test_transpiling_stands_apart_from_compiling_and_launching():
    """The transpiler works on the text OCIO hands over, so it needs neither
    NVRTC nor the driver, and reaches neither through ``cuda``."""
    assert "cuda" not in imported_modules("transpiler")
