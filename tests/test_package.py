"""The scaffold builds, its dependencies resolve, and its modules keep their
import boundaries (§spec:architecture)."""

import ast
import importlib.metadata
import pathlib

import PyOpenColorIO as OCIO
import pytest

import ocio_codegen

#: Where the package's modules live.
PACKAGE = pathlib.Path(ocio_codegen.__file__).parent

#: The modules that verify or measure a kernel. Kernel generation and
#: execution reach neither, so a change to how a kernel is held against OCIO
#: cannot break the kernel (§spec:architecture).
VERIFYING = {"oracle", "breakpoints", "bench"}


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


def test_the_version_is_the_installed_distributions():
    """pyproject.toml states the version once, and the package reads it back
    from the installed metadata."""
    assert ocio_codegen.__version__ == importlib.metadata.version("ocio-codegen")


def test_the_version_module_imports_nothing_of_the_package():
    """``transpiler`` and the package root both read the version from it, so
    neither has to import before the other."""
    assert imported_modules("_version") == set()
    assert "_version" in imported_modules("transpiler")


def test_runtime_dependencies_import():
    assert OCIO.GetVersion()


def test_no_dependency_reaches_onnx():
    """The compiler emits the kernel alone (§spec:execution-model), so no
    extra pulls in a graph format or its runtime."""
    requirements = importlib.metadata.requires("ocio-codegen") or []
    assert not [r for r in requirements if r.lower().startswith("onnx")]


@pytest.mark.parametrize("module", ["transpiler", "cuda"])
def test_kernel_modules_import_nothing_that_verifies(module):
    assert imported_modules(module) & VERIFYING == set()


def test_transpiling_stands_apart_from_compiling_and_launching():
    """The transpiler works on the text OCIO hands over, so it needs neither
    NVRTC nor the driver, and reaches neither through ``cuda``."""
    assert "cuda" not in imported_modules("transpiler")
