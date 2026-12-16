"""The package's version, as the installed distribution states it.

pyproject.toml is the one source. This module imports nothing of the
package, so the package root and `transpiler`, which stamps the version
into each artifact's header, can import it in any order.
"""

from importlib.metadata import version

__version__ = version("ocio-codegen")
