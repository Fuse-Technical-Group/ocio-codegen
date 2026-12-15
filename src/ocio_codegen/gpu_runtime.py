"""ONNX Runtime on a GPU execution provider (§spec:artifact-cost,
§spec:verification).

A consumer runs the graph under TensorRT, TensorRT-RTX or CUDA. Two runtimes
carry those providers and install the same onnxruntime module, so an
environment holds one of them: the plain onnxruntime package beside NVIDIA's
TensorRT-RTX plugin (the bench-rtx extra), or onnxruntime-gpu with its
TensorRT and CUDA providers (the bench extra). `GpuRuntime` builds sessions on
whichever the environment carries, for the bench's timing and the suite's GPU
verification alike.

ONNX Runtime falls back to the CPU without raising when a GPU provider fails
to load, so every session is checked against the provider it reports. It
also places a node its provider has no kernel for on the CPU; a verifying
session refuses that, so agreement is a statement about the GPU.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import onnx

from ocio_codegen.oracle import graph_inputs

#: The TensorRT-RTX execution provider. NVIDIA ships it as a plugin library
#: beside the plain onnxruntime package, which ONNX Runtime registers at run
#: time.
RTX_PROVIDER = "NvTensorRTRTXExecutionProvider"

#: The module the TensorRT-RTX plugin's package installs.
RTX_MODULE = "onnxruntime_ep_nv_tensorrt_rtx"

#: The providers onnxruntime-gpu carries, preferred first: TensorRT fuses more
#: of the graph where its libraries load.
GPU_PACKAGE_PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider")

#: Every GPU execution provider a graph may run under.
PROVIDERS = (RTX_PROVIDER, *GPU_PACKAGE_PROVIDERS)

#: The CUDA runtime the TensorRT-RTX plugin links against, by soname.
CUDA_RUNTIME = "libcudart.so.13"

#: The session entry that refuses a node the GPU provider cannot place,
#: rather than running it on the CPU.
NO_CPU_FALLBACK = "session.disable_cpu_ep_fallback"

#: What ONNX Runtime's refusal says, which is all that tells it apart: the
#: runtime raises one exception type for every failure.
FALLBACK_REFUSED = "fallback to CPU EP has been explicitly disabled"

#: Full float32 arithmetic on the CUDA provider. It enables TF32 by default,
#: which rounds the 1x1 convolution's inputs to a 10-bit mantissa: a precision
#: choice a consumer makes, not a property of the graph.
CUDA_OPTIONS = {"use_tf32": "0"}


class NoGpuProviderError(RuntimeError):
    """ONNX Runtime has no GPU execution provider for the graph."""


class CpuFallbackError(RuntimeError):
    """The GPU provider has no kernel for a node of the graph, and the
    session refused to run that node on the CPU."""


def gpu_package_providers() -> list[tuple[str, dict[str, str]]]:
    """Returns onnxruntime-gpu's providers, preferred first, each with the
    options its sessions take."""
    options = {"CUDAExecutionProvider": CUDA_OPTIONS}
    return [(name, dict(options.get(name, {}))) for name in GPU_PACKAGE_PROVIDERS]


def session_options(ort, *, cpu_fallback: bool):
    """Returns session options that run a node the GPU provider cannot place
    on the CPU only where ``cpu_fallback`` allows it."""
    options = ort.SessionOptions()
    options.log_severity_level = 3
    options.add_session_config_entry(NO_CPU_FALLBACK, "0" if cpu_fallback else "1")
    return options


def fallback_refusal(error: Exception) -> CpuFallbackError | None:
    """Returns ``error`` as a `CpuFallbackError` where it is ONNX Runtime
    refusing a node the GPU provider cannot place, or None."""
    if FALLBACK_REFUSED in str(error):
        return CpuFallbackError(str(error).splitlines()[0])
    return None


def gpu_provider(session_providers: Sequence[str]) -> str:
    """Returns the GPU provider a session runs on, or raises
    `NoGpuProviderError`. ONNX Runtime falls back to the CPU without raising
    when a GPU provider fails to load, so the session's own list is the one
    that answers."""
    first = session_providers[0] if session_providers else None
    if first not in PROVIDERS:
        raise NoGpuProviderError(
            "ONNX Runtime fell back to the CPU because no GPU execution provider "
            "loaded; check that the bench or bench-rtx extra's libraries load"
        )
    return first


def rtx_plugin():
    """Returns the TensorRT-RTX plugin's module, or None where it is not
    installed."""
    try:
        plugin = importlib.import_module(RTX_MODULE)
    except ImportError:
        return None
    # The plugin writes soname links into its own directory when imported,
    # and uninstalling it leaves them: Python then imports the bare directory
    # as an empty namespace package.
    return plugin if hasattr(plugin, "get_library_path") else None


class GpuRuntime:
    """Builds ONNX Runtime sessions on the environment's GPU execution
    provider: TensorRT-RTX where its plugin is installed, and otherwise
    onnxruntime-gpu's TensorRT provider where its libraries load, then its
    CUDA provider.

    ``provider`` names the one provider to run on, where the environment
    carries it, and raises `NoGpuProviderError` where it does not.

    A session runs every node on the provider unless ``cpu_fallback`` allows
    ONNX Runtime to place a node the provider cannot run on the CPU, as a
    consumer's session does by default.
    """

    def __init__(
        self, *, cpu_fallback: bool = False, provider: str | None = None
    ) -> None:
        if provider is not None and provider not in PROVIDERS:
            raise ValueError(f"{provider!r} is not one of {', '.join(PROVIDERS)}")
        self._cpu_fallback = cpu_fallback
        plugin = rtx_plugin() if provider in (None, RTX_PROVIDER) else None
        if provider == RTX_PROVIDER and plugin is None:
            raise NoGpuProviderError(
                f"{RTX_PROVIDER} needs its plugin; install the bench-rtx extra"
            )
        if plugin is not None:
            _load_cuda_runtime(pathlib.Path(plugin.get_library_path()).parent)
        import onnxruntime as ort

        self._ort = ort
        if plugin is not None:
            self._devices = _rtx_devices(ort, plugin.get_library_path())
            # The plugin's device carries NVIDIA's vendor id, and ONNX Runtime
            # has no transfer path to a vendor-less GPU device.
            self._place = ("gpu", 0, ort.OrtDeviceVendorId.NVIDIA)
        else:
            self._devices = None
            _require_gpu_package(ort)
            self._providers = restrict(_loadable_providers(ort), provider)
            self._place = ("cuda", 0)
        # ONNX Runtime lists every provider it was built with, loadable or
        # not, so the provider is known once a session reports it.
        self.provider_name: str | None = None

    @property
    def version(self) -> str:
        return self._ort.__version__

    def device_value(self, shape: Sequence[int]):
        """Returns a float32 OrtValue of ``shape`` on the provider's device."""
        return self._ort.OrtValue.ortvalue_from_shape_and_type(
            list(shape), np.float32, *self._place
        )

    def session(self, model: onnx.ModelProto, sizes: Mapping[str, int] | None = None):
        """Returns a session running ``model`` on the GPU provider. Raises
        `NoGpuProviderError` where ONNX Runtime fell back to the CPU, and
        `CpuFallbackError` where a node needs the CPU and the runtime
        refuses that.

        ``sizes`` fixes the graph's free dimensions by name. TensorRT-RTX
        otherwise builds an engine for every size the graph accepts; a
        real-time pipeline runs one.
        """
        options = session_options(self._ort, cpu_fallback=self._cpu_fallback)
        try:
            if self._devices is not None:
                for name, size in (sizes or {}).items():
                    options.add_free_dimension_override_by_name(name, size)
                options.add_provider_for_devices(self._devices, {})
                session = self._ort.InferenceSession(
                    model.SerializeToString(), sess_options=options
                )
            else:
                # ONNX Runtime prints a provider that fails to load, and its
                # fallback, to standard output, where a report goes.
                with contextlib.redirect_stdout(sys.stderr):
                    session = self._ort.InferenceSession(
                        model.SerializeToString(),
                        options,
                        providers=self._providers,
                    )
        except Exception as exc:  # ONNX Runtime raises its own unexported types
            refusal = fallback_refusal(exc)
            if refusal is None:
                raise
            raise refusal from exc
        self.provider_name = gpu_provider(session.get_providers())
        return session

    def run(
        self,
        model: onnx.ModelProto,
        samples: np.ndarray,
        parameters: Mapping[str, Any] | None = None,
    ) -> np.ndarray:
        """Returns ``model``'s answer for ``samples`` on the GPU provider,
        with ``parameters`` bound to its live inputs, as
        `oracle.run_graph` binds them."""
        return self.session(model).run(None, graph_inputs(samples, parameters))[0]


def _load_cuda_runtime(plugin_dir: pathlib.Path) -> None:
    """Loads the CUDA runtime the TensorRT-RTX plugin links against.

    The plugin finds the runtime by soname. A host with CUDA installed
    resolves it there. The wheel bundles a copy under a versioned file name
    only, so a host without CUDA cannot resolve the soname, and this loads
    the bundled copy under it.
    """
    try:
        ctypes.CDLL(CUDA_RUNTIME, mode=ctypes.RTLD_GLOBAL)
    except OSError:
        bundled = sorted(plugin_dir.glob(f"{CUDA_RUNTIME}.*"))
        if not bundled:
            raise
        ctypes.CDLL(str(bundled[-1]), mode=ctypes.RTLD_GLOBAL)


def _rtx_devices(ort, library: str) -> list:
    """Returns the TensorRT-RTX plugin's devices, registering it first."""
    # Registering a plugin twice in one process is an error, and a process
    # may build more than one runtime.
    if not any(d.ep_name == RTX_PROVIDER for d in ort.get_ep_devices()):
        ort.register_execution_provider_library(RTX_PROVIDER, library)
    devices = [d for d in ort.get_ep_devices() if d.ep_name == RTX_PROVIDER]
    if not devices:
        raise NoGpuProviderError(
            "the TensorRT-RTX execution provider found no supported GPU; it "
            "needs an NVIDIA RTX card, Ampere or later"
        )
    return devices


def restrict(
    loaded: list[tuple[str, dict[str, str]]], provider: str | None
) -> list[tuple[str, dict[str, str]]]:
    """Returns the ``loaded`` provider entries a runtime asked for ``provider``
    runs on: all of them where it names none. Raises `NoGpuProviderError`
    where the named provider did not load."""
    if provider is None:
        return loaded
    kept = [entry for entry in loaded if entry[0] == provider]
    if not kept:
        raise NoGpuProviderError(f"{provider} does not load in this environment")
    return kept


def _loadable_providers(ort) -> list[tuple[str, dict[str, str]]]:
    """Returns the onnxruntime-gpu providers whose libraries load here.

    ONNX Runtime lists every provider it was built with, and where one fails
    to load it retries the session with the CPU provider named explicitly,
    which a session refusing CPU fallback rejects. A session over a one-node
    graph finds the loadable ones first, so a refusing session names only
    those.
    """
    image = onnx.helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, [1])
    probe = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("Identity", ["image"], ["out"])],
            "probe",
            [image],
            [onnx.helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1])],
        )
    )
    options = ort.SessionOptions()
    options.log_severity_level = 3
    with contextlib.redirect_stdout(sys.stderr):
        loaded = ort.InferenceSession(
            probe.SerializeToString(), options, providers=gpu_package_providers()
        ).get_providers()
    return [entry for entry in gpu_package_providers() if entry[0] in loaded]


def _require_gpu_package(ort) -> None:
    """Raises `NoGpuProviderError` unless onnxruntime-gpu's CUDA provider is
    available."""
    # The CUDA and cuDNN libraries the bench extra installs from PyPI are not
    # on the loader's path until this loads them. The CPU-only package has no
    # such function, and the provider check below refuses.
    preload = getattr(ort, "preload_dlls", None)
    if preload is not None:
        preload()
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise NoGpuProviderError(
            "this ONNX Runtime has no GPU execution provider; install the bench "
            "extra for TensorRT and CUDA, or bench-rtx for TensorRT-RTX"
        )
