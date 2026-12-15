"""ONNX Runtime on a GPU execution provider (§spec:artifact-cost,
§spec:verification).

A consumer runs the graph under TensorRT, TensorRT-RTX or CUDA on an NVIDIA
device, or under Core ML on a Mac. Two runtimes carry the NVIDIA providers and
install the same onnxruntime module, so an environment holds one of them: the
plain onnxruntime package beside NVIDIA's TensorRT-RTX plugin (the bench-rtx
extra), or onnxruntime-gpu with its TensorRT and CUDA providers (the bench
extra). On macOS the plain package carries the Core ML provider itself.
`GpuRuntime` builds sessions on whichever the environment carries, for the
bench's timing and the suite's GPU verification alike.

ONNX Runtime falls back to the CPU without raising when a GPU provider fails
to load, so every session is checked against the provider it reports.
"""

from __future__ import annotations

import contextlib
import ctypes
import importlib
import pathlib
import sys
from collections.abc import Mapping, Sequence

import numpy as np
import onnx

#: The TensorRT-RTX execution provider. NVIDIA ships it as a plugin library
#: beside the plain onnxruntime package, which ONNX Runtime registers at run
#: time.
RTX_PROVIDER = "NvTensorRTRTXExecutionProvider"

#: The module the TensorRT-RTX plugin's package installs.
RTX_MODULE = "onnxruntime_ep_nv_tensorrt_rtx"

#: The providers onnxruntime-gpu carries, preferred first: TensorRT fuses more
#: of the graph where its libraries load.
GPU_PACKAGE_PROVIDERS = ("TensorrtExecutionProvider", "CUDAExecutionProvider")

#: Apple's Core ML provider, which the plain onnxruntime package carries on
#: macOS.
COREML_PROVIDER = "CoreMLExecutionProvider"

#: How the Core ML provider compiles the graph. The NeuralNetwork format
#: computes in half precision on the GPU and misses the GPU tolerance on half
#: the pinned config; an ML program computes in float32. ``CPUAndGPU`` keeps
#: the graph off the Neural Engine, which computes only in half precision.
COREML_OPTIONS = {"ModelFormat": "MLProgram", "MLComputeUnits": "CPUAndGPU"}

#: Every GPU execution provider a graph may run under.
PROVIDERS = (RTX_PROVIDER, *GPU_PACKAGE_PROVIDERS, COREML_PROVIDER)

#: The CUDA runtime the TensorRT-RTX plugin links against, by soname.
CUDA_RUNTIME = "libcudart.so.13"


class NoGpuProviderError(RuntimeError):
    """ONNX Runtime has no GPU execution provider for the graph."""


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


def platform_runtime(platform: str) -> str:
    """Returns which family of GPU providers ``platform`` runs the graph
    under: ``coreml`` on macOS, and ``nvidia`` elsewhere."""
    return "coreml" if platform == "darwin" else "nvidia"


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
    provider: Core ML on macOS; elsewhere TensorRT-RTX where its plugin is
    installed, and otherwise onnxruntime-gpu's TensorRT provider where its
    libraries load, then its CUDA provider."""

    def __init__(self) -> None:
        # ONNX Runtime lists every provider it was built with, loadable or
        # not, so the provider is known once a session reports it.
        self.provider_name: str | None = None
        if platform_runtime(sys.platform) == "coreml":
            import onnxruntime as ort

            self._ort = ort
            self._devices = None
            self._coreml = True
            _require_coreml(ort)
            # Apple silicon shares one memory between the CPU and the GPU, and
            # the Core ML provider reads its input from host memory.
            self._place = ("cpu", 0)
            return
        self._coreml = False
        plugin = rtx_plugin()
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
            self._place = ("cuda", 0)

    @property
    def version(self) -> str:
        return self._ort.__version__

    def device_value(self, shape: Sequence[int]):
        """Returns a float32 OrtValue of ``shape`` on the provider's device."""
        return self._ort.OrtValue.ortvalue_from_shape_and_type(
            list(shape), np.float32, *self._place
        )

    def session(self, model: onnx.ModelProto, sizes: Mapping[str, int] | None = None):
        """Returns a session running ``model`` on the GPU provider, or raises
        `NoGpuProviderError` where ONNX Runtime fell back to the CPU.

        ``sizes`` fixes the graph's free dimensions by name. TensorRT-RTX
        otherwise builds an engine for every size the graph accepts; a
        real-time pipeline runs one.
        """
        options = self._ort.SessionOptions()
        options.log_severity_level = 3
        if self._coreml:
            for name, size in (sizes or {}).items():
                options.add_free_dimension_override_by_name(name, size)
            session = self._ort.InferenceSession(
                model.SerializeToString(),
                options,
                providers=[(COREML_PROVIDER, COREML_OPTIONS)],
            )
        elif self._devices is not None:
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
                    providers=list(GPU_PACKAGE_PROVIDERS),
                )
        self.provider_name = gpu_provider(session.get_providers())
        return session

    def run(self, model: onnx.ModelProto, samples: np.ndarray) -> np.ndarray:
        """Returns ``model``'s answer for ``samples`` on the GPU provider."""
        session = self.session(model)
        feed = {model.graph.input[0].name: np.ascontiguousarray(samples, np.float32)}
        return session.run(None, feed)[0]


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


def _require_coreml(ort) -> None:
    """Raises `NoGpuProviderError` unless this ONNX Runtime carries the Core
    ML provider."""
    if COREML_PROVIDER not in ort.get_available_providers():
        raise NoGpuProviderError(
            "this ONNX Runtime has no Core ML execution provider; install the "
            "verify extra, whose onnxruntime carries it on macOS"
        )


def device_name() -> str:
    """Returns the Mac's chip, which holds its GPU, as the system reports it."""
    import subprocess

    return subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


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
