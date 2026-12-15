"""ONNX Runtime on a GPU execution provider (§spec:artifact-cost,
§spec:verification).

Which provider a session runs on, and whether the TensorRT-RTX plugin is
installed, are decided on plain values, so they are held here in CPU-only CI.
"""

import sys
import types

import pytest

from ocio_codegen import gpu_runtime


class TestProvider:
    @pytest.mark.parametrize(
        "provider",
        [
            "NvTensorRTRTXExecutionProvider",
            "TensorrtExecutionProvider",
            "CUDAExecutionProvider",
        ],
    )
    def test_a_gpu_provider_is_reported(self, provider):
        assert gpu_runtime.gpu_provider([provider, "CPUExecutionProvider"]) == provider

    def test_a_cpu_fallback_is_refused(self):
        """ONNX Runtime falls back to the CPU without raising when a GPU
        provider fails to load; a CPU graph beside a GPU kernel measures the
        device, not the artifact."""
        with pytest.raises(
            gpu_runtime.NoGpuProviderError, match="GPU execution provider"
        ):
            gpu_runtime.gpu_provider(["CPUExecutionProvider"])


class TestPlugin:
    def test_an_installed_plugin_is_found(self, monkeypatch):
        plugin = types.ModuleType(gpu_runtime.RTX_MODULE)
        plugin.get_library_path = lambda: "/plugin/libprovider.so"
        monkeypatch.setitem(sys.modules, gpu_runtime.RTX_MODULE, plugin)
        assert gpu_runtime.rtx_plugin() is plugin

    def test_an_uninstalled_plugins_leftovers_are_not_the_plugin(self, monkeypatch):
        """The plugin writes soname links into its own directory when imported,
        and uninstalling it leaves them: Python then imports the bare directory
        as an empty namespace package."""
        leftover = types.ModuleType(gpu_runtime.RTX_MODULE)
        monkeypatch.setitem(sys.modules, gpu_runtime.RTX_MODULE, leftover)
        assert gpu_runtime.rtx_plugin() is None


class TestStrictSession:
    def test_the_cuda_provider_computes_in_full_float32(self):
        """ONNX Runtime's CUDA provider enables TF32 by default, which rounds
        the 1x1 convolution's inputs to a 10-bit mantissa: a precision choice
        a consumer makes, not a property of the graph."""
        assert gpu_runtime.gpu_package_providers() == [
            ("TensorrtExecutionProvider", {}),
            ("CUDAExecutionProvider", {"use_tf32": "0"}),
        ]

    @pytest.mark.parametrize(("cpu_fallback", "entry"), [(False, "1"), (True, "0")])
    def test_a_strict_session_refuses_cpu_fallback(self, cpu_fallback, entry):
        """A node the GPU provider cannot place runs on the CPU unless this is
        set, and agreement would then certify the CPU under the provider's
        name."""
        ort = pytest.importorskip("onnxruntime")
        options = gpu_runtime.session_options(ort, cpu_fallback=cpu_fallback)
        assert options.get_session_config_entry(gpu_runtime.NO_CPU_FALLBACK) == entry

    def test_a_refused_fallback_is_named(self):
        message = (
            "[ONNXRuntimeError] : 1 : FAIL : This session contains graph nodes "
            "that are assigned to the default CPU EP, but fallback to CPU EP has "
            "been explicitly disabled by the user."
        )
        refusal = gpu_runtime.fallback_refusal(RuntimeError(message))
        assert isinstance(refusal, gpu_runtime.CpuFallbackError)

    def test_another_failure_is_not_a_refused_fallback(self):
        assert gpu_runtime.fallback_refusal(RuntimeError("out of memory")) is None


#: Both of onnxruntime-gpu's providers, as a runner whose TensorRT loads
#: finds them.
LOADED = [
    ("TensorrtExecutionProvider", {}),
    ("CUDAExecutionProvider", {"use_tf32": "0"}),
]


class TestNamedProvider:
    def test_no_name_keeps_every_loaded_provider(self):
        assert gpu_runtime.restrict(LOADED, None) == LOADED

    def test_a_name_keeps_that_provider_alone(self):
        """A runner whose TensorRT loads would otherwise never exercise the
        CUDA provider, which onnxruntime-gpu prefers it to."""
        assert gpu_runtime.restrict(LOADED, "CUDAExecutionProvider") == [
            ("CUDAExecutionProvider", {"use_tf32": "0"})
        ]

    def test_a_named_provider_that_did_not_load_is_refused(self):
        """Running on another provider would test something other than what
        was asked for and report it as passing."""
        with pytest.raises(gpu_runtime.NoGpuProviderError, match="Tensorrt"):
            gpu_runtime.restrict(LOADED[1:], "TensorrtExecutionProvider")

    def test_an_unknown_name_is_refused(self):
        with pytest.raises(ValueError, match="DmlExecutionProvider"):
            gpu_runtime.GpuRuntime(provider="DmlExecutionProvider")
