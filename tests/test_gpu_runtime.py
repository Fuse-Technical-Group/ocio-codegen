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
            "CoreMLExecutionProvider",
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


class TestCoreML:
    def test_the_graph_runs_as_an_ml_program_on_the_gpu(self):
        """The NeuralNetwork format computes in half precision on the GPU and
        misses the GPU tolerance on half the pinned config; an ML program
        computes in float32. ``CPUAndGPU`` keeps the graph off the Neural
        Engine, which computes only in half precision."""
        assert gpu_runtime.COREML_OPTIONS == {
            "ModelFormat": "MLProgram",
            "MLComputeUnits": "CPUAndGPU",
        }

    def test_macos_takes_core_ml(self):
        assert gpu_runtime.platform_runtime("darwin") == "coreml"

    @pytest.mark.parametrize("platform", ["linux", "win32"])
    def test_elsewhere_takes_nvidia(self, platform):
        assert gpu_runtime.platform_runtime(platform) == "nvidia"
