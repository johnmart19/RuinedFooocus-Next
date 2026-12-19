import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.packaging.hardware_inventory import image_backend_choices, llm_backend_choices
from ruinedfooocus.packaging.runtime_support import select_torch_platform
from ruinedfooocus.packaging.vendor_admission import windows_recipe_evidence


IRIS = {
    "name": "11th Gen Core Processor GT2 [Iris Xe Graphics]",
    "vendor": "intel",
    "pci_id": "8086:9a49",
    "adapter_id": "iris",
}
ARC = {
    "name": "DG2 [Arc Xe Graphics]",
    "vendor": "intel",
    "pci_id": "8086:56a7",
    "adapter_id": "arc",
}


class IntelRuntimeTests(unittest.TestCase):
    def test_iris_is_a_vulkan_candidate_but_not_an_xpu_candidate(self):
        self.assertEqual(
            image_backend_choices([IRIS], "Windows", {}, "AMD64"), ["auto", "openvino", "cpu"]
        )
        self.assertIn("Vulkan", llm_backend_choices([IRIS], "Windows", "AMD64"))

    def test_sycl_only_for_arc_and_core_ultra(self):
        # Tiger Lake's Level Zero runtime crashes SYCL llama.cpp listing devices.
        self.assertNotIn("SYCL", llm_backend_choices([IRIS], "Windows", "AMD64"))
        self.assertIn("SYCL", llm_backend_choices([ARC], "Windows", "AMD64"))
        from ruinedfooocus.packaging import support_matrix

        with patch.object(support_matrix.inventory, "llama_installed", return_value=[]):
            rows = {
                row["option"]: row
                for row in support_matrix.llama_rows([IRIS], "Windows", "Windows", "AMD64")
            }
        self.assertEqual(rows["SYCL"]["status"], "Not available")
        self.assertEqual(rows["SYCL"]["note"], support_matrix.XPU_DEVICE_NOTE)

    @patch.dict(os.environ, LLAMA_SERVER="")
    def test_saved_sycl_on_iris_stops_before_runtime_selection(self):
        from ruinedfooocus.backends.llama import llama_server, llama_update

        with (
            patch("ruinedfooocus.packaging.hardware_inventory.detect_gpus", return_value=[IRIS]),
            patch.object(llama_update, "automatic_update_enabled", return_value=False),
            patch.object(llama_update, "selected_build", side_effect=AssertionError("selected")),
            self.assertRaisesRegex(llama_server.RuntimeUnavailable, "SYCL.*Auto"),
        ):
            llama_server.resolve_runtime(True, "SYCL")

    def test_mixed_hardware_catalogue_keeps_cuda_and_rocm(self):
        adapters = [IRIS, {"vendor": "nvidia"}, {"vendor": "amd"}]
        self.assertEqual(
            image_backend_choices(adapters, "Windows", {}, "AMD64"),
            ["auto", "cuda", "rocm", "openvino", "cpu"],
        )

    def test_catalogue_and_windows_acquisition_agree_on_device_family(self):
        inventory = {
            "build": "26200",
            "drivers": [
                {"DeviceID": r"PCI\VEN_8086&DEV_9A49", "DriverVersion": "32.0.101.9033"},
                {"DeviceID": r"PCI\VEN_8086&DEV_56A7", "DriverVersion": "32.0.101.9033"},
            ],
        }
        rejected, accepted = windows_recipe_evidence("xpu", [IRIS, ARC], inventory)
        self.assertIs(rejected["hardware_supported"], False)
        self.assertIs(accepted["hardware_supported"], True)
        self.assertIn("xpu", image_backend_choices([ARC], "Windows", {}, "AMD64"))

    @patch.dict(os.environ, TORCH_PLATFORM="")
    @patch("ruinedfooocus.packaging.cuda_selection.nvidia_info", return_value=(None, None))
    @patch("ruinedfooocus.packaging.cuda_selection.select_cuda", return_value="cu132")
    def test_automatic_selection_preserves_amd_and_nvidia(self, select_cuda, _nvidia_info):
        iris = SimpleNamespace(vendor_id="8086", device_name=IRIS["name"])
        arc = SimpleNamespace(vendor_id="8086", device_name=ARC["name"])
        amd = SimpleNamespace(vendor_id="1002", device_name="Radeon RX 7900 XTX")
        nvidia = SimpleNamespace(vendor_id="10de", device_name="GeForce RTX 5090")
        platforms = {"8086": "xpu", "1002": "rocm10.2"}
        for gpus, expected in (
            ([iris], "cpu"),
            ([iris, arc], "xpu"),
            ([iris, amd], "rocm10.2"),
            ([iris, nvidia], "cu132"),
        ):
            with self.subTest(expected=expected):
                runtime = SimpleNamespace(
                    device_db=SimpleNamespace(get_gpus=lambda cards=gpus: cards),
                    platform_detection=SimpleNamespace(
                        get_torch_platform=lambda cards: (
                            platforms[cards[0].vendor_id] if cards else "cpu"
                        )
                    ),
                )
                self.assertEqual(select_torch_platform(runtime, "Windows"), expected)
        select_cuda.assert_called_once_with([nvidia])
