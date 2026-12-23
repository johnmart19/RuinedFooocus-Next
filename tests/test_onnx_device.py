"""ONNX models never run on a "graphics card" that is the processor in disguise."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.features.image_processing import onnx_session


class OnnxDeviceTests(unittest.TestCase):
    def device(self, *vendors):
        devices = [
            SimpleNamespace(ep_name=onnx_session.GPU, device=SimpleNamespace(vendor_id=vendor))
            for vendor in vendors
        ]
        runtime = SimpleNamespace(get_ep_devices=lambda: devices)
        with (
            patch.dict(sys.modules, {"onnxruntime": runtime}),
            patch.object(onnx_session, "_registered", True),
        ):
            return onnx_session._gpu_device()

    def test_software_devices_are_passed_over(self):
        self.assertIsNone(self.device(0x1414))  # WSL's, and Windows' basic display driver.
        self.assertIsNone(self.device(0x10005))  # Mesa's software Vulkan.
        self.assertEqual(self.device(0x1414, 0x1002).device.vendor_id, 0x1002)

    def test_unknown_free_memory_means_the_processor(self):
        from ruinedfooocus.app import resource_monitor
        from ruinedfooocus.packaging import backend_preferences

        with patch.object(backend_preferences, "force_cpu_for_auxiliary", return_value=False):
            for free, room in ((None, False), (2 * 1024**3, False), (9 * 1024**3, True)):
                with patch.object(
                    resource_monitor, "sample", return_value={"vram": {"free": free}}
                ):
                    self.assertEqual(onnx_session.room_for(1024), room)


if __name__ == "__main__":
    unittest.main()
