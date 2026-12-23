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


if __name__ == "__main__":
    unittest.main()
