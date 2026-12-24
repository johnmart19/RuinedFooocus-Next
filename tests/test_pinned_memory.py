"""Pinned RAM is off on Windows with AMD's ROCm, however the app was started."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import comfy_compat


class InstalledTorchDecidesTests(unittest.TestCase):
    def test_a_start_without_a_platform_name_still_knows_rocm(self):
        with (
            patch.dict(comfy_compat.os.environ, {"TORCH_PLATFORM": ""}),
            patch(
                "ruinedfooocus.packaging.hardware_inventory.installed_torch_kind",
                return_value="rocm",
            ),
        ):
            self.assertEqual(comfy_compat._native_mask_backend(object()), "hip")


if __name__ == "__main__":
    unittest.main()
