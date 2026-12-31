"""Which CUDA packages fit an NVIDIA card and its driver."""

import unittest
from unittest.mock import patch

from ruinedfooocus.backends.llama import llama_installer
from ruinedfooocus.packaging.cuda_selection import cuda_candidates


class CudaSelectionTests(unittest.TestCase):
    def test_pytorch_for_the_driver(self):
        for card, capability, driver, expected in (
            ("GTX 1060, driver 582", 6.1, (13, 0), ["cu126", "cu124"]),
            ("GTX 1060, driver 535", 6.1, (12, 2), ["cu126", "cu124"]),
            ("RTX 3060, driver 535", 8.6, (12, 2), ["cu126", "cu124"]),
            ("RTX 3060, driver 550", 8.6, (12, 4), ["cu126", "cu124"]),
            ("RTX 3060, driver 582", 8.6, (13, 0), ["cu130", "cu128", "cu126", "cu124"]),
            ("RTX 5090, driver 572", 12.0, (12, 8), ["cu128"]),
            ("RTX 5090, driver 566", 12.0, (12, 7), []),
            ("RTX 3060, driver 470", 8.6, (11, 4), []),
        ):
            with self.subTest(card):
                self.assertEqual(cuda_candidates(capability, driver), expected)

    def test_llama_cpp_for_the_driver(self):
        new = llama_installer.CUDA_BACKEND
        for card, capability, driver, backend, message in (
            ("RTX 4090, driver 582", 8.9, (13, 0), new, None),
            ("RTX 2060, driver 582", 7.5, (13, 0), new, "newer NVIDIA driver"),
            ("GTX 1060, driver 582", 6.1, (13, 0), new, "does not support"),
            ("GTX 1060, driver 582", 6.1, (13, 0), "CUDA 12.4", None),
            ("RTX 5090, driver 582", 12.0, (13, 0), "CUDA 12.4", "does not support"),
            ("RTX 4090, driver 566", 8.9, (12, 7), new, "newer NVIDIA driver"),
        ):
            with (
                self.subTest(f"{card}: {backend}"),
                patch(
                    "ruinedfooocus.packaging.cuda_selection.nvidia_devices",
                    return_value=((capability,), driver),
                ),
            ):
                if message is None:
                    llama_installer.validate_cuda_backend(backend)
                else:
                    with self.assertRaisesRegex(RuntimeError, message):
                        llama_installer.validate_cuda_backend(backend)


if __name__ == "__main__":
    unittest.main()
