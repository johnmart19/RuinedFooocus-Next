"""An upscaler the user added is offered by Hires Fix before its first run."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from ruinedfooocus.features.generation import automatic_upscale


def compact_x4(path):
    """A tiny Real-ESRGAN compact (SRVGG) state dict: spandrel reads it as 4x RGB."""
    tensors, features = {}, 8
    tensors["body.0.weight"] = torch.zeros(features, 3, 3, 3)
    tensors["body.0.bias"] = torch.zeros(features)
    tensors["body.1.weight"] = torch.zeros(features)
    for index in range(2):
        tensors[f"body.{2 + 2 * index}.weight"] = torch.zeros(features, features, 3, 3)
        tensors[f"body.{2 + 2 * index}.bias"] = torch.zeros(features)
        tensors[f"body.{3 + 2 * index}.weight"] = torch.zeros(features)
    tensors["body.6.weight"] = torch.zeros(3 * 16, features, 3, 3)
    tensors["body.6.bias"] = torch.zeros(3 * 16)
    save_file(tensors, str(path))
    return path


class UnrunUpscalerTests(unittest.TestCase):
    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.folder = root / "upscale_models"
        self.folder.mkdir()
        self.manager = SimpleNamespace(
            get_model_folders=lambda kind: [self.folder],
            upscaler_filenames=["my_4x.safetensors"],
        )
        cache = patch(
            "ruinedfooocus.core.cache_contract.configured_cache_root",
            return_value=root / "cache",
        )
        cache.start()
        self.addCleanup(cache.stop)
        registry = patch.object(automatic_upscale, "registered_upscalers", return_value={})
        registry.start()
        self.addCleanup(registry.stop)

    def test_a_safetensors_upscaler_is_read_once_and_remembered(self):
        compact_x4(self.folder / "my_4x.safetensors")
        first = automatic_upscale.native_metadata("my_4x.safetensors", self.manager)
        self.assertEqual((first["native_scale"], first["input_channels"]), (4, 3))
        with patch.object(automatic_upscale, "_inspect_safetensors") as inspect:
            again = automatic_upscale.native_metadata("my_4x.safetensors", self.manager)
        inspect.assert_not_called()  # From the cache now.
        self.assertEqual(again["native_scale"], 4)

    def test_a_file_that_is_not_an_upscaler_is_not_offered(self):
        save_file({"x": torch.zeros(2, 2)}, str(self.folder / "my_4x.safetensors"))
        self.assertIsNone(automatic_upscale.native_metadata("my_4x.safetensors", self.manager))

    def test_a_file_that_is_not_an_upscaler_is_read_once(self):
        # Every list of upscalers read all its weights again.
        save_file({"x": torch.zeros(2, 3)}, str(self.folder / "my_4x.safetensors"))
        with patch("spandrel.ModelLoader") as loader:
            loader.return_value.load_from_state_dict.side_effect = ValueError("unknown")
            for _ in range(3):
                self.assertNotIn("my_4x.safetensors", automatic_upscale.choices())
                automatic_upscale.native_metadata("my_4x.safetensors", self.manager)
        self.assertEqual(loader.call_count, 1)

    def test_a_pickled_upscaler_waits_for_its_first_run(self):
        (self.folder / "old.pth").write_bytes(b"not read")
        with patch.object(automatic_upscale, "_inspect_safetensors") as inspect:
            self.assertIsNone(automatic_upscale.native_metadata("old.pth", self.manager))
        inspect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
