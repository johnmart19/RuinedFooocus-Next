"""Finished pictures reach RF without an 8-bit PNG in between."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import numpy as np
import torch

from ruinedfooocus.backends.comfy.rf_nodes import RFSaveImage
from ruinedfooocus.features.generation import comfy_templates as templates


class FinishedPixelsTests(unittest.TestCase):
    def saved(self, images, precise):
        folders = ModuleType("folder_paths")
        with tempfile.TemporaryDirectory() as folder:
            folders.get_output_directory = lambda: folder
            folders.get_save_image_path = lambda prefix, out: (out, prefix, 1, "", prefix)
            with patch.dict(sys.modules, {"folder_paths": folders}):
                items = RFSaveImage().save(images, "rf-1", precise)["ui"]["images"]
            return [templates._read_pixels(Path(folder) / item["filename"]) for item in items]

    def test_plain_output_equals_comfyuis_png(self):
        images = torch.rand(2, 8, 6, 3) * 1.2 - 0.1
        for image, pixels in zip(images, self.saved(images, False), strict=True):
            wanted = np.clip(255.0 * image.numpy(), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(pixels, wanted)

    def test_16_bit_and_exr_keep_the_steps_between(self):
        ramp = torch.linspace(0, 1, 4096).reshape(1, 64, 64, 1).expand(1, 64, 64, 3)
        (pixels,) = self.saved(ramp, True)
        self.assertEqual(pixels.dtype, np.float32)
        self.assertEqual(len(np.unique(pixels)), 4096)

    def test_transparency_and_grey_pictures(self):
        self.assertEqual(self.saved(torch.rand(1, 8, 6, 4), False)[0].shape, (8, 6, 4))
        self.assertEqual(self.saved(torch.rand(1, 8, 6, 1), False)[0].shape, (8, 6, 3))

    def test_only_picture_outputs_change(self):
        prompt = {
            "1": {"class_type": "SaveImage", "inputs": {"images": ["9", 0]}},
            "2": {"class_type": "SaveVideo", "inputs": {"video": ["8", 0]}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["7", 0]}},
        }
        graph = templates._finished_pixels(prompt, ["1", "2"], {"output_format": "exr"})
        self.assertEqual(graph["1"]["class_type"], "RFSaveImage")
        self.assertEqual(graph["1"]["inputs"]["images"], ["9", 0])
        self.assertTrue(graph["1"]["inputs"]["precise"])
        self.assertEqual((graph["2"], graph["3"]), (prompt["2"], prompt["3"]))
        self.assertEqual(prompt["1"]["class_type"], "SaveImage")


class ShownFileTests(unittest.TestCase):
    def test_the_page_gets_a_picture_and_a_download_the_exr(self):
        from types import SimpleNamespace

        from ruinedfooocus.features.image_processing import native_image_formats as formats
        from ruinedfooocus.server.routes import media

        with tempfile.TemporaryDirectory() as folder:
            file, copy = Path(folder) / "a.exr", Path(folder) / "copy.png"
            for path in (file, copy):
                path.write_bytes(b"x")
            with (
                patch.object(media, "_resolve_allowed_file", return_value=file),
                patch.object(formats, "display_image", return_value=copy),
                patch("ruinedfooocus.core.cache_contract.configured_cache_root"),
            ):
                for wanted, sent in (("image", copy), ("empty", file), (None, file)):
                    request = SimpleNamespace(headers={"sec-fetch-dest": wanted})
                    answer = media.get_media_file(request, str(file), thumb=False)
                    self.assertEqual(Path(answer.path), sent)


if __name__ == "__main__":
    unittest.main()
