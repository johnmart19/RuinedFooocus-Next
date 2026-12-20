"""A checkpoint that carries its text encoder or VAE does not download them again."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

from ruinedfooocus.features.generation import comfy_templates


def _safetensors(path, names):
    header = {name: {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]} for name in names}
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0\0")


class BundledComponentTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())

    def test_all_in_one_checkpoint_carries_clip_and_vae(self):
        path = self.root / "checkpoints" / "flux_aio.safetensors"
        _safetensors(
            path,
            ["model.diffusion_model.x", "text_encoders.t5xxl.x", "vae.decoder.x"],
        )
        self.assertEqual(comfy_templates.bundled_categories(path), {"clip", "vae"})

    def test_sdxl_checkpoint_names(self):
        path = self.root / "checkpoints" / "sdxl.safetensors"
        _safetensors(path, ["conditioner.embedders.0.x", "first_stage_model.decoder.x"])
        self.assertEqual(comfy_templates.bundled_categories(path), {"clip", "vae"})

    def test_a_diffusion_model_carries_nothing(self):
        path = self.root / "diffusion_models" / "unet.safetensors"
        _safetensors(path, ["text_encoders.x"])
        self.assertEqual(comfy_templates.bundled_categories(path), set())

    def test_loaders_skipped_for_a_bundled_clip(self):
        self.assertIn("DualCLIPLoader", comfy_templates._component_loader_classes("clip"))
        self.assertIn("VAELoader", comfy_templates._component_loader_classes("vae"))


if __name__ == "__main__":
    unittest.main()
