"""Image guidance shows LCM noise and VAE decoding only where they can act."""

from pathlib import Path
import unittest

from ruinedfooocus.features.image_editing.image_guidance import capabilities

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.joinpath("ruinedfooocus", "features", "image_editing", "ui_guidance.py").read_text(
    encoding="utf-8"
)


class ModelScopedGuidanceTests(unittest.TestCase):
    def test_pixel_space_models_have_no_vae_decoding(self):
        # These decode through a pass-through stand-in, not a VAE.
        for family in ("HiDreamO1", "ChromaRadiance", "PixelDiTT2I", "PiD", "ZImagePixelSpace"):
            self.assertFalse(capabilities(family)["vae_decoding"], family)
        for family in ("SDXL", "Anima", "Ideogram46", "Flux2", "QwenImage"):
            self.assertTrue(capabilities(family)["vae_decoding"], family)
        # The panel, its preset-branch update and its fields all follow it.
        self.assertIn('visible=initial[3] and capabilities(family)["vae_decoding"]', SOURCE)
        self.assertIn('available["cfg_norm"] and available["vae_decoding"]', SOURCE)
        self.assertIn('if key in ("vae_tiled", "vae_tile_size", "vae_overlap")', SOURCE)

    def test_lcm_noise_follows_the_selected_sampler(self):
        # Only the LCM sampler reads these settings.
        self.assertIn('getattr(sampler, "value", None) == "lcm"', SOURCE)
        self.assertIn("triggers=[base_model.change, sampler.change]", SOURCE)
        self.assertIn('and chosen == "lcm"', SOURCE)
        # The model-change events leave the panel to that event.
        self.assertEqual(SOURCE.count("LCM noise follows the sampler in its own event."), 2)


if __name__ == "__main__":
    unittest.main()
