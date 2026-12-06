"""A recipe owns its component roles only where they differ from its family defaults."""

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models.native_component_layout import LAYOUT_FAMILIES, current_layout
from ruinedfooocus.features.models.resource_defaults import load_family_recipe

TARGET = "ruinedfooocus.features.models.native_component_layout.current_native_recipe"


class RecipeComponentLayoutTests(unittest.TestCase):
    def layout(self, recipe, family=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.safetensors"
            path.write_bytes(b"source")
            with patch(TARGET, return_value=recipe):
                return current_layout(path, NS(), family=family)

    @staticmethod
    def sigma():
        """PixArt Sigma was trained on the SDXL VAE, not the SD 1.x VAE Alpha uses."""
        recipe = load_family_recipe("native-extended-pixartsigma-xl-2-1024-ms")
        recipe["applicability"]["component_contract"]["vae_role"] = "vae_sdxl"
        return recipe

    def test_pixart_sigma_decodes_with_the_sdxl_vae(self):
        layout = self.layout(self.sigma())
        self.assertEqual((layout.family, layout.vae_role), ("PixArt", "vae_sdxl"))
        self.assertEqual(layout.clip_roles, ("clip_t5",))
        self.assertEqual(layout.recipe_id, "native-extended-pixartsigma-xl-2-1024-ms")

    def test_family_default_roles_need_no_layout(self):
        alpha = load_family_recipe("native-extended-pixartalpha-xl-2-1024-ms")
        self.assertEqual(alpha["applicability"]["component_contract"]["vae_role"], "vae_pixart")
        self.assertIsNone(self.layout(alpha))
        self.assertIsNone(self.layout(load_family_recipe("native-qwenimage-base")))

    def test_other_families_and_mismatched_requests_are_never_rerouted(self):
        sigma = self.sigma()
        self.assertIsNone(self.layout(sigma, family="QwenImage"))
        other = dict(sigma, family="SDXL")
        self.assertNotIn("SDXL", LAYOUT_FAMILIES)
        self.assertIsNone(self.layout(other))
        self.assertIsNone(self.layout({}))

    def test_layered_keeps_its_rgba_codec(self):
        layout = self.layout(load_family_recipe("native-qwenimage-layered"), family="QwenImage")
        self.assertEqual(layout.vae_role, "vae_qwen_image_layered")


if __name__ == "__main__":
    unittest.main()
