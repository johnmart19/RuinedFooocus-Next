"""A recipe owns its component roles only where they differ from its family defaults."""

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models.native_component_layout import current_layout
from ruinedfooocus.features.models.resource_defaults import load_family_recipe

TARGET = "ruinedfooocus.features.models.native_component_layout.current_native_recipe"


class RecipeComponentLayoutTests(unittest.TestCase):
    def layout(self, recipe, family=None):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.safetensors"
            path.write_bytes(b"source")
            with patch(TARGET, return_value=recipe):
                return current_layout(path, NS(), family=family)

    def test_family_default_roles_need_no_layout(self):
        self.assertIsNone(self.layout(load_family_recipe("native-qwenimage-base")))
        self.assertIsNone(self.layout({}))

    def test_layered_keeps_its_rgba_codec(self):
        layout = self.layout(load_family_recipe("native-qwenimage-layered"), family="QwenImage")
        self.assertEqual(layout.vae_role, "vae_qwen_image_layered")


if __name__ == "__main__":
    unittest.main()
