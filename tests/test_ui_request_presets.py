"""Preset images that cannot be applied give a clear message or change nothing."""

from pathlib import Path
import tempfile
import unittest

from PIL import Image
from PIL.PngImagePlugin import PngInfo

from ruinedfooocus.features.generation.ui_request import build_ui_request


class PresetImageTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def request(self, preset):
        values = {"prompt": "a fox", "image_number": 1, "preset_selection": str(preset)}
        return values, build_ui_request(values, models=None, settings={})

    def test_missing_or_non_image_presets_explain_the_preset_not_the_model(self):
        text = self.root / "notes.md"
        text.write_text("# not an image", encoding="utf-8")
        for preset in (self.root / "missing.png", text):
            with self.subTest(preset=preset.name):
                with self.assertRaisesRegex(
                    ValueError, "preset image is missing or is not an image"
                ):
                    self.request(preset)

    def test_images_without_ruinedfooocus_settings_leave_the_request_unchanged(self):
        plain = self.root / "plain.png"
        Image.new("RGB", (4, 4)).save(plain)
        broken = self.root / "broken.png"
        info = PngInfo()
        info.add_text("parameters", "Steps: 20, Sampler: Euler")  # Another app's text.
        Image.new("RGB", (4, 4)).save(broken, pnginfo=info)
        for preset in (plain, broken):
            with self.subTest(preset=preset.name):
                values, data = self.request(preset)
                self.assertEqual(data["prompt"], values["prompt"])
                self.assertEqual(data["preset_selection"], str(preset))


if __name__ == "__main__":
    unittest.main()
