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

    def test_native_sampling_options_replay_only_with_the_model_that_wrote_them(self):
        import json

        from ruinedfooocus.features.generation.ui_request import NATIVE_SAMPLING_REPLAY

        saved = {
            "software": "RuinedFooocus",
            "base_model_name": "ideogram_4.6_int8_convrot.safetensors",
            "steps": 12,
            "cfg": 1,
            "sampler_name": "euler",
            "scheduler": "Ideogram4Scheduler",
            "clip_skip": 1,
            "ideogram_magic_prompt": True,
            "ideogram_snapback_enabled": False,
            "ideogram_snapback_threshold": 20,
            "native_schedule_mu": 1.5,
        }
        preset = self.root / "ideogram.png"
        info = PngInfo()
        info.add_text("parameters", json.dumps(saved))
        Image.new("RGB", (4, 4)).save(preset, pnginfo=info)
        current = {
            "prompt": "a fox",
            "image_number": 1,
            "preset_selection": str(preset),
            "ideogram_magic_prompt": False,
            "ideogram_snapback_enabled": True,
        }
        for model, restored in (
            ("ideogram_4.6_int8_convrot.safetensors", True),
            ("sd_xl_base_1.0_0.9vae.safetensors", False),
        ):
            with self.subTest(model=model):
                data = build_ui_request(
                    dict(current, base_model_name=model),
                    models=None,
                    settings={},
                    preset_mode=0b010,  # Sampling only: the current model stays.
                    family_for=lambda name: "Ideogram46",
                )
                self.assertEqual(data["steps"], 12)
                for key in NATIVE_SAMPLING_REPLAY:
                    if key in saved:
                        expected = saved[key] if restored else current.get(key)
                        self.assertEqual(data.get(key), expected, key)
                self.assertEqual(data.get("ideogram_snapback_blur"), None)


if __name__ == "__main__":
    unittest.main()
