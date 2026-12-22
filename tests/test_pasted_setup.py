"""Generation parameters pasted as text, and custom sizes saved for a model family."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.features.gallery.actions import pasted_setup
from ruinedfooocus.features.models.resolutions import ResolutionSettings

TEXT = """1girl, solo, red raincoat
Negative prompt: bad hands, blurry
Steps: 28, Sampler: Euler a, CFG scale: 5.5, Seed: 42, Size: 832x1216, Model: {model}, Clip skip: 2"""


class Models:
    def __init__(self, root):
        self.root = root

    def get_names(self, kind):
        return ["novaAnime.safetensors"] if kind == "checkpoints" else []

    def get_file(self, kind, name):
        return self.root / name


class PastedSetupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.models = Models(Path(folder.name))
        (self.models.root / "novaAnime.safetensors").write_bytes(b"x")

    def test_an_installed_model_gets_its_whole_setup(self):
        setup, missing = pasted_setup(TEXT.format(model="novaAnime"), self.models)
        self.assertIsNone(missing)
        self.assertEqual(setup["base_model_name"], "novaAnime.safetensors")
        self.assertEqual(setup["prompt"], "1girl, solo, red raincoat")
        self.assertEqual(setup["negative"], "bad hands, blurry")
        self.assertEqual((setup["width"], setup["height"], setup["seed"]), (832, 1216, 42))
        self.assertEqual((setup["steps"], setup["cfg"], setup["clip_skip"]), (28, 5.5, 2))

    def test_a_missing_model_is_named_and_its_sampling_left_out(self):
        setup, missing = pasted_setup(TEXT.format(model="someOther"), self.models)
        self.assertEqual(missing, "someOther")
        self.assertEqual(setup["seed"], 42)
        for key in ("steps", "cfg", "sampler_name", "scheduler", "base_model_name"):
            self.assertNotIn(key, setup)

    def test_other_text_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Steps:"):
            pasted_setup("a red fox in the snow", self.models)


class SavedSizeTests(unittest.TestCase):
    def test_a_size_is_kept_for_its_family_and_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "image_sizes.json"
            with patch.object(ResolutionSettings, "_custom_file", lambda self: file):
                sizes = ResolutionSettings()
                entry = sizes.save_custom("Phone", 720, 1280, "SDXL")
                self.assertEqual(entry, "720x1280 (Phone · SDXL)")
                self.assertIn(entry, ResolutionSettings().choices_for_model("SDXL"))
                self.assertEqual(sizes.saved_sizes(), [entry])
                with self.assertRaisesRegex(ValueError, "you saved"):
                    sizes.remove_custom("1024x1024 (1:1)")
                sizes.remove_custom(entry)
                self.assertEqual(sizes.saved_sizes(), [])
                self.assertNotIn(entry, sizes.choices_for_model("SDXL"))
                with self.assertRaises(ValueError):
                    sizes.save_custom("  ", 720, 1280, "SDXL")


if __name__ == "__main__":
    unittest.main()
