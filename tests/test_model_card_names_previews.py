"""Model cards show readable names and, for gated publishers, the official template preview."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models import catalogue_previews
from ruinedfooocus.features.models.selection import model_label

ROOT = Path(__file__).resolve().parents[1]


class CardNameTests(unittest.TestCase):
    def test_catalogue_label_replaces_the_repository_id(self):
        verified = {
            "hf_repo_id": "ideogram-ai/Ideogram-4.6-dev-Comfy",
            "_rf_verified_native_source": {
                "artifact": "existing:diffusion_models/ideogram_4.6_int8_convrot.safetensors"
            },
        }
        self.assertEqual(
            model_label("ideogram_4.6_int8_convrot.safetensors", verified), "Ideogram 4.6"
        )
        anima = {
            "hf_repo_id": "circlestone-labs/Anima",
            "_rf_verified_native_source": {
                "artifact": "existing:diffusion_models/anima-base-v1.0.safetensors"
            },
        }
        self.assertEqual(model_label("anima-base-v1.0.safetensors", anima), "Anima base")
        # Publisher titles still win; unverified files keep the repository fallback.
        civitai = {"model": {"name": "Nova Anime AL"}, "name": "v8.0", **anima}
        self.assertEqual(model_label("nova.safetensors", civitai), "Nova Anime AL v8.0")
        self.assertEqual(model_label("x.safetensors", {"hf_repo_id": "org/Repo"}), "org/Repo")


class TemplatePreviewTests(unittest.TestCase):
    def test_family_recipe_template_thumbnail_is_copied_into_the_served_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            first = catalogue_previews.template_preview("Ideogram46", folder)
            self.assertIsNotNone(first)
            path = Path(first)
            self.assertEqual(path.parent, Path(folder) / "card-previews")
            self.assertEqual(path.name, "template-image_ideogram_4_6_text_to_image.jpeg")
            self.assertTrue(path.is_file())
            # Families without an official template source get none.
            self.assertIsNone(catalogue_previews.template_preview("Anima", folder))
            self.assertIsNone(catalogue_previews.template_preview(None, folder))

    def test_missing_installed_thumbnail_gives_no_preview(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(catalogue_previews, "_template_thumbnail", return_value=None),
        ):
            self.assertIsNone(catalogue_previews.template_preview("Ideogram46", folder))

    def test_browsers_fall_back_to_it_before_the_default_picture(self):
        browser = ROOT.joinpath("ruinedfooocus", "features", "models", "ui_browser.py").read_text(
            encoding="utf-8"
        )
        # The thumbnail lookup answers a missing preview with the default picture.
        self.assertIn('Path(preview).parent.name == "default-previews"', browser)
        self.assertIn("template = template_preview(family, cache_root)", browser)
        self.assertIn('preview_payload(row["name"], row.get("family"))', browser)
        catalogue = ROOT.joinpath(
            "ruinedfooocus", "features", "models", "ui_acquisition.py"
        ).read_text(encoding="utf-8")
        self.assertIn('if row["category_label"] == "Image models"', catalogue)


if __name__ == "__main__":
    unittest.main()
