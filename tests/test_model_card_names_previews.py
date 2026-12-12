"""Model cards show readable names and, for gated publishers, the official template preview."""

from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.features.models import catalogue_previews
from ruinedfooocus.features.models.selection import model_label

ROOT = Path(__file__).resolve().parents[1]
CODE_NAMES = re.compile(
    r"Flux2Klein|HiDreamO1|QwenImage|ZImage|MOSSImage|SDXLRefiner|HunyuanDiT1|"
    r"HunyuanImage21|CosmosPredict2|PixelDiTT2I|ChromaRadiance|ErnieImage|LongCatImage|"
    r"NewBieImage|Kandinsky5Image|JoyImage|MageFlow|Ideogram4 |Flux\.1 [SD] |Fibo2|"
    r"Krea2|LotusD|RT_DETR|\b\d+b-int8"
)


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
        self.assertEqual(model_label("anima-base-v1.0.safetensors", anima), "Anima Base")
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
        self.assertIn("template = template_preview(family, cache_root, name)", browser)
        self.assertIn('preview_payload(row["name"], row.get("family"))', browser)
        catalogue = ROOT.joinpath(
            "ruinedfooocus", "features", "models", "ui_acquisition.py"
        ).read_text(encoding="utf-8")
        self.assertIn('if row["category_label"] == "Image models"', catalogue)


if __name__ == "__main__":
    unittest.main()


class CatalogueLabelTests(unittest.TestCase):
    def test_image_models_have_readable_catalogue_names(self):

        from ruinedfooocus.features.models.model_registry import load_registry

        labels = {
            entry["catalogue_key"]: entry.get("label") or ""
            for entry in load_registry().entries()
            if entry["role"] == "image_diffusion_checkpoint"
        }
        self.assertGreaterEqual(len(labels), 80)
        for key, label in labels.items():
            with self.subTest(key=key):
                # No file names, snake_case or the internal family codes they replaced.
                self.assertNotRegex(label, r"\.(safetensors|gguf|ckpt|pt|pth|bin)$")
                self.assertNotIn("_", label)
                self.assertIsNone(CODE_NAMES.search(label), label)
        self.assertEqual(
            labels["diffusion_models/flux-2-klein-4b-fp8.safetensors"], "FLUX.2 Klein 4B"
        )

    def test_no_catalogue_entry_is_named_by_its_file(self):
        from ruinedfooocus.features.models.model_registry import load_registry

        for entry in load_registry().entries():
            label = entry.get("label") or ""
            with self.subTest(key=entry["catalogue_key"]):
                self.assertTrue(label.strip())
                self.assertNotRegex(label, r"(?i)\.(safetensors|gguf|ckpt|pt|pth|bin|onnx)$")
                self.assertNotIn("_", label)
                self.assertIsNone(CODE_NAMES.search(label), label)

    def test_reviewed_label_revisions_keep_the_original_baseline_provable(self):
        import json

        from tools.split_model_registry import restore_artifact_labels, verify

        destination = ROOT / "ruinedfooocus" / "resources" / "model_metadata"
        report = verify(destination)
        self.assertIn("migration_baseline", report)
        baseline = json.loads((destination / "index.json").read_text(encoding="utf-8"))[
            "migration_baseline"
        ]
        revisions = baseline["artifact_label_revisions"]
        self.assertTrue(revisions)
        artifacts = {name: {"label": "new"} for name in revisions}
        restored = restore_artifact_labels(artifacts, baseline)
        self.assertEqual({name: row["label"] for name, row in restored.items()}, revisions)
        identity = next(iter(revisions))
        for invalid in ({"unknown:artifact": "x"}, {identity: ""}):
            with self.assertRaisesRegex(ValueError, "label revision"):
                restore_artifact_labels(artifacts, dict(baseline, artifact_label_revisions=invalid))


class PublisherPreviewFetchTests(unittest.TestCase):
    """Why previews were missing online, and what is now fetched instead."""

    SHA = "a" * 40

    def test_renamed_repository_is_accepted_only_with_its_pinned_commit(self):
        from ruinedfooocus.features.models import model_sources

        renamed = {"id": "Comfy-Org/Flux-1-Schnell", "sha": self.SHA, "siblings": []}
        with patch.object(model_sources.hf_metadata, "metadata", return_value=renamed):
            self.assertIs(
                model_sources.huggingface_manifest("Comfy-Org/flux1-schnell", self.SHA), renamed
            )
            self.assertIsNone(model_sources.huggingface_manifest("Comfy-Org/flux1-schnell"))
            self.assertIsNone(
                model_sources.huggingface_manifest("Comfy-Org/flux1-schnell", "b" * 40)
            )

    def test_oversized_jpeg_artwork_is_decoded_at_reduced_scale(self):
        import io

        from PIL import Image

        from ruinedfooocus.features.models import model_previews

        buffer = io.BytesIO()
        Image.new("RGB", (4200, 4200), "red").save(buffer, format="JPEG")
        with tempfile.TemporaryDirectory() as folder:
            out = model_previews.write_preview(buffer.getvalue(), Path(folder) / "p.jpeg")
            with Image.open(out) as image:
                self.assertLessEqual(max(image.size), 512)
            # Far beyond the limit, or not a JPEG, it is still refused.
            png = io.BytesIO()
            Image.new("RGB", (4200, 4200)).save(png, format="PNG")
            with self.assertRaisesRegex(ValueError, "size limit"):
                model_previews.write_preview(png.getvalue(), Path(folder) / "q.jpeg")

    def test_gated_artwork_counts_as_none_instead_of_a_retry(self):
        import requests

        identity = {
            "repository": "org/model",
            "revision": self.SHA,
            "sha256": "c" * 64,
            "source": "https://huggingface.co/org/model",
        }
        manifest = {
            "id": "org/model",
            "sha": self.SHA,
            "siblings": [{"rfilename": "m.safetensors", "lfs": {"sha256": "c" * 64}}],
        }
        refused = requests.HTTPError(response=type("R", (), {"status_code": 401})())
        failing = requests.HTTPError(response=type("R", (), {"status_code": 500})())
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(
                catalogue_previews.model_sources, "huggingface_manifest", return_value=manifest
            ),
            patch.object(
                catalogue_previews.model_sources,
                "extract_hf_artwork_urls",
                return_value=["https://huggingface.co/gated/repo/resolve/x/a.png"],
            ),
        ):
            target = Path(folder) / "p.jpeg"
            with patch.object(catalogue_previews, "_read", side_effect=refused):
                self.assertIsNone(catalogue_previews.fetch_registered_preview(identity, target))
            with (
                patch.object(catalogue_previews, "_read", side_effect=failing),
                self.assertRaises(requests.HTTPError),
            ):
                catalogue_previews.fetch_registered_preview(identity, target)

    def test_official_template_that_loads_the_exact_file_supplies_a_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            found = catalogue_previews.template_preview(
                None, folder, "diffusion_models/qwen_image_fp8_e4m3fn.safetensors"
            )
            self.assertEqual(Path(found).name, "template-image_qwen_image.jpeg")
            self.assertIsNone(
                catalogue_previews.template_preview(None, folder, "unknown.safetensors")
            )
