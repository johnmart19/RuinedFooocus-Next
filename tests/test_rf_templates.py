"""RF's own ComfyUI templates for model classes ComfyUI ships no template for."""

import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.comfy import template_classes as tc
from ruinedfooocus.backends.comfy import workflow_templates as wt
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

ROOT = wt.rf_templates_root()
HF_FILE = re.compile(r"^https://huggingface\.co/[\w.-]+/[\w.-]+/resolve/main/\S+\.safetensors$")
# The ComfyUI class each RF template serves.
EXPECTED = {
    "rf_image_stable_cascade_t2i": "Stable_Cascade_C",
    "rf_image_auraflow_t2i": "AuraFlow",
    "rf_image_hunyuan_dit_t2i": "HunyuanDiT",
    "rf_image_hunyuan_image_2_1_t2i": "HunyuanImage21",
    "rf_image_pixart_sigma_t2i": "PixArtSigma",
    "rf_image_pixart_alpha_t2i": "PixArtAlpha",
    "rf_image_cosmos_predict2_t2i": "CosmosT2IPredict2",
    "rf_video_cosmos_predict2_i2v": "CosmosI2VPredict2",
    "rf_video_mochi_t2v": "GenmoMochi",
    "rf_video_svd_i2v": "SVD_img2vid",
    "rf_3d_hunyuan3d_v2_mini": "Hunyuan3Dv2mini",
    "rf_3d_sdforcer_image_to_model": "Trellis2",
    "rf_audio_yue2_ftw_text2music": "YuE2",
}


def index_entries():
    return {
        entry["name"]: (group["title"], entry)
        for group in json.loads((ROOT / "index.json").read_text(encoding="utf-8"))
        for entry in group["templates"]
    }


def bundled_rows():
    return json.loads(tc.bundled_path().read_text(encoding="utf-8"))["templates"]


class RFTemplateDataTests(unittest.TestCase):
    def test_every_indexed_template_has_its_workflow_and_downloadable_files(self):
        entries = index_entries()
        self.assertEqual(set(entries), set(EXPECTED))
        on_disk = {path.stem for path in ROOT.glob("*.json")} - {"index"}
        self.assertEqual(on_disk, set(entries))
        for name, (group, entry) in entries.items():
            with self.subTest(name):
                self.assertTrue(name.startswith(wt.RF_PREFIX))
                self.assertIn(group, ("Image", "Video", "3D & Textures", "Music & SFX"))
                self.assertGreater(entry["size"], 0)
                document = json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))
                files = catalogue._model_files(document)
                self.assertTrue(files)
                for item in files:
                    self.assertRegex(item["url"], HF_FILE)
                    self.assertEqual(Path(item["name"]).name, item["name"])
                # The main model loader carries the file the class map reads.
                self.assertIsNotNone(tc.model_file(document))

    def test_bundled_class_map_maps_each_rf_template_to_what_no_official_one_runs(self):
        rows = bundled_rows()
        official = [row for name, row in rows.items() if not name.startswith("rf_")]
        classes, files = ({row.get(key) for row in official} for key in ("class", "file"))
        for name, native_class in EXPECTED.items():
            with self.subTest(name):
                self.assertEqual(rows[name]["class"], native_class)
                # A class of its own, or a model file of its own (SDForcer is a Trellis2).
                self.assertTrue(native_class not in classes or rows[name]["file"] not in files)

    def test_an_own_template_joins_the_official_ones_only_with_another_file(self):
        rows = {
            "official": {"class": "Mesh", "file": "a.safetensors"},
            "rf_same": {"class": "Mesh", "file": "a.safetensors"},
            "rf_other": {"class": "Mesh", "file": "b.safetensors"},
            "rf_alone": {"class": "Else", "file": "c.safetensors"},
        }
        with patch.object(tc, "load", return_value=rows), patch.object(tc, "ensure_current"):
            self.assertEqual(tc.templates_for("Mesh"), ["official", "rf_other"])
            self.assertEqual(tc.templates_for("Else"), ["rf_alone"])

    def test_rf_templates_are_found_beside_the_official_ones(self):
        self.assertEqual(wt.template_file("rf_video_mochi_t2v"), ROOT / "rf_video_mochi_t2v.json")
        self.assertIsNone(wt.template_file("rf_no_such_template"))
        index = ct.template_index()
        self.assertTrue(index["rf_image_stable_cascade_t2i"]["rf"])
        self.assertEqual(index["rf_video_svd_i2v"]["category"], "Video")
        self.assertTrue(ct.text_to_image("rf_image_auraflow_t2i"))
        self.assertFalse(ct.text_to_image("rf_video_svd_i2v"))  # takes an input image

    def test_required_files_and_media_follow_the_rf_template(self):
        files = catalogue.required_files("rf_image_stable_cascade_t2i")
        self.assertEqual(
            [item["name"] for item in files],
            ["stable_cascade_stage_b.safetensors", "stable_cascade_stage_c.safetensors"],
        )
        self.assertEqual(files[0]["repository"], "stabilityai/stable-cascade")
        self.assertEqual(files[0]["folder"], "checkpoints")
        self.assertEqual(catalogue.template_media("rf_video_mochi_t2v"), "video")
        self.assertEqual(catalogue.template_media("rf_3d_hunyuan3d_v2_mini"), "3d")


class RFTemplateLookupTests(unittest.TestCase):
    def test_an_official_template_replaces_rf_templates_of_the_same_class(self):
        rows = {
            "rf_image_pixart_sigma_t2i": {"class": "PixArtSigma"},
            "rf_image_auraflow_t2i": {"class": "AuraFlow"},
            "image_auraflow_official": {"class": "AuraFlow"},
        }
        with patch.object(tc, "load", return_value=rows), patch.object(tc, "ensure_current"):
            self.assertEqual(tc.templates_for("PixArtSigma"), ["rf_image_pixart_sigma_t2i"])
            self.assertEqual(tc.templates_for("AuraFlow"), ["image_auraflow_official"])

    def test_an_official_template_wins_a_name_and_rf_files_need_the_prefix(self):
        with tempfile.TemporaryDirectory() as folder:
            official, own = Path(folder, "official"), Path(folder, "own")
            official.mkdir()
            own.mkdir()
            for root in (official, own):
                (root / "rf_shared.json").write_text("{}", encoding="utf-8")
            (own / "plain.json").write_text("{}", encoding="utf-8")
            with (
                patch.object(wt, "templates_root", return_value=official),
                patch.object(wt, "rf_templates_root", return_value=own),
            ):
                self.assertEqual(wt.template_file("rf_shared"), official / "rf_shared.json")
                # Only rf_ ids come from RF's folder: it never stands in for ComfyUI's.
                self.assertIsNone(wt.template_file("plain"))

    def test_class_map_rows_include_rf_templates_unless_an_official_id_exists(self):
        calls = []

        def fake_generate(root, **options):
            calls.append(root)
            if root == "official":
                return {"image_a": {"class": "A", "file": "a.safetensors"}}
            return {
                "rf_b": {"class": "B", "file": "b.safetensors"},
                "image_a": {"class": "X", "file": "x.safetensors"},
            }

        with (
            patch.object(tc, "generate", side_effect=fake_generate),
            patch.object(wt, "rf_templates_root", return_value="own"),
        ):
            rows = tc.generate_all("official")
        self.assertEqual(calls, ["official", "own"])
        self.assertEqual(
            rows,
            {
                "image_a": {"class": "A", "file": "a.safetensors"},
                "rf_b": {"class": "B", "file": "b.safetensors"},
            },
        )

    def test_catalogue_lists_an_rf_template_only_while_its_class_has_no_official_one(self):
        rows = {
            "rf_image_auraflow_t2i": {"class": "AuraFlow"},
            "image_auraflow_official": {"class": "AuraFlow"},
            "rf_video_mochi_t2v": {"class": "GenmoMochi"},
        }
        with patch.object(tc, "load", return_value=rows), patch.object(tc, "ensure_current"):
            self.assertFalse(catalogue._own_template_used("rf_image_auraflow_t2i"))
            self.assertTrue(catalogue._own_template_used("rf_video_mochi_t2v"))
            self.assertFalse(catalogue._own_template_used("image_auraflow_official"))


class RFTemplateAdmissionTests(unittest.TestCase):
    def test_a_class_with_an_rf_template_is_admitted_and_one_without_is_refused(self):
        from ruinedfooocus.features.models import image_scope

        classes = ({"PixArtSigma", "SD15", "ZImagePixelSpace"}, {"PixArtSigma", "SDXL"})
        with patch.object(image_scope, "_comfy_classes", return_value=classes):
            self.assertFalse(image_scope.without_template("PixArtSigma"))
            image_scope.require_image_family("PixArtSigma")
            self.assertTrue(image_scope.without_template("ZImagePixelSpace"))
            with self.assertRaisesRegex(ValueError, "has no ComfyUI template"):
                image_scope.require_image_family("ZImagePixelSpace")
            # RF's own labels for families ComfyUI does not name stay refused.
            self.assertTrue(image_scope.without_template("StableCascade_C"))
        with patch.object(image_scope, "_comfy_classes", return_value=None):
            # Before ComfyUI loads, only the fixed list answers.
            self.assertTrue(image_scope.without_template("PixArtSigma"))
            self.assertFalse(image_scope.without_template("SDXL"))


class SavedValueTests(unittest.TestCase):
    def test_both_copies_of_a_value_agree(self):
        """ComfyUI saves a node's values as a list and by name, and reads the names: a value
        changed only in the list had no effect."""

        def nodes(document):
            yield from document.get("nodes") or []
            for graph in (document.get("definitions") or {}).get("subgraphs") or []:
                yield from graph["nodes"]

        for path in ROOT.glob("rf_*.json"):
            for node in nodes(json.loads(path.read_text(encoding="utf-8"))):
                named, listed = node.get("widgets_values_named"), node.get("widgets_values")
                if named and isinstance(listed, list) and node["type"] != "MarkdownNote":
                    for name, value in named.items():
                        self.assertIn(value, listed, f"{path.stem}: {node['type']} {name}")


if __name__ == "__main__":
    unittest.main()
