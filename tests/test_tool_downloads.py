"""The Editor's image tools offer the catalogue models they could use, with sizes."""

import tempfile
import unittest
from pathlib import Path

from ruinedfooocus.features.image_processing import tool_downloads

GB = 1024**3


class _Manager:
    def __init__(self, root):
        self.root = Path(root)

    def get_model_folders(self, folder):
        return [self.root / folder]


CATALOGUE = {
    "diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors": {
        "url": "https://example/rt_detr.safetensors",
        "path": "path_diffusion_models",
        "filename": "rt_detr_v4-x-hgnet_fp16.safetensors",
        "size": GB // 8,
    },
    "diffusion_models/seedvr2_7b_int8_convrot.safetensors": {
        "url": "https://example/seedvr2_7b.safetensors",
        "path": "path_diffusion_models",
        "filename": "seedvr2_7b_int8_convrot.safetensors",
        "size": 8 * GB,
    },
    "diffusion_models/seedvr2_3b_int8_convrot.safetensors": {
        "url": "https://example/seedvr2_3b.safetensors",
        "path": "path_diffusion_models",
        "filename": "seedvr2_3b_int8_convrot.safetensors",
        "size": 3 * GB,
    },
    "geometry_estimation/depth_anything_3_small.safetensors": {
        "url": "https://example/da3_small.safetensors",
        "path": "path_geometry_estimation",
        "filename": "depth_anything_3_small.safetensors",
    },
}


class ToolDownloadTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.manager = _Manager(self.folder.name)

    def _list(self):
        return tool_downloads.tool_downloads(self.manager, self.folder.name, CATALOGUE, fetch=False)

    def test_each_tool_lists_its_models_smallest_first_with_vram(self):
        found = self._list()
        seedvr2 = found["restore-seedvr2"]
        self.assertEqual(
            [row["filename"] for row in seedvr2],
            ["seedvr2_3b_int8_convrot.safetensors", "seedvr2_7b_int8_convrot.safetensors"],
        )
        # Weights plus the tool's working memory.
        self.assertEqual(seedvr2[0]["vram_bytes"], 3 * GB + 4 * GB)
        self.assertEqual(found["detect"][0]["bytes"], GB // 8)

    def test_an_installed_model_is_not_offered_again(self):
        folder = Path(self.folder.name) / "diffusion_models"
        folder.mkdir()
        (folder / "rt_detr_v4-x-hgnet_fp16.safetensors").write_bytes(b"x")
        self.assertEqual(self._list()["detect"], [])

    def test_an_unknown_size_is_offered_without_numbers(self):
        row = self._list()["depth-map"][0]
        self.assertIsNone(row["bytes"])
        self.assertIsNone(row["vram_bytes"])

    def test_a_looked_up_size_is_used(self):
        cache = Path(self.folder.name) / "tool-file-sizes.json"
        cache.write_text('{"https://example/da3_small.safetensors": 1000}', encoding="utf-8")
        self.assertEqual(self._list()["depth-map"][0]["bytes"], 1000)


if __name__ == "__main__":
    unittest.main()


class NewCatalogueEntryTests(unittest.TestCase):
    """The refiner and reference adapters are offered from the bundled catalogue."""

    def test_refiner_and_adapters_are_offered_with_sizes(self):
        from ruinedfooocus.core.model_catalogue import load_catalogue

        entries, _ = load_catalogue()
        with tempfile.TemporaryDirectory() as folder:
            found = tool_downloads.tool_downloads(_Manager(folder), folder, entries, fetch=False)
        expected = {
            "refiner": "sd_xl_refiner_1.0_0.9vae.safetensors",
            "reference-redux": "flux1-redux-dev.safetensors",
            "reference-redux-vision": "sigclip_vision_patch14_384.safetensors",
            "reference-photomaker": "photomaker-v1.bin",
        }
        for tool, filename in expected.items():
            rows = found[tool]
            self.assertEqual([row["filename"] for row in rows], [filename], tool)
            self.assertGreater(rows[0]["bytes"], 0)
            entry = entries[rows[0]["key"]]
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(entry["url"], r"/resolve/[0-9a-f]{40}/")


class RagDownloadTests(unittest.TestCase):
    def test_each_encoder_reports_its_manifest_size(self):
        from ruinedfooocus.features.chat.rag_preparation import model_downloads, model_specs

        found = model_downloads()
        for spec in model_specs():
            self.assertEqual(found[spec.model_id]["bytes"], sum(s for _, s, _ in spec.files))
            self.assertIn(found[spec.model_id]["installed"], (True, False))


class ControlNetFamilyTests(unittest.TestCase):
    """Each catalogue ControlNet names the model family it controls and its recipe."""

    def test_controlnets_carry_family_and_recipe(self):
        from ruinedfooocus.core.model_catalogue import load_catalogue

        entries, _ = load_catalogue()
        with tempfile.TemporaryDirectory() as folder:
            rows = tool_downloads.tool_downloads(_Manager(folder), folder, entries, fetch=False)[
                "controlnet"
            ]
        by_family = {}
        for row in rows:
            for family in row["families"]:
                by_family.setdefault(family, set()).add(row["recipe"])
        self.assertIn("union", by_family["SDXL"])
        self.assertEqual(by_family["Flux"], {"union", "ordinary"})
        self.assertEqual(by_family["QwenImage"], {"alimama-inpaint", "ordinary"})
