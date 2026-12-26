"""Each 3D model says in plain words what it gives, on the 3D page and where it is offered."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct

LANGUAGES = Path(__file__).parents[1] / "ruinedfooocus/resources/translations"


class MeshAboutTests(unittest.TestCase):
    def about(self, *nodes, views=False, kind="3d"):
        prompt = {str(key): {"class_type": name, "inputs": {}} for key, name in enumerate(nodes)}
        with (
            patch.object(ct, "workflow", return_value=SimpleNamespace(prompt=prompt)),
            patch.object(ct, "template_kind", return_value=kind),
            patch.object(ct, "_shape", return_value={"views": views}),
        ):
            return ct.mesh_about("some workflow")

    def test_what_each_kind_gives(self):
        painted = ("Pixal3DConditioning", "ImageCropToMask", "BakeTextureFromVoxel")
        self.assertEqual(self.about(*painted, "Trellis2TextureGuide"), [ct.GIVES_FACE])
        self.assertEqual(self.about(*painted), [ct.GIVES_PAINTED])
        self.assertEqual(self.about(*painted, views=True), [ct.GIVES_PAINTED, ct.NEEDS_VIEWS])
        self.assertEqual(self.about("VAEDecodeHunyuan3D"), [ct.GIVES_SHAPE])
        self.assertEqual(self.about("VAEDecodeTripoSplat"), [ct.GIVES_DOTS])
        self.assertEqual(self.about("KSampler"), [])  # Better nothing than a wrong promise.
        self.assertEqual(self.about(*painted, kind="image"), [])
        self.assertEqual(ct.mesh_about("no such workflow"), [])

    def test_every_language_has_these_sentences(self):
        words = [ct.GIVES_FACE, ct.GIVES_PAINTED, ct.GIVES_SHAPE, ct.GIVES_DOTS, ct.NEEDS_VIEWS]
        words += ct.MESH_QUALITY_OPTION["choice_labels"].values()
        for path in LANGUAGES.glob("*.json"):
            if path.stem in ("en", "manifest", "legacy-keys"):
                continue
            entries = json.loads(path.read_text(encoding="utf-8"))
            for text in words:
                self.assertNotEqual(entries[text], text, path.stem)


if __name__ == "__main__":
    unittest.main()
