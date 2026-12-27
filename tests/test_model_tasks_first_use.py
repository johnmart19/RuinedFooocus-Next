"""A model not downloaded yet: what Generate fetches first, its size and memory."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.features.models import model_tasks

GB = 1024**3
ENTRY = {
    "template": "image_demo",
    "files": [
        {"name": "demo.safetensors", "folder": "diffusion_models", "url": "u1"},
        {"name": "te.safetensors", "folder": "clip", "url": "u2"},
        {"name": "vae.safetensors", "folder": "vae", "url": "u3"},
    ],
}
SIZES = {"u1": 4 * GB, "u2": 1 * GB, "u3": GB // 4}


class FirstUseTests(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp())
        self.installed = set()
        patches = [
            patch.object(model_tasks, "_templates", return_value=[ENTRY]),
            patch.object(
                model_tasks.catalogue,
                "installed_file",
                side_effect=lambda item, manager: (
                    self.cache / item["name"] if item["name"] in self.installed else None
                ),
            ),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_lists_missing_files_with_total_and_memory(self):
        resolve = lambda item: {"bytes": SIZES[item["url"]]}  # noqa: E731
        # Unknown sizes stay unknown offline (no lookup)...
        offline = model_tasks.first_use("image_demo", None, self.cache)
        self.assertEqual(len(offline["files"]), 3)
        self.assertIsNone(offline["missing_bytes"])
        # ...and are looked up once online, then cached.
        real_fetch = model_tasks.fetch_sizes
        with patch.object(
            model_tasks,
            "fetch_sizes",
            side_effect=lambda entries, cache: real_fetch(entries, cache, resolve=resolve),
        ):
            online = model_tasks.first_use("image_demo", None, self.cache, fetch=True)
        self.assertEqual(online["missing_bytes"], 4 * GB + GB + GB // 4)
        # Diffusion model + VAE stay loaded while sampling, plus working memory.
        self.assertEqual(online["vram_bytes"], 4 * GB + GB // 4 + model_tasks.WORKING_BYTES)
        cached = model_tasks.first_use("image_demo", None, self.cache)
        self.assertEqual(cached["missing_bytes"], online["missing_bytes"])

    def test_a_small_card_is_offered_the_smaller_files(self):
        from types import SimpleNamespace

        import ruinedfooocus.app.state as shared
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.server.routes import generation

        def small(card, template="image_anima_base_v1"):
            needs = {
                "template": template,
                "files": [],
                "missing_bytes": 5 * GB,
                "vram_bytes": 6 * GB,
            }
            with (
                patch.object(template_classes, "template_for_file", return_value=template),
                patch.object(model_tasks, "first_use", return_value=needs),
                patch.object(model_tasks, "card_bytes", return_value=card),
            ):
                app = SimpleNamespace(
                    path_manager=shared.path_manager, models=SimpleNamespace(offline=True)
                )
                return generation._first_use(app, "a.safetensors").get("small")

        found = small(4 * GB)
        self.assertEqual(found["purpose"], "anime")
        self.assertIn("int8", found["model"])
        self.assertLess(found["vram_bytes"], 6 * GB)
        self.assertIsNone(small(24 * GB))  # It holds the full files.
        self.assertIsNone(small(None))
        self.assertIsNone(small(4 * GB, "image_moss_image_t2i"))  # Has none.

    def test_a_model_is_suggested_only_where_the_card_holds_it(self):
        def suggested(card, mark=True, sizes=SIZES):
            with (
                patch.object(model_tasks, "_templates", return_value=[ENTRY | {"suggested": mark}]),
                patch.object(model_tasks, "known_sizes", return_value=sizes),
            ):
                return model_tasks.suggested_templates(None, self.cache, card=card)

        # 6.25 GB are needed.
        self.assertEqual(suggested(8 * GB), {"image_demo"})
        self.assertEqual(suggested(6 * GB), set())
        self.assertEqual(suggested(None), set())  # No card, or not readable.
        self.assertEqual(suggested(8 * GB, sizes={}), set())  # Size not known yet.
        self.assertEqual(suggested(8 * GB, mark=False), set())

    def test_the_index_suggests_one_3d_and_one_music_model(self):
        import json

        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        index = json.loads((catalogue.own_root() / "index.json").read_text(encoding="utf-8"))
        marked = {
            group["type"]: row["name"]
            for group in index
            for row in group["templates"]
            if row.get("suggested")
        }
        self.assertEqual(sorted(marked), ["3d", "audio"])
        for kind, category in catalogue.CATEGORIES.items():
            if catalogue.CATEGORY_MEDIA.get(kind) in marked and category:
                found = [e["template"] for e in catalogue.entries(category=kind) if e["suggested"]]
                self.assertEqual(found, [marked[catalogue.CATEGORY_MEDIA[kind]]])

    def test_an_unknown_template_has_no_first_use(self):
        self.assertIsNone(model_tasks.first_use("image_other", None, self.cache))


if __name__ == "__main__":
    unittest.main()
