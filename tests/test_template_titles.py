"""Template titles in the UI language: ComfyUI's translations, else the task part."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.features.generation import template_titles as tt


def index(path, rows):
    path.write_text(
        json.dumps([{"title": "Group", "templates": [{"name": n, "title": t} for n, t in rows]}]),
        encoding="utf-8",
    )


class TemplateTitleTests(unittest.TestCase):
    def setUp(self):
        tt.titles.cache_clear()
        self.addCleanup(tt.titles.cache_clear)
        self.root = Path(tempfile.mkdtemp())
        self.own = Path(tempfile.mkdtemp())
        index(self.root / "index.json", [("a", "Anima: Text to Image"), ("b", "Odd Thing")])
        index(
            self.root / "index.ru.json", [("a", "Anima: текст в изображение"), ("b", "Odd Thing")]
        )
        index(self.own / "index.json", [("rf_aura", "AuraFlow: Text to Image")])
        roots = [(self.root, False), (self.own, True)]
        patcher = patch(
            "ruinedfooocus.backends.comfy.workflow_templates.template_roots", return_value=roots
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_comfyuis_translation_wins_and_rf_templates_translate_their_task(self):
        self.assertEqual(
            tt.template_title("Anima: Text to Image", "ru"), "Anima: текст в изображение"
        )
        self.assertEqual(
            tt.template_title("AuraFlow: Text to Image", "ru"), "AuraFlow: Текст в изображение"
        )

    def test_a_language_comfyui_does_not_ship_keeps_the_model_name(self):
        self.assertEqual(tt.template_title("Anima: Text to Image", "de"), "Anima: Text zu Bild")

    def test_an_unknown_task_and_english_stay_as_written(self):
        self.assertEqual(tt.template_title("Odd Thing", "de"), "Odd Thing")
        self.assertEqual(tt.titles("en"), {})

    def test_every_task_has_every_locale(self):
        for task, row in tt.TASKS.items():
            self.assertEqual(len(row), len(tt.LOCALES), task)
            self.assertTrue(all(row), task)


class StyleNameTranslationTests(unittest.TestCase):
    def test_every_style_name_has_a_translation(self):
        from ruinedfooocus.features.prompting.sdxl_styles import load_styles
        from ruinedfooocus.features.prompting.style_catalog import style_label

        root = Path(__file__).resolve().parents[1] / "ruinedfooocus" / "resources" / "translations"
        legacy = json.loads((root / "legacy-keys.json").read_text(encoding="utf-8"))
        names = {style_label(name) for name in load_styles()}
        self.assertEqual(sorted(name for name in names if name not in legacy), [])
        german = json.loads((root / "de.json").read_text(encoding="utf-8"))
        self.assertEqual(german[legacy["Watercolor"]], "Aquarell")


if __name__ == "__main__":
    unittest.main()
