"""Describe panel: anime character switch and the optional anime vision model."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import gradio as gr
from PIL import Image

from ruinedfooocus.app.state import settings
from ruinedfooocus.core.paths import resource_path
from ruinedfooocus.features.prompting import image_to_prompt as itp
from ruinedfooocus.features.prompting import ui_caption


class FakeManager:
    def __init__(self, root):
        self.root = Path(root)

    def preparation_request(self, key):
        return SimpleNamespace(destination=self.root / key.rsplit("/", 1)[-1])


class AnimeVisionUITests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manager = FakeManager(self.root)

    def build(self, missing):
        with (
            patch.object(ui_caption, "_anime_vision_missing", return_value=missing),
            patch.object(ui_caption, "_vision_model_choices", return_value=[("Auto", "Auto")]),
        ):
            with gr.Blocks(analytics_enabled=False) as app:
                prompt = gr.Textbox(value="draft")
                preview = gr.Image(type="filepath")
                ui_caption.add_describe_controls(prompt, preview, allow_upload=True)
        by_id = {c.elem_id: c for c in app.blocks.values() if getattr(c, "elem_id", None)}
        callbacks = {f.fn.__name__: f for f in app.fns.values() if f.fn is not None}
        return app, by_id, callbacks

    def test_catalogue_pins_a_matching_weight_and_projector(self):
        catalogue = json.loads(
            resource_path("model_catalogue", "llm_vision.json").read_text(encoding="utf-8")
        )
        projector, weight = (catalogue[key] for key in itp.ANIME_VISION_FILES)
        self.assertEqual(weight["mmproj"], projector["filename"])
        for entry in (projector, weight):
            self.assertNotIn("/resolve/main/", entry["url"])
            self.assertEqual(entry["path"], "path_vision")
            self.assertEqual(len(entry["sha256"]), 64)
            self.assertGreater(entry["size"], 0)
        self.assertEqual(weight["url"].rsplit("/", 1)[0], projector["url"].rsplit("/", 1)[0])

    def test_missing_files_and_installed_weight_are_found(self):
        self.assertEqual(itp.anime_vision_missing(self.manager), list(itp.ANIME_VISION_FILES))
        for key in itp.ANIME_VISION_FILES:
            (self.root / key.rsplit("/", 1)[-1]).write_bytes(b"x")
        self.assertEqual(itp.anime_vision_missing(self.manager), [])
        weight = str(self.root / itp.ANIME_VISION_FILES[-1].rsplit("/", 1)[-1])
        self.assertEqual(
            itp.installed_anime_vision([("a", "/x/other.gguf"), ("b", weight)]), weight
        )
        self.assertIsNone(itp.installed_anime_vision([("a", "/x/other.gguf")]))

    def test_switch_is_shown_saved_and_sent_with_each_description(self):
        save = self.enterContext(patch.object(settings, "save_settings"))
        self.enterContext(patch.dict(settings.default_settings, describe_anime_tagger=False))
        app, by_id, callbacks = self.build(missing=[])
        toggle = by_id["describe-anime-tagger"]
        self.assertFalse(toggle.value)
        self.assertFalse(by_id["describe-anime-vision-download"].parent.visible)
        callbacks["_save_anime_tagger"].fn(True)
        self.assertTrue(settings.default_settings["describe_anime_tagger"])
        save.assert_called_once()
        with patch.object(ui_caption, "describe_image", return_value=("tags", None, None)) as run:
            fence = callbacks["describe_current"]
            image = Image.new("RGB", (8, 8))
            # prompt, image, upload, engine, style, extra, vision, detail, anime, guard
            fence.fn("draft", None, image, "auto", "tags", "", "Auto", "standard", False, {})
        self.assertIs(run.call_args.kwargs["anime_tagger"], False)

    def test_engine_change_shows_only_relevant_controls(self):
        app, by_id, callbacks = self.build(missing=list(itp.ANIME_VISION_FILES))
        self.assertTrue(by_id["describe-anime-vision-download"].parent.visible)
        with patch.object(ui_caption, "_anime_vision_missing", return_value=["x"]):
            _, toggle, row = callbacks["_sync_vision_picker"].fn("brainblip")
            self.assertFalse(toggle["visible"])
            self.assertFalse(row["visible"])
            _, toggle, row = callbacks["_sync_vision_picker"].fn("auto")
            self.assertTrue(toggle["visible"])
            self.assertTrue(row["visible"])
        with patch.object(ui_caption, "_anime_vision_missing", return_value=[]):
            _, _, row = callbacks["_sync_vision_picker"].fn("vlm")
            self.assertFalse(row["visible"])

    def test_download_fetches_missing_files_in_order_and_reports_errors(self):
        handle = Mock()
        manager = Mock()
        manager.prepare_file.return_value = handle
        progress = Mock()
        with (
            patch("ruinedfooocus.app.state.path_manager", manager),
            patch.object(itp, "anime_vision_missing", return_value=list(itp.ANIME_VISION_FILES)),
            patch.object(
                ui_caption, "_vision_model_choices", return_value=[("Auto", "Auto"), ("joy", "/j")]
            ),
        ):
            status, row, picker = ui_caption.download_anime_vision(progress)
        self.assertEqual(
            [c.args[0] for c in manager.prepare_file.call_args_list], list(itp.ANIME_VISION_FILES)
        )
        self.assertEqual(handle.result.call_count, 2)
        self.assertIn("installed", status)
        self.assertFalse(row["visible"])
        self.assertTrue(picker["visible"])
        manager.prepare_file.side_effect = OSError("disk full")
        with (
            patch("ruinedfooocus.app.state.path_manager", manager),
            patch.object(itp, "anime_vision_missing", return_value=list(itp.ANIME_VISION_FILES)),
        ):
            status, row, _ = ui_caption.download_anime_vision(progress)
        self.assertIn("disk full", status)
        self.assertTrue(row["visible"])


if __name__ == "__main__":
    unittest.main()
