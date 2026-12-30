"""Image to prompt: styles, targets and which vision model answers."""

import unittest

from ruinedfooocus.features.prompting import image_to_prompt as itp, prompt_targets as targets


class StyleTests(unittest.TestCase):
    def test_the_panels_names_are_known(self):
        self.assertEqual(itp.normalize_style("Descriptive"), "detailed")
        self.assertEqual(itp.normalize_style("Anime"), "tags")
        self.assertEqual(itp.normalize_style("cinematic"), "cinematic")


class TargetTests(unittest.TestCase):
    def test_each_family_finds_its_target(self):
        for family, key in {
            "Anima": "anima",
            "Illustrious": "illustrious",
            "SDXL 1.0": "sdxl",
            "Flux2": "flux",
            "Ideogram46": "ideogram",
            "QwenImage": "qwen",
            "Krea2": "krea",
            "ZImage": "zimage",
            "SomethingNew": "natural",
            None: "natural",
        }.items():
            # As the page picks it: the first target that a part of the name matches.
            name = str(family or "").casefold()
            found = (t.key for t in targets.TARGETS if any(part in name for part in t.families))
            self.assertEqual(next(found, "natural"), key, family)

    def test_quality_tags_lead_once(self):
        found = targets.finish("1girl, solo, best quality, blue hair", targets.BY_KEY["anima"])
        self.assertEqual(found, "masterpiece, best quality, score_7, safe, 1girl, solo, blue hair")
        self.assertEqual(targets.finish("A red fox.", targets.BY_KEY["flux"]), "A red fox.")


class RankTests(unittest.TestCase):
    def test_a_model_larger_than_the_card_comes_last(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch

        folder = Path(tempfile.mkdtemp())
        for name in ("Qwen4-35B.gguf", "MiniCPM-V.gguf"):
            (folder / name).write_bytes(b"x")
        sizes = {"Qwen4-35B.gguf": 28 * 1024**3, "MiniCPM-V.gguf": 1024**3}

        class Stat:
            def __init__(self, size):
                self.st_size = size

        with patch.object(Path, "stat", lambda self, **_k: Stat(sizes[self.name])):
            rank = {name: itp._vlm_rank(name, folder / name, 24 * 1024**3) for name in sizes}
        self.assertLess(rank["MiniCPM-V.gguf"], rank["Qwen4-35B.gguf"])


class RouteTests(unittest.TestCase):
    def setUp(self):
        from pathlib import Path
        import tempfile

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def picture(self, name):
        from PIL import Image

        path = self.folder / name
        Image.new("RGB", (32, 32), "red").save(path)
        return str(path)

    def caption(self, answer, **values):
        from unittest.mock import patch

        from ruinedfooocus.features.image_processing import interrogate
        from ruinedfooocus.server.routes import prompting
        from ruinedfooocus.server.schemas import CaptionRequest

        with patch.object(interrogate, "queued_caption", return_value=answer) as caption:
            result = prompting.caption_image(CaptionRequest(**values))
        return result["caption"], caption.call_args

    def test_a_webp_is_described_for_the_chosen_model(self):
        text, call = self.caption(
            "A red square.", image_path=self.picture("a.webp"), style="detailed", target="ideogram"
        )
        self.assertEqual(text, "A red square.")
        self.assertIn("double quotes", call.kwargs["extra_instructions"])

    def test_tags_start_with_the_makers_quality_tags(self):
        text, _ = self.caption(
            "1girl, solo", image_path=self.picture("a.png"), style="tags", target="pony"
        )
        self.assertTrue(text.startswith("score_9, score_8_up"))
        self.assertTrue(text.endswith("1girl, solo"))

    def test_bad_requests_say_what_is_wrong(self):
        from fastapi import HTTPException

        picture = self.picture("a.png")
        broken = self.folder / "broken.png"
        broken.write_text("not a picture")
        for values, words in (
            ({"image_path": picture, "engine": "nope"}, "Unknown engine"),
            ({"image_path": picture, "target": "nope"}, "Unknown target"),
            ({"image_path": str(broken)}, "not a picture"),
        ):
            with self.subTest(words), self.assertRaises(HTTPException) as caught:
                self.caption("x", **values)
            self.assertIn(words, caught.exception.detail)
        with self.assertRaises(HTTPException) as caught:
            self.caption("", image_path=picture)
        self.assertEqual(caught.exception.status_code, 400)


class FallbackTests(unittest.TestCase):
    def test_florence_answers_when_the_vision_model_does_not(self):
        from unittest.mock import patch

        from PIL import Image

        from ruinedfooocus.features.image_processing import interrogate

        with (
            patch.object(itp, "resolve_vision_model", return_value="big.gguf"),
            patch.object(itp, "installed_vision_models", return_value=[]),
            patch.object(interrogate, "vlm_look", return_value=""),
            patch.object(interrogate, "florence_look", return_value="A red square."),
        ):
            text = interrogate.auto_look(
                Image.new("RGB", (8, 8)), style="detailed", anime_tagger=False
            )
        self.assertEqual(text, "A red square.")


class ResidentModelTests(unittest.TestCase):
    def look(self, pipe, reply, service="chat"):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from PIL import Image

        from ruinedfooocus.app import resource_lifecycle, state as shared
        from ruinedfooocus.features.image_processing import interrogate

        prepared = SimpleNamespace(model="see.gguf", settings={})
        pipe.reply = reply
        with (
            patch.object(resource_lifecycle, "current_service", return_value=service),
            patch.object(resource_lifecycle, "service_pipeline", return_value=pipe),
            patch.dict(  # The real one imports ComfyUI.
                sys.modules,
                {
                    "ruinedfooocus.features.chat.llama_pipeline": SimpleNamespace(
                        pipeline=lambda: pipe
                    )
                },
            ),
            patch.dict(shared.state, {}),
        ):
            return interrogate.vlm_look(Image.new("RGB", (8, 8)), prepared=prepared)

    def pipe(self):
        class Pipe:
            llm = None
            model_settings = None
            loads = unloads = 0

            def current_model_settings(self, model, *, vision, values):
                return (model, vision)

            def load_base_model(self, model, *, vision, **_kwargs):
                self.loads += 1
                self.llm, self.model_settings = self, (model, vision)

            def unload(self):
                self.unloads += 1
                self.llm = None

            def handle_chat_completions(self, _request, callback):
                callback({"choices": [{"delta": {"content": self.reply}}]})

        return Pipe()

    def test_the_chat_model_answers_picture_after_picture_with_one_load(self):
        pipe = self.pipe()
        self.assertTrue(self.look(pipe, "a red fox"))
        self.assertTrue(self.look(pipe, "a blue bird"))
        self.assertEqual((pipe.loads, pipe.unloads), (1, 0))

    def test_it_is_freed_without_an_answer_or_outside_the_chat_service(self):
        pipe = self.pipe()
        self.assertFalse(self.look(pipe, ""))
        self.assertEqual(pipe.unloads, 1)
        self.look(pipe, "a red fox", service="caption")
        self.assertIsNone(pipe.llm)


class DownloadTests(unittest.TestCase):
    def test_the_panel_knows_what_an_engine_would_download(self):
        from unittest.mock import patch

        from ruinedfooocus.features.image_processing import caption_downloads
        from ruinedfooocus.server.routes import prompting

        costs = {
            "florence": {"installed": False, "bytes": 500},
            "anime": {"installed": True, "bytes": 900},
            "clip": {"installed": False, "bytes": None},
        }
        with (
            patch.object(caption_downloads, "caption_downloads", return_value=costs),
            patch.object(itp, "installed_vision_models", return_value=[]),
        ):
            found = prompting.caption_options()
        self.assertEqual(found["downloads"], {"florence": 500, "clip": None})

    def fetch(self, engine, cached, child):
        from unittest.mock import patch

        from ruinedfooocus.core import hub_download
        from ruinedfooocus.features.image_processing import caption_downloads

        with (
            patch.object(
                caption_downloads, "_is_cached", lambda repo, _rev, name: (repo, name) in cached
            ),
            patch.object(caption_downloads, "_repository_bytes", return_value=1000),
            patch.object(hub_download, "_download_in_child", child),
        ):
            caption_downloads.fetch_engine(engine)

    def test_a_download_that_was_cut_off_is_not_installed_and_goes_on(self):
        repository = "florence-community/Florence-2-base"
        cached = {(repository, "config.json"), (repository, "tokenizer.json")}
        fetched = []
        self.fetch("florence", cached, lambda _repo, name, *_rest: fetched.append(name))
        self.assertIn("model.safetensors", fetched)
        self.assertNotIn("config.json", fetched)

    def test_brainblip_leaves_the_base_models_weights_alone(self):
        fetched = []
        self.fetch("brainblip", set(), lambda repo, name, *_rest: fetched.append((repo, name)))
        weights = [repo for repo, name in fetched if name.endswith((".bin", ".safetensors"))]
        self.assertEqual(weights, ["braintacles/brainblip"])

    def test_the_download_shows_its_progress_and_stops(self):
        from concurrent.futures import CancelledError

        from ruinedfooocus.features.image_processing import caption_downloads

        seen = []

        def child(_repo, _name, _revision, _staging, progress, cancelled):
            progress(total=1000, disable=True).update(250)
            seen.append(caption_downloads.active_download())
            self.assertTrue(caption_downloads.stop_download())
            if cancelled.is_set():
                raise CancelledError

        with self.assertRaises(CancelledError):
            self.fetch("florence", set(), child)
        self.assertEqual(seen, [{"name": "Florence-2-base", "percent": 25}])
        self.assertIsNone(caption_downloads.active_download())
        self.assertFalse(caption_downloads.stop_download())

    def test_a_stopped_download_never_reaches_the_image_queue(self):
        from concurrent.futures import CancelledError
        from unittest.mock import patch

        from PIL import Image

        from ruinedfooocus.app import api_runtime
        from ruinedfooocus.features.image_processing import (
            anime_tagger,
            caption_downloads,
            interrogate,
        )

        with (
            patch.object(anime_tagger, "_offline", return_value=False),
            patch.object(caption_downloads, "fetch_engine", side_effect=CancelledError),
            patch.object(api_runtime, "submit") as submit,
            self.assertRaises(CancelledError),
        ):
            interrogate.queued_caption(Image.new("RGB", (8, 8)), "florence", style="concise")
        submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
