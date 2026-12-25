"""Models kept by media: models/<images|video|audio|3d>/<type>, the old flat folders
still searched, downloads by media, and Sort into media folders."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.core.model_folders import media_of, model_folders
from ruinedfooocus.features.models import media_sort, model_media


class _Manager:
    def __init__(self, base: Path, paths: dict):
        self.base = base
        self.paths = paths

    def get_abspath(self, value):
        return Path(os.path.abspath(self.base / "settings" / value))

    def get_model_folders(self, folder):
        return model_folders(self.paths, folder, self.get_abspath)


class MediaFolderTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.models = self.base / "models"
        paths = {
            "path_checkpoints": ["../models/checkpoints/"],
            "path_loras": ["../models/loras/"],
            "path_clip": ["../models/text_encoders/"],
            "path_llm": "../models/llm",
        }
        self.manager = _Manager(self.base, paths)

    def rel(self, roots):
        return [str(Path(r).relative_to(self.models)).replace("\\", "/") for r in roots]

    def test_each_type_searches_its_media_folders_then_the_flat_one(self):
        self.assertEqual(
            self.rel(self.manager.get_model_folders("loras")),
            ["images/loras", "video/loras", "audio/loras", "3d/loras", "loras"],
        )
        self.assertEqual(
            self.rel(self.manager.get_model_folders("clip"))[0], "images/text_encoders"
        )
        self.assertEqual(self.rel(self.manager.get_model_folders("llm")), ["llm"])
        self.assertEqual(
            self.rel(self.manager.get_model_folders("audio_cpp")), ["audio/audio_cpp", "audio_cpp"]
        )

    def test_a_custom_folder_keeps_its_priority(self):
        custom = self.base / "elsewhere" / "loras"
        self.manager.paths["path_loras"] = [str(custom), "../models/loras/"]
        roots = self.manager.get_model_folders("loras")
        # The custom folder keeps its media folders inside it, ahead of the app's.
        self.assertEqual(
            roots[:5], [*(custom / m for m in ("images", "video", "audio", "3d")), custom]
        )
        self.assertIn(self.models / "video" / "loras", roots)

    def test_media_of_and_family_guesses(self):
        self.assertEqual(media_of(self.models / "video" / "loras" / "x.safetensors"), "video")
        self.assertIsNone(media_of(self.models / "loras" / "x.safetensors"))
        self.assertEqual(model_media.family_media("Wan Video 14B"), "video")
        self.assertEqual(model_media.family_media("ACE-Step"), "audio")
        self.assertEqual(model_media.family_media("Hunyuan 3D 2.1"), "3d")
        self.assertEqual(model_media.family_media("Illustrious"), "images")

    def test_sort_moves_flat_files_into_media_folders_with_their_side_files(self):
        flat = self.models / "loras"
        flat.mkdir(parents=True)
        (flat / "wan_motion.safetensors").write_bytes(b"x" * 10)
        (flat / "wan_motion.preview.png").write_bytes(b"p")
        (flat / "anime_style.safetensors").write_bytes(b"y")
        cpp = self.models / "audio_cpp" / "kokoro"
        cpp.mkdir(parents=True)
        (cpp / "model.gguf").write_bytes(b"z")
        llm = self.models / "llm"
        llm.mkdir()
        (llm / "chat.gguf").write_bytes(b"c")
        with patch.object(model_media, "template_file_media", return_value={}):
            planned = media_sort.plan(self.manager)
            self.assertEqual(planned["by_media"]["video"], 2)
            self.assertIn(
                str(self.models / "chat" / "llm"), [m["target"] for m in planned["moves"]]
            )
            result = media_sort.run(self.manager)
        self.assertEqual(result["moved"], 5)
        self.assertTrue((self.models / "video/loras/wan_motion.safetensors").is_file())
        self.assertTrue((self.models / "video/loras/wan_motion.preview.png").is_file())
        self.assertTrue((self.models / "images/loras/anime_style.safetensors").is_file())
        self.assertTrue((self.models / "audio/audio_cpp/kokoro/model.gguf").is_file())
        self.assertTrue((self.models / "chat" / "llm" / "chat.gguf").is_file())
        self.assertFalse((self.models / "loras").exists())  # Emptied old folders go.
        with patch.object(model_media, "template_file_media", return_value={}):
            self.assertEqual(media_sort.plan(self.manager)["moves"], [])

    def test_custom_folders_sort_into_media_folders_inside_them(self):
        custom = self.base / "MyLoras"
        (custom / "images").mkdir(parents=True)
        (custom / "wan_motion.safetensors").write_bytes(b"x")
        (custom / "images" / "already.safetensors").write_bytes(b"y")
        self.manager.paths["path_loras"] = [str(custom), "../models/loras/"]
        with patch.object(model_media, "template_file_media", return_value={}):
            result = media_sort.run(self.manager)
        self.assertEqual(result["moved"], 1)
        self.assertTrue((custom / "video" / "wan_motion.safetensors").is_file())
        self.assertTrue((custom / "images" / "already.safetensors").is_file())

    def test_detected_anima_family_beats_a_3d_folder(self):
        source = self.models / "3d" / "checkpoints" / "MiaoMiao_Anima_LH3D2.9B.safetensors"
        source.parent.mkdir(parents=True)
        source.write_bytes(b"fixture")
        preview = source.with_suffix(".webp")
        preview.write_bytes(b"preview")
        expected = self.models / "images" / "checkpoints" / source.name
        self.assertEqual(model_media.file_media(source, family="Anima"), "images")
        with patch.object(model_media, "template_file_media", return_value={}):
            plan = media_sort.plan(self.manager, family_of=lambda _: "Anima")
            self.assertEqual(
                {Path(move["target"]) for move in plan["moves"]},
                {expected, expected.with_suffix(".webp")},
            )
            self.assertTrue(source.exists())
            result = media_sort.run(self.manager, family_of=lambda _: "Anima")
        self.assertEqual(result["moved"], 2)
        self.assertEqual(expected.read_bytes(), b"fixture")

    def test_paths_too_long_for_windows_stay_put(self):
        (self.models / "loras").mkdir(parents=True)
        (self.models / "loras" / "x.safetensors").write_bytes(b"x")
        with (
            patch.object(model_media, "template_file_media", return_value={}),
            patch.object(media_sort, "path_fits", return_value=False),
        ):
            planned = media_sort.plan(self.manager)
        self.assertEqual(planned["moves"], [])
        self.assertIn("longer than Windows allows", planned["kept"][0]["reason"])

    def test_an_unfinished_download_stays_where_it_is(self):
        folder = self.models / "loras"
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("big.safetensors.part", "other.crdownload"):
            (folder / name).write_bytes(b"x")
        moved = [move["source"] for move in media_sort.plan(self.manager)["moves"]]
        self.assertFalse([name for name in moved if "part" in name or "crdownload" in name])

    def plan_names(self, media):
        """{source: target} below models/, with the media each model file really has."""
        with (
            patch.object(model_media, "template_file_media", return_value={}),
            patch.object(
                model_media, "file_media", side_effect=lambda path, **_: media.get(path.name)
            ),
        ):
            planned = media_sort.plan(self.manager)
        names = lambda move: self.rel([move["source"], move["target"]])  # noqa: E731
        return dict(names(move) for move in planned["moves"]), planned["kept"]

    def write(self, *names):
        for name in names:
            path = self.models / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    def test_a_side_file_goes_with_the_model_of_the_longest_matching_name(self):
        self.write(
            "loras/hero.safetensors",
            "loras/hero.png",
            "loras/hero.v2.safetensors",
            "loras/hero.v2.png",
            "loras/hero.v2.civitai.info",
        )
        moves, _ = self.plan_names({"hero.safetensors": "images", "hero.v2.safetensors": "video"})
        self.assertEqual(moves["loras/hero.png"], "images/loras/hero.png")
        self.assertEqual(moves["loras/hero.v2.png"], "video/loras/hero.v2.png")
        self.assertEqual(moves["loras/hero.v2.civitai.info"], "video/loras/hero.v2.civitai.info")

    def test_a_model_folder_moves_whole(self):
        base = "text_encoders/wan-t5"
        names = ("model.safetensors", "config.json", "README.md", "tokenizer/tokenizer.json")
        self.write(*(f"{base}/{name}" for name in names))
        moves, _ = self.plan_names({"model.safetensors": "video"})
        self.assertEqual(moves, {f"{base}/{name}": f"video/{base}/{name}" for name in names})

    def test_a_stray_file_does_not_tie_a_folder_together(self):
        self.write("loras/xl/a.safetensors", "loras/xl/b.safetensors", "loras/xl/desktop.ini")
        moves, _ = self.plan_names({"a.safetensors": "video", "b.safetensors": "images"})
        self.assertEqual(
            moves,
            {
                "loras/xl/a.safetensors": "video/loras/xl/a.safetensors",
                "loras/xl/b.safetensors": "images/loras/xl/b.safetensors",
            },
        )

    def test_files_that_disagree_or_belong_to_no_model_stay(self):
        self.write(
            "loras/pack/a.safetensors",
            "loras/pack/b.safetensors",
            "loras/pack/config.json",
            "loras/notes.txt",
            "loras/big-00001-of-00002.safetensors",
            "loras/big-00002-of-00002.safetensors",
            "loras/big.safetensors.index.json",
        )
        media = {"a.safetensors": "video", "b.safetensors": "images"}
        media |= {f"big-0000{n}-of-00002.safetensors": "video" for n in (1, 2)}
        moves, kept = self.plan_names(media)
        self.assertEqual(
            sorted(moves),
            [
                "loras/big-00001-of-00002.safetensors",
                "loras/big-00002-of-00002.safetensors",
                "loras/big.safetensors.index.json",
            ],
        )
        self.assertEqual([Path(row["path"]).parent.name for row in kept], ["pack"])

    def test_a_model_whose_place_is_taken_keeps_its_side_files(self):
        self.write("loras/a.safetensors", "loras/a.png", "images/loras/a.safetensors")
        moves, kept = self.plan_names({"a.safetensors": "images"})
        self.assertEqual((moves, len(kept)), ({}, 1))

    def test_a_file_in_use_keeps_the_rest_of_its_model_with_it(self):
        self.write("loras/a-00001-of-00002.gguf", "loras/a-00002-of-00002.gguf", "loras/a.png")
        real = media_sort.file_move

        def move(source, target):
            if source.name == "a-00002-of-00002.gguf":
                raise PermissionError("in use")
            real(source, target)

        with (
            patch.object(model_media, "template_file_media", return_value={}),
            patch.object(media_sort, "file_move", side_effect=move),
        ):
            result = media_sort.run(self.manager)
        self.assertEqual((result["moved"], len(result["failed"])), (0, 1))
        self.assertEqual(len(list((self.models / "loras").iterdir())), 3)

    def test_sort_never_overwrites(self):
        (self.models / "loras").mkdir(parents=True)
        (self.models / "images" / "loras").mkdir(parents=True)
        (self.models / "loras" / "same.safetensors").write_bytes(b"old")
        (self.models / "images" / "loras" / "same.safetensors").write_bytes(b"new")
        with patch.object(model_media, "template_file_media", return_value={}):
            planned = media_sort.plan(self.manager)
        self.assertEqual(planned["moves"], [])
        self.assertEqual(len(planned["kept"]), 1)


class DownloadFolderTests(unittest.TestCase):
    def test_downloads_go_to_their_media_folder(self):
        import ruinedfooocus.app.state as shared

        manager = shared.path_manager
        video = Path(manager.get_model_download_folder("loras", media="video"))
        self.assertEqual(media_of(video), "video")
        self.assertEqual(video.name, "loras")
        default = Path(manager.get_model_download_folder("checkpoints"))
        self.assertEqual(media_of(default), "images")
        encoders = Path(manager.get_model_download_folder("clip", media="audio"))
        self.assertEqual((media_of(encoders), encoders.name), ("audio", "text_encoders"))

    def test_a_too_long_download_path_falls_back_or_explains(self):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.core import path as path_module

        manager = shared.path_manager
        short = lambda p: media_of(p) is None  # noqa: E731 Only the flat folder "fits".
        with patch.object(path_module, "path_fits", side_effect=short):
            target = manager.download_destination("loras", "x.safetensors", media="video")
        self.assertIsNone(media_of(target))
        self.assertEqual(target.parent.name, "loras")
        with patch.object(path_module, "path_fits", return_value=False):
            with self.assertRaisesRegex(ValueError, "long paths"):
                manager.download_destination("loras", "x.safetensors", media="video")


if __name__ == "__main__":
    unittest.main()


class TemplateDownloadRouteTests(unittest.TestCase):
    def test_a_3d_template_downloads_into_models_3d(self):
        from fastapi.testclient import TestClient

        from ruinedfooocus.server.app import create_server_app
        from ruinedfooocus.server.routes import models as models_route
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        item = dict(
            name="trellis_2_shape_vae_bf16.safetensors",
            folder="vae",
            media="3d",
            url="https://huggingface.co/a/b/resolve/main/x.safetensors",
        )
        entry = dict(template="3d_example", files=[item])
        queued = []
        with (
            patch("ruinedfooocus.app.state.models.offline", False),
            patch.object(catalogue, "entries", return_value=[entry]),
            patch.object(catalogue, "missing_files", return_value=[item]),
            patch.object(
                catalogue, "resolve", side_effect=lambda i: dict(i, bytes=1, sha256="0" * 64)
            ),
            patch.object(
                models_route,
                "_enqueue_download",
                side_effect=lambda **kw: queued.append(kw) or "id",
            ),
        ):
            client = TestClient(create_server_app(None))
            reply = client.post("/api/v1/models/tasks/download", json={"template": "3d_example"})
        self.assertEqual(reply.status_code, 200, reply.text)
        destination = Path(queued[0]["destination"])
        self.assertEqual((media_of(destination), destination.parent.name), ("3d", "vae"))
