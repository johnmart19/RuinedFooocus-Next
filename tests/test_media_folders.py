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
    def test_component_download_uses_only_the_matching_catalogue_file(self):
        from ruinedfooocus.server.routes import models as routes

        lora = {"name": "lora.safetensors", "folder": "loras"}
        weights = {"name": "base.safetensors", "folder": "diffusion_models"}
        entry = {"template": "workflow", "files": [weights, lora]}
        with (
            patch.object(routes, "_template_entry", return_value=entry),
            patch("ruinedfooocus.app.state.path_manager", object(), create=True),
            patch(
                "ruinedfooocus.features.models.comfy_template_catalogue.installed_file",
                return_value=None,
            ),
            patch.object(routes, "_queue_template_file", return_value="queued") as enqueue,
        ):
            selected = routes.ComponentDownloadRequest(
                template="workflow", filename=lora["name"], folder="loras"
            )
            self.assertEqual(routes.download_catalogue_component(selected), {"started": ["queued"]})
            self.assertIs(enqueue.call_args.args[0], lora)
            with self.assertRaises(routes.HTTPException) as rejected:
                routes.download_catalogue_component(
                    routes.ComponentDownloadRequest(
                        template="workflow", filename=weights["name"], folder=weights["folder"]
                    )
                )
            self.assertEqual(rejected.exception.status_code, 404)
            self.assertEqual(enqueue.call_count, 1)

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
