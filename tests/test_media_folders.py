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
        self.assertEqual(roots[0], custom)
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


if __name__ == "__main__":
    unittest.main()
