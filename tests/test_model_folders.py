"""Model folders: ComfyUI's folders without an RF setting map to models/<name>."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from ruinedfooocus.core.model_folders import ensure_model_root, files_once, model_folders
from ruinedfooocus.features.models import comfy_template_catalogue as catalogue


class ModelFolderTests(unittest.TestCase):
    def test_required_media_root_accepts_resolved_data_root_spelling(self):
        base = Path.cwd() / "short-name"
        resolved = Path.cwd() / "Long Name" / "models"
        requested = resolved / "images" / "text_encoders"
        with (
            patch.dict("os.environ", RF_DATA_DIR=str(base)),
            patch.object(Path, "resolve", return_value=resolved),
            patch.object(Path, "is_dir", return_value=False),
            patch(
                "ruinedfooocus.core.model_folders.ensure_app_directory", return_value=requested
            ) as create,
        ):
            self.assertEqual(ensure_model_root(requested, required=True), requested)
        create.assert_called_once_with("models", "images", "text_encoders")

    def test_chats_own_folders_are_made_on_a_new_install(self):

        with (
            tempfile.TemporaryDirectory() as temporary,
            patch.dict("os.environ", RF_DATA_DIR=temporary),
        ):
            for name in ("llm", "vision", "rag_embeddings"):
                folder = Path(temporary) / "models" / "chat" / name
                self.assertTrue(ensure_model_root(folder, required=True).is_dir())

    def test_a_missing_custom_folder_is_not_made_and_says_how_to_recover(self):

        with tempfile.TemporaryDirectory() as temporary:
            missing = Path(temporary) / "external" / "llm"
            with self.assertRaises(NotADirectoryError) as raised:
                ensure_model_root(missing, required=True)
            self.assertFalse(missing.exists())
        self.assertIn("does not exist", str(raised.exception))
        self.assertIn("Settings > Profiles & Storage", str(raised.exception))

    def test_an_unconfigured_folder_is_models_name(self):
        roots = model_folders({}, "frame_interpolation", lambda value: value)
        # Its media folders first, then the old flat models/<name>.
        self.assertEqual(
            roots,
            [
                "../models/images/frame_interpolation/",
                "../models/video/frame_interpolation/",
                "../models/audio/frame_interpolation/",
                "../models/3d/frame_interpolation/",
                "../models/frame_interpolation/",
            ],
        )
        configured = model_folders({"path_llm": "D:/llm"}, "llm", lambda value: value)
        self.assertEqual(configured, ["D:/llm"])

    def test_a_model_in_the_users_own_folder_is_listed_once(self):
        from ruinedfooocus.features.models.gguf_adapters import discover_image_loras

        with tempfile.TemporaryDirectory() as temporary:
            own = Path(temporary) / "own"
            for name in ("a.safetensors", "images/b.safetensors", "images/style/c.safetensors"):
                (own / name).parent.mkdir(parents=True, exist_ok=True)
                (own / name).write_bytes(b"x")
            folders = model_folders({"path_loras": [str(own)]}, "loras", Path)
            self.assertIn(own / "images", folders)
            found = {path.relative_to(folder).as_posix() for folder, path in files_once(folders)}
            self.assertEqual(found, {"a.safetensors", "b.safetensors", "style/c.safetensors"})
            names = sorted(Path(name).as_posix() for name in discover_image_loras(folders))
            self.assertEqual(names, sorted(found))

    def test_template_files_in_comfyui_only_folders_download(self):
        models_dir = Path("C:/ComfyUI/models")
        folder_paths = ModuleType("folder_paths")
        folder_paths.models_dir = str(models_dir)
        folder_paths.folder_names_and_paths = {
            "frame_interpolation": ([str(models_dir / "frame_interpolation")], set()),
            "custom_nodes": (["C:/ComfyUI/custom_nodes"], set()),
        }
        with patch.dict(sys.modules, {"folder_paths": folder_paths}):
            self.assertEqual(catalogue._folder("frame_interpolation"), "frame_interpolation")
            self.assertIsNone(catalogue._folder("custom_nodes"))  # not a model folder
            self.assertIsNone(catalogue._folder("unknown"))
            self.assertEqual(catalogue._folder("text_encoders"), "clip")


if __name__ == "__main__":
    unittest.main()
