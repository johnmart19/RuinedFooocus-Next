"""Model folders: ComfyUI's folders without an RF setting map to models/<name>."""

import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from ruinedfooocus.core.model_folders import model_folders
from ruinedfooocus.features.models import comfy_template_catalogue as catalogue


class ModelFolderTests(unittest.TestCase):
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
