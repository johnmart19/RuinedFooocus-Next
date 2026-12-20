"""The API's model list: what is on disk, and what downloads on first use."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class ApiModelListTests(unittest.TestCase):
    def test_vision_models_are_found_in_their_own_catalogue_folder(self):
        import ruinedfooocus.app.state as shared
        from ruinedfooocus.app import api_runtime

        with tempfile.TemporaryDirectory() as temp:
            llm, vision = Path(temp) / "llm", Path(temp) / "vision"
            llm.mkdir()
            vision.mkdir()
            # A chat model with a projector lives in path_llm; a small one in path_vision.
            (llm / "Qwen-VL-Q4.gguf").write_bytes(b"gguf")
            manager = SimpleNamespace(
                DOWNLOADABLE_FILES={
                    "llm/Qwen-VL-Q4.gguf": {
                        "filename": "Qwen-VL-Q4.gguf",
                        "path": "path_llm",
                        "mmproj": "mmproj-qwen.gguf",
                    },
                    "vision/Smol-Q8.gguf": {
                        "filename": "Smol-Q8.gguf",
                        "path": "path_vision",
                        "mmproj": "mmproj-smol.gguf",
                    },
                    "upscalers/x2.pth": {"filename": "x2.pth", "path": "path_upscalers"},
                },
                # RF's own folder lookup, by the catalogue path without "path_".
                get_model_folders=lambda name: {"llm": [llm], "vision": [vision]}.get(name, []),
                upscaler_filenames=[],
            )
            models = SimpleNamespace(get_names=lambda kind: [])
            # llama_models binds state.path_manager when it is first imported: patch
            # it (importing it) before the fake manager, or it keeps the fake.
            with (
                patch("ruinedfooocus.features.chat.llama_models.local_models", return_value={}),
                patch.object(shared, "path_manager", manager, create=True),
                patch.object(shared, "models", models, create=True),
            ):
                listed = api_runtime.models()
        installed = {key: info.get("installed") for key, info in listed.items()}
        self.assertTrue(installed["vision/Qwen-VL-Q4.gguf"])
        self.assertFalse(installed["vision/Smol-Q8.gguf"])
        self.assertFalse(installed["upscaler/x2.pth"])


if __name__ == "__main__":
    unittest.main()
