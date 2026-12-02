import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin

from ruinedfooocus.app import state
from ruinedfooocus.features.automation.search_pipeline import search


class SearchPipelineTests(unittest.TestCase):
    def test_prompt_search_handles_missing_metadata_and_imports(self):
        with tempfile.TemporaryDirectory() as output:
            day = Path(output) / "2026-01-10"
            day.mkdir()
            for name, parameters in (
                ("01-tagged.png", json.dumps({"Prompt": "a red mountain"})),
                ("02-untagged.png", None),
                ("03-imported.png", "a blue mountain\nNegative prompt: clouds\nSteps: 22"),
                ("04-legacy.png", json.dumps({"prompt": "a green valley"})),
                ("05-list.png", "[]"),
            ):
                metadata = PngImagePlugin.PngInfo()
                if parameters is not None:
                    metadata.add_text("parameters", parameters)
                Image.new("RGB", (2, 2)).save(day / name, pnginfo=metadata)
            (day / "06-corrupt.png").write_bytes(b"not an image")
            manager = SimpleNamespace(model_paths={"temp_outputs_path": output})
            with patch.object(state, "path_manager", manager):
                self.assertEqual(
                    search("all: mountain"),
                    [str(day / "01-tagged.png"), str(day / "03-imported.png")],
                )
                self.assertEqual(search("all: skip:1 max:1 mountain, BLUE"), [])
                self.assertEqual(
                    search("all: skip:1 max:1 mountain"), [str(day / "03-imported.png")]
                )
                self.assertEqual(search("2026-01-10 green, valley"), [str(day / "04-legacy.png")])
                self.assertEqual(search("all: clouds"), [])
                self.assertEqual(search("all: nowhere"), [])
                self.assertIn(str(day / "02-untagged.png"), search("all:"))
