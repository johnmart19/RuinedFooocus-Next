"""The Models page also lists the files other models use: nothing on the disk is hidden."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

import ruinedfooocus.app.state as shared
from ruinedfooocus.server.routes import models


class HelperFileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        names = ("big-00001-of-00002", "big-00002-of-00002", "big-draft", "mmproj-big")
        for name in names:
            (self.root / f"{name}.gguf").write_bytes(b"x")
        manager = mock.Mock(paths={"path_llm": "llm", "path_vision": ["llm"]})
        manager.get_abspath.return_value = self.root
        manager.get_model_folders.side_effect = KeyError
        for patch in (
            mock.patch.object(shared, "path_manager", manager),
            mock.patch(
                "ruinedfooocus.features.chat.llama_models.local_models",
                return_value={"big": str(self.root / "big-00001-of-00002.gguf")},
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def rows(self, kind="all", q="", media="chat"):
        return [(row["kind"], row["name"]) for row in models._helper_files(kind, q, media)]

    def test_chat_parts_are_listed_once_and_a_split_models_second_half_is_not(self):
        self.assertEqual(
            self.rows(), [("chat_speed", "big-draft.gguf"), ("chat_vision", "mmproj-big.gguf")]
        )

    def test_type_search_and_tab_narrow_the_list(self):
        self.assertEqual(self.rows(kind="chat_vision"), [("chat_vision", "mmproj-big.gguf")])
        self.assertEqual(self.rows(q="DRAFT"), [("chat_speed", "big-draft.gguf")])
        self.assertEqual(self.rows(media="video"), [])


if __name__ == "__main__":
    unittest.main()
