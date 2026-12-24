"""Split GGUF models (``-00001-of-00002.gguf``) show once and download together."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ruinedfooocus.features.chat import gguf_split
from ruinedfooocus.features.chat.model_browser import catalogue_local_file
from ruinedfooocus.features.chat.model_preparation import capture_model

FIRST = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
SECOND = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"


class SplitNameTests(unittest.TestCase):
    def test_parts_are_recognised(self):
        self.assertEqual(gguf_split.part(FIRST), ("Qwen4-35B-A3B-UD-Q4_K_M", 1, 2))
        self.assertEqual(gguf_split.part(f"C:/models/{SECOND}"), ("Qwen4-35B-A3B-UD-Q4_K_M", 2, 2))
        self.assertIsNone(gguf_split.part("gpt-oss-20b-MXFP4.gguf"))
        self.assertIsNone(gguf_split.part("x-00003-of-00002.gguf"))  # Not a real part.
        self.assertFalse(gguf_split.is_later_part(FIRST))
        self.assertTrue(gguf_split.is_later_part(SECOND))
        self.assertEqual(gguf_split.part_names(SECOND), [FIRST, SECOND])
        self.assertEqual(gguf_split.part_names("a.gguf"), ["a.gguf"])

    def test_a_split_model_is_shown_by_its_own_name(self):
        self.assertEqual(gguf_split.whole_name("Q4-UD-00001-of-00002.gguf"), "Q4-UD.gguf")
        self.assertEqual(gguf_split.whole_name("folder/Q4-UD.gguf"), "Q4-UD.gguf")

    def test_missing_parts_and_local_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / FIRST).write_bytes(b"x")
            self.assertEqual(gguf_split.missing_parts(root / FIRST), [SECOND])
            downloads = {f"llm/{FIRST}": {"path": "path_llm", "filename": FIRST}}
            roots = {"path_llm": [root]}
            # Only the first part: not a local model yet (still downloadable).
            self.assertIsNone(catalogue_local_file(FIRST, downloads, roots))
            (root / SECOND).write_bytes(b"y")
            self.assertEqual(gguf_split.missing_parts(root / FIRST), [])
            self.assertEqual(
                catalogue_local_file(FIRST, downloads, roots), (root / FIRST).resolve()
            )


class PreparationTests(unittest.TestCase):
    def test_chat_load_fetches_every_part_beside_the_first(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            files = {
                f"llm/{FIRST}": {
                    "path": "path_llm",
                    "filename": FIRST,
                    "parts": [f"llm/{SECOND}"],
                },
                f"llm/{SECOND}": {"path": "path_llm", "filename": SECOND},
            }

            def request(key, destination=None):
                return SimpleNamespace(
                    key=key, destination=destination or root / files[key]["filename"]
                )

            manager = SimpleNamespace(
                DOWNLOADABLE_FILES=files,
                get_model_folders=lambda kind: [root],
                preparation_request=request,
            )
            prepared = capture_model(FIRST, {}, manager)
            self.assertEqual(
                [item.destination for item in prepared.artifacts], [root / FIRST, root / SECOND]
            )
            self.assertEqual(prepared.model, root / FIRST)


if __name__ == "__main__":
    unittest.main()
