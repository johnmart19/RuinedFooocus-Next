"""A model linked into its folder instead of copied, as people with several apps do."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from ruinedfooocus.core.path import PathManager


class LinkedModelTests(unittest.TestCase):
    def test_a_linked_file_is_used_from_where_it_is(self):
        with tempfile.TemporaryDirectory() as folder:
            models, elsewhere = Path(folder, "models"), Path(folder, "elsewhere")
            models.mkdir()
            elsewhere.mkdir()
            real = elsewhere / "seeing.gguf"
            real.write_bytes(b"x")
            try:
                (models / "seeing.gguf").symlink_to(real)
            except OSError:
                self.skipTest("Windows makes links only for administrators.")
            manager = SimpleNamespace(
                DOWNLOADABLE_FILES={
                    "test/seeing.gguf": {
                        "path": "path_checkpoints",
                        "filename": "seeing.gguf",
                        "url": "https://huggingface.co/a/b/resolve/main/seeing.gguf",
                    }
                },
                get_model_folders=lambda kind: [models],
            )
            for destination in (models / "seeing.gguf", real):
                request = PathManager.preparation_request(
                    manager, "test/seeing.gguf", destination=destination
                )
                self.assertEqual(request.destination, real.resolve())


if __name__ == "__main__":
    unittest.main()
