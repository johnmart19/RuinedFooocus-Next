"""RF takes the vision projector the pinned ComfyUI-GGUF node itself would pick."""

import struct
import tempfile
import unittest
from pathlib import Path

from ruinedfooocus.features.models import gguf_projectors


def _gguf(path, architecture):
    key, value = b"general.architecture", architecture.encode()
    path.write_bytes(
        b"GGUF"
        + struct.pack("<IQQ", 3, 0, 1)
        + struct.pack("<Q", len(key))
        + key
        + struct.pack("<IQ", 8, len(value))
        + value
    )


@unittest.skipUnless(gguf_projectors._source().is_file(), "needs the ComfyUI-GGUF checkout")
class ProjectorTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()

    def file(self, name, architecture="qwen2vl"):
        _gguf(self.root / name, architecture)
        return self.root / name

    def test_the_matching_projector_beside_the_encoder_is_captured(self):
        encoder = self.file("Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf")
        self.file("other-mmproj-F16.gguf", "clip")
        projector = self.file("Qwen2.5-VL-7B-Instruct-mmproj-F16.gguf", "clip")
        (item,) = gguf_projectors.capture([encoder])
        self.assertEqual(Path(item.selected), projector)
        item.verify()
        projector.write_bytes(b"another file")
        with self.assertRaises(ValueError):
            item.verify()

    def test_an_encoder_without_a_projector_is_captured_as_such(self):
        (item,) = gguf_projectors.capture([self.file("Qwen2.5-VL-7B-Q4_K_M.gguf")])
        self.assertIsNone(item.selected)
        self.assertIsNone(item.projector)

    def test_text_only_encoders_take_no_projector(self):
        self.assertEqual(gguf_projectors.capture([self.file("t5xxl-Q8_0.gguf", "t5")]), ())


if __name__ == "__main__":
    unittest.main()
