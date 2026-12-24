"""Listing many models reads each file's header once, however many there are."""

import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import ruinedfooocus.app.state  # noqa: F401 The model handler is made by it.
from ruinedfooocus.core import remembered
from ruinedfooocus.features.models import lora_compat, model_architecture, model_identity
from ruinedfooocus.features.models.model_handler import Models


def write(path, header):
    data = header if isinstance(header, bytes) else json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"\0\0")
    return path


class HeaderReadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # Without the small cache of whole headers, as with more files than it holds.
        real = model_identity.read_safetensors_header
        reader = patch.object(model_identity, "_cached_header", side_effect=lambda p, _: real(p))
        self.reads = reader.start()
        self.addCleanup(reader.stop)

    def lora(self, base="sdxl_base_v1-0"):
        tensor = {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}
        meta = {"ss_base_model_version": base} if base else {}
        return write(self.root / "a.safetensors", {"__metadata__": meta, "x.alpha": tensor})

    def test_a_loras_own_base_model_is_read_once_until_the_file_changes(self):
        state = {"file": self.root / "answers.json", "stamp": "x", "answers": {}, "timer": object()}
        with patch.object(remembered, "_state", state):
            path = self.lora()
            for _ in range(3):
                self.assertEqual(lora_compat.lora_family(path), "SDXL")
            self.assertEqual(self.reads.call_count, 1)
            self.lora(base="").touch()
            self.assertIsNone(lora_compat.lora_family(path))
            self.assertEqual(self.reads.call_count, 2)

    def test_a_file_without_a_name_is_read_again_only_when_the_detector_is_loaded(self):
        path = self.lora()
        with patch.object(model_architecture, "native_detector_ready", return_value=False):
            for _ in range(3):
                self.assertIsNone(Models.detect_checkpoint_base(path))
        first = self.reads.call_count
        self.assertLessEqual(first, 2)
        with (
            patch.object(model_architecture, "native_detector_ready", return_value=True),
            patch.object(model_architecture, "detect_tensor_architecture", return_value="SDXL"),
        ):
            self.assertEqual(Models.detect_checkpoint_base(path), "SDXL")
        self.assertGreater(self.reads.call_count, first)


class NestingTests(unittest.TestCase):
    def test_deep_headers_are_refused_and_brackets_in_texts_are_not_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "a.safetensors"
            write(path, {"__metadata__": {"tags": "[" * 2000 + '"\\' + "{" * 2000}})
            self.assertIn("__metadata__", model_identity.read_safetensors_header(path))
            for depth, refused in ((511, False), (512, True)):
                write(path, b'{"__metadata__":' + b"[" * depth + b"]" * depth + b"}")
                with self.subTest(depth):
                    if refused:
                        with self.assertRaisesRegex(ValueError, "nesting"):
                            model_identity.read_safetensors_header(path)
                    else:
                        model_identity.read_safetensors_header(path)


class DamagedFileTests(unittest.TestCase):
    def test_the_message_names_the_file_and_what_to_do(self):
        import tempfile
        from pathlib import Path

        from ruinedfooocus.features.models.model_identity import read_safetensors_header

        cases = {
            "empty": b"",
            "text": b"not a model" * 9,
            "header": (12).to_bytes(8, "little") + b'{"weight": x' + b"0" * 64,
            "list": (2).to_bytes(8, "little") + b"[]" + b"0" * 64,
        }
        with tempfile.TemporaryDirectory() as folder:
            for name, content in cases.items():
                path = Path(folder) / f"{name}.safetensors"
                path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, f"{name}.safetensors is damaged"):
                    read_safetensors_header(path)


if __name__ == "__main__":
    unittest.main()
