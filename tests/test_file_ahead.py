"""Model files are read ahead whole, and weights reach the card unchanged."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ruinedfooocus.backends.comfy import file_ahead


class Stream:
    def record_event(self):
        return SimpleNamespace(synchronize=lambda: None)


class Mapping:
    """A mapped model file."""

    def __init__(self, path):
        self.rf_path = path


def weight(path, offset, size, **changes):
    """A stand-in for a weight that ComfyUI mapped from ``path``."""
    storage = SimpleNamespace(
        _comfy_tensor_file_slice=SimpleNamespace(offset=offset, size=size),
        _comfy_tensor_mmap_refs=(Mapping(path),),
    )
    parts = dict(
        untyped_storage=lambda: storage,
        numel=lambda: size,
        element_size=lambda: 1,
        storage_offset=lambda: 0,
        is_contiguous=lambda: True,
    )
    return SimpleNamespace(**{**parts, **changes})


class FileAheadTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "model.safetensors"
        self.data = os.urandom(100_000)
        self.path.write_bytes(self.data)
        ring = [
            [buffer, memoryview(buffer.numpy()), None]
            for buffer in (torch.empty(4096, dtype=torch.uint8) for _ in range(4))
        ]
        for item in (
            patch.object(file_ahead, "PIECE", 4096),
            patch.object(file_ahead, "SMALLEST_WEIGHT", 1000),
            patch.object(file_ahead, "_ring", ring),
            patch.object(torch.cuda, "current_stream", return_value=Stream()),
        ):
            item.start()
            self.addCleanup(item.stop)

    def close(self, item):
        item.untyped_storage()._comfy_tensor_mmap_refs[0].rf_file.close()

    def test_a_weight_arrives_byte_for_byte(self):
        for offset, size in ((0, 100_000), (777, 4096), (12, 50_001)):
            item, target = weight(self.path, offset, size), torch.zeros(size, dtype=torch.uint8)
            self.assertTrue(file_ahead.to_card(item, target))
            self.assertEqual(bytes(target.numpy()), self.data[offset : offset + size])
            self.close(item)

    def test_a_file_that_ends_early_is_an_error(self):
        item = weight(self.path, 99_000, 5000)
        with self.assertRaisesRegex(OSError, "ended early"):
            file_ahead.to_card(item, torch.zeros(5000, dtype=torch.uint8))
        self.close(item)

    def test_anything_else_is_left_to_comfyui(self):
        target = torch.zeros(2000, dtype=torch.uint8)
        for item in (
            torch.zeros(2000, dtype=torch.uint8),  # Not from a file.
            weight(None, 0, 2000),
            weight(self.path, 0, 2000, storage_offset=lambda: 5),
            weight(self.path, 0, 2000, is_contiguous=lambda: False),
            weight(self.path, 0, 1999),
        ):
            self.assertFalse(file_ahead.to_card(item, target))
        small = weight(self.path, 0, 500)
        self.assertFalse(file_ahead.to_card(small, torch.zeros(500, dtype=torch.uint8)))

    def test_all_of_a_file_is_read_ahead_once(self):
        read = []
        with (
            patch.object(file_ahead, "SMALLEST", 1000),
            patch.object(file_ahead, "BLOCK", 7000),
            patch.object(file_ahead, "in_ram", return_value=False),
            patch.object(file_ahead, "_room", return_value=True),
            patch.object(file_ahead, "_read", side_effect=lambda p, s, first: read.append(first)),
        ):
            for thread in file_ahead.start(self.path):
                thread.join()
        self.assertEqual(sorted(read), list(range(file_ahead.READERS)))
        self.assertEqual(file_ahead._reading, set())

    def test_nothing_is_read_without_need_or_room(self):
        with patch.object(file_ahead, "SMALLEST", 1000):
            with patch.object(file_ahead, "_room", return_value=False):
                self.assertEqual(file_ahead.start(self.path), [])
            with (
                patch.object(file_ahead, "_room", return_value=True),
                patch.object(file_ahead, "in_ram", return_value=True),
            ):
                self.assertEqual(file_ahead.start(self.path), [])
        self.assertEqual(file_ahead.start(self.path), [])  # Small.
        self.assertEqual(file_ahead.start(self.path.with_name("gone")), [])
        self.assertEqual(file_ahead._reading, set())


if __name__ == "__main__":
    unittest.main()
