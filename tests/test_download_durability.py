"""Downloads reach the disk before they are moved into the model folders."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ruinedfooocus.core import preparation


class OtherFileThereTests(unittest.TestCase):
    def test_another_file_of_that_name_is_named_and_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            there = Path(folder).resolve() / "model.safetensors"
            there.write_bytes(b"mine")
            service = preparation.PreparationService()
            self.addCleanup(service.close)
            for expected in ({"expected_size": 9}, {"expected_size": 4, "sha256": "0" * 64}):
                request = preparation.PreparationRequest(
                    "https://example.test/model.safetensors", there, **expected
                )
                with self.assertRaises(preparation.DownloadRefused) as caught:
                    service.submit(request).result(timeout=20)
                self.assertIn(str(there), str(caught.exception))
                self.assertEqual(there.read_bytes(), b"mine")


class FlushBeforePublishTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.source = self.folder / "artifact.part"
        self.source.write_bytes(b"weights" * 1000)
        self.destination = self.folder / "model.safetensors"

    def test_flush_writes_the_file_to_disk(self):
        with mock.patch.object(preparation.os, "fsync", wraps=os.fsync) as fsync:
            preparation._flush_to_disk(self.source)
        fsync.assert_called_once()

    def test_publish_flushes_before_the_file_appears(self):
        order = []
        real_fsync = os.fsync

        def fsync(fd):
            order.append(("fsync", self.destination.exists()))
            return real_fsync(fd)

        service = preparation.PreparationService.__new__(preparation.PreparationService)
        import threading

        service._condition = threading.Condition()
        request = mock.Mock(destination=self.destination)
        with mock.patch.object(preparation.os, "fsync", side_effect=fsync):
            service._publish(self.source, request, None)
        self.assertEqual(order[0], ("fsync", False))
        self.assertEqual(self.destination.read_bytes(), b"weights" * 1000)


if __name__ == "__main__":
    unittest.main()


class DamagedFileTests(unittest.TestCase):
    def _write(self, header: dict, data: bytes) -> Path:
        import json
        import struct

        path = Path(tempfile.mkdtemp()) / "model.safetensors"
        blob = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(blob)) + blob + data)
        return path

    def test_good_file_passes(self):
        from ruinedfooocus.backends.comfy.workflow_runner import safetensors_damaged

        data = bytes(range(256)) * 40000
        path = self._write(
            {"w": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}, data
        )
        self.assertFalse(safetensors_damaged(path))

    def test_zeroed_file_is_damaged(self):
        from ruinedfooocus.backends.comfy.workflow_runner import safetensors_damaged

        path = Path(tempfile.mkdtemp()) / "model.safetensors"
        path.write_bytes(bytes(3 * 1024 * 1024))
        self.assertTrue(safetensors_damaged(path))

    def test_zero_tail_is_damaged(self):
        from ruinedfooocus.backends.comfy.workflow_runner import safetensors_damaged

        data = bytes(range(256)) * 20000 + bytes(2 * 1024 * 1024)
        path = self._write(
            {"w": {"dtype": "U8", "shape": [len(data)], "data_offsets": [0, len(data)]}}, data
        )
        self.assertTrue(safetensors_damaged(path))

    def test_truncated_file_is_damaged(self):
        from ruinedfooocus.backends.comfy.workflow_runner import safetensors_damaged

        path = self._write(
            {"w": {"dtype": "U8", "shape": [100000], "data_offsets": [0, 100000]}}, b"x" * 500
        )
        self.assertTrue(safetensors_damaged(path))
