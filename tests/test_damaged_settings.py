"""A damaged settings file or a broken web answer never stops RF with a JSON error."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from requests.exceptions import RequestException

from ruinedfooocus.core.config_io import answer_json, load_json
from ruinedfooocus.features.models.resolutions import ResolutionSettings


class DamagedFileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.file = Path(folder.name) / "sizes.json"

    def load(self):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            return load_json(self.file, {}), said.getvalue()

    def test_good_and_missing_files(self):
        self.assertEqual(self.load(), ({}, ""))
        self.file.write_text('{"a": 1}', encoding="utf-8")
        self.assertEqual(self.load(), ({"a": 1}, ""))

    def test_a_damaged_file_is_kept_aside(self):
        for content in (b"", b"\x00" * 64, b'{"a": 1', b"[1, 2]", b"\xff\xfe\x00"):
            with self.subTest(content):
                self.file.write_bytes(content)
                data, said = self.load()
                self.assertEqual(data, {})
                self.assertIn("damaged", said)
                self.assertFalse(self.file.exists())
                kept = next(self.file.parent.glob("sizes.json.damaged-*"))
                self.assertEqual(kept.read_bytes(), content)
                kept.unlink()

    def test_rf_starts_with_a_damaged_size_list(self):
        self.file.write_text('{"broken', encoding="utf-8")
        with (
            patch.object(ResolutionSettings, "RESOLUTIONS_FILE", self.file),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertTrue(ResolutionSettings().base_ratios)


class BrokenAnswerTests(unittest.TestCase):
    def test_an_empty_answer_names_its_sender(self):
        import requests

        reply = requests.Response()
        reply._content = b""
        with self.assertRaisesRegex(RequestException, "GitHub sent an unreadable answer"):
            answer_json(reply, "GitHub")
        reply = requests.Response()
        reply._content = b'{"tag_name": "b1"}'
        self.assertEqual(answer_json(reply, "GitHub"), {"tag_name": "b1"})


if __name__ == "__main__":
    unittest.main()
