"""--debug writes everything to a file, without keys, and leaves the console alone."""

import io
import logging
import tempfile
import threading
import unittest
import warnings
from pathlib import Path

from ruinedfooocus.app import debug_log


class DebugLogTests(unittest.TestCase):
    def setUp(self):
        import faulthandler

        root, hook = logging.getLogger(), threading.excepthook
        level, handlers = root.level, list(root.handlers)
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.folder = Path(folder.name)
        self.console = io.StringIO()
        root.handlers[:] = [logging.StreamHandler(self.console)]
        root.setLevel(logging.WARNING)
        filters = warnings.filters[:]

        def restore():
            faulthandler.disable()
            for handler in root.handlers:
                handler.close()
            root.handlers[:] = handlers
            root.setLevel(level)
            threading.excepthook = hook
            logging.captureWarnings(False)
            warnings.filters[:] = filters
            folder.cleanup()

        self.addCleanup(restore)

    def test_the_file_has_everything_and_the_console_only_warnings(self):
        path = debug_log.start(self.folder)
        logging.debug("a detail")
        logging.warning("a warning")
        thread = threading.Thread(target=lambda: 1 / 0, name="worker")
        thread.start()
        thread.join()
        text = path.read_text(encoding="utf-8")
        for part in ("a detail", "a warning", "Thread worker ended", "ZeroDivisionError"):
            self.assertIn(part, text)
        self.assertNotIn("a detail", self.console.getvalue())
        self.assertIn("a warning", self.console.getvalue())

    def test_keys_are_blacked_out(self):
        for text in (
            "GET /api?token=abc123def&x=1",
            "Authorization: Bearer abc123def",
            '{"api_key": "abc123def"}',
            "using hf_abc123defghij",
        ):
            self.assertNotIn("abc123def", debug_log.without_secrets(text))
        self.assertEqual(debug_log.without_secrets("Loading anima"), "Loading anima")

    def test_only_the_newest_logs_are_kept(self):
        for number in range(8):
            (self.folder / f"debug-2026-01-0{number}_00-00-00.log").write_text("old")
        debug_log.start(self.folder)
        kept = sorted(path.name for path in self.folder.glob("*.log"))
        self.assertEqual(len(kept), debug_log.KEPT)
        self.assertNotIn("debug-2026-01-00_00-00-00.log", kept)


if __name__ == "__main__":
    unittest.main()
