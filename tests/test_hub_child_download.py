"""Hugging Face downloads run in a child process that Pause and Stop end at once."""

import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import CancelledError
from pathlib import Path
from unittest import mock

from tqdm import tqdm

from ruinedfooocus.core import hub_download

FOREVER = "import time,sys\nn=0\nwhile True:\n    n+=1000\n    print(f'P bar {n} 10000000', flush=True)\n    time.sleep(0.05)\n"


def _fake_child(script):
    real = subprocess.Popen

    def popen(args, **kwargs):
        return real([sys.executable, "-c", script], **{**kwargs, "cwd": None})

    return mock.patch.object(subprocess, "Popen", side_effect=popen)


class Progress(tqdm):
    seen = []

    def update(self, amount=1):
        result = super().update(amount)
        Progress.seen.append(self.n)
        return result


class ChildDownloadTests(unittest.TestCase):
    def test_stop_ends_a_running_child(self):
        cancelled = threading.Event()
        threading.Timer(0.6, cancelled.set).start()
        Progress.seen = []
        started = time.monotonic()
        with _fake_child(FOREVER), self.assertRaises(CancelledError):
            hub_download._download_in_child(
                "a/b", "f.bin", "0" * 40, tempfile.mkdtemp(), Progress, cancelled
            )
        self.assertLess(time.monotonic() - started, 3)
        self.assertTrue(Progress.seen, "progress lines reached the bars")

    def test_finished_child_returns_its_file(self):
        target = Path(tempfile.mkdtemp()) / "f.bin"
        target.write_bytes(b"x")
        script = f"print('P bar 1 1', flush=True)\nprint('D {target.as_posix()}', flush=True)\n"
        with _fake_child(script):
            path = hub_download._download_in_child(
                "a/b", "f.bin", "0" * 40, target.parent, Progress, threading.Event()
            )
        self.assertEqual(Path(path), target)

    def test_access_error_names_the_licence(self):
        script = "import json\nprint('E ' + json.dumps({'status': 403, 'message': 'gated'}), flush=True)\n"
        with _fake_child(script), self.assertRaisesRegex(RuntimeError, "licence"):
            hub_download._download_in_child(
                "a/b", "f.bin", "0" * 40, tempfile.mkdtemp(), Progress, threading.Event()
            )


if __name__ == "__main__":
    unittest.main()
