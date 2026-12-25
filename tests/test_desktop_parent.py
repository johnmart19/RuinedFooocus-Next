"""The backend's side of the desktop app's life: it ends with the app, and moves off a port
that was taken while it started."""

import socket
import subprocess
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.app import desktop_parent, startup_port


class DesktopParentTests(unittest.TestCase):
    def test_it_ends_with_the_app_and_not_before(self):
        app = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        ended = threading.Event()
        with patch.object(desktop_parent, "os", SimpleNamespace(name="posix")):
            thread = desktop_parent.watch(
                {"RF_DESKTOP_PID": str(app.pid)}, end=ended.set, every=0.05
            )
            self.assertFalse(ended.wait(0.4))
            app.kill()
            app.communicate()
            self.assertTrue(ended.wait(10))
            thread.join(5)
            # Gone before the backend was up.
            ended.clear()
            desktop_parent.watch({"RF_DESKTOP_PID": str(app.pid)}, end=ended.set, every=0.05)
            self.assertTrue(ended.wait(10))

    def test_a_start_without_the_app_watches_nothing(self):
        with patch.object(desktop_parent, "os", SimpleNamespace(name="posix")):
            self.assertIsNone(desktop_parent.watch({}))
            self.assertIsNone(desktop_parent.watch({"RF_DESKTOP_PID": "x"}))


class DesktopPortTests(unittest.TestCase):
    def test_a_port_taken_meanwhile_is_replaced_without_a_question(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            port = other.getsockname()[1]
            args = SimpleNamespace(port=port, listen=None, api=False)
            with (
                patch.dict("os.environ", {"RF_DESKTOP": "1"}),
                patch("builtins.input", side_effect=AssertionError("asked")),
            ):
                startup_port.configure_port(args)
        self.assertNotEqual(args.port, port)


if __name__ == "__main__":
    unittest.main()
