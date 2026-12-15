import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ruinedfooocus.packaging import wsl_rocm


class WslRocmOptInTests(unittest.TestCase):
    def setUp(self):
        self.marker = Path(tempfile.mkdtemp()) / wsl_rocm.MARKER
        self.args = SimpleNamespace(rocm10=False)

    def ask(self, answer):
        return lambda _question: answer

    def test_explicit_choices_count(self):
        self.assertTrue(
            wsl_rocm.accepted(SimpleNamespace(rocm10=True), marker=self.marker, interactive=False)
        )
        self.assertTrue(
            wsl_rocm.accepted(
                self.args,
                marker=self.marker,
                environ={"TORCH_PLATFORM": "rocm10.2"},
                interactive=False,
            )
        )

    def test_terminal_yes_is_remembered(self):
        self.assertTrue(
            wsl_rocm.accepted(
                self.args, marker=self.marker, environ={}, ask=self.ask("y"), interactive=True
            )
        )
        self.assertTrue(self.marker.exists())
        self.assertTrue(
            wsl_rocm.accepted(self.args, marker=self.marker, environ={}, interactive=False)
        )

    def test_no_and_no_terminal_refuse(self):
        self.assertFalse(
            wsl_rocm.accepted(
                self.args, marker=self.marker, environ={}, ask=self.ask("n"), interactive=True
            )
        )
        self.assertFalse(self.marker.exists())
        self.assertFalse(
            wsl_rocm.accepted(self.args, marker=self.marker, environ={}, interactive=False)
        )


if __name__ == "__main__":
    unittest.main()
