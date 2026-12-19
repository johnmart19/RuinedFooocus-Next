"""build_desktop names the Visual Studio C++ Build Tools when Rust cannot link."""

import importlib.util
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("build_desktop", ROOT / "tools" / "build_desktop.py")
build_desktop = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_desktop)


class MsvcDetectionTests(unittest.TestCase):
    def test_missing_vswhere_means_no_build_tools(self):
        self.assertFalse(build_desktop.msvc_installed(Path("does-not-exist") / "vswhere.exe"))

    def test_vswhere_answer_decides(self):
        with tempfile.TemporaryDirectory() as tmp:
            vswhere = Path(tmp) / "vswhere.exe"
            vswhere.write_bytes(b"")
            calls = []

            def run(command, **options):
                calls.append(command)
                return subprocess.CompletedProcess(command, 0, answer, "")

            answer = "C:\\BuildTools\n"
            self.assertTrue(build_desktop.msvc_installed(vswhere, run=run))
            self.assertIn(build_desktop.VC_TOOLS, calls[0])
            answer = ""
            self.assertFalse(build_desktop.msvc_installed(vswhere, run=run))


if __name__ == "__main__":
    unittest.main()
