"""A package RF does not install cannot block startup through `pip check`."""

import subprocess
import unittest
from types import SimpleNamespace

from ruinedfooocus.packaging.package_plan import check_consistency

LEFTOVER = "gradio 6.33.0 has requirement tomlkit<0.15.0,>=0.12.0, but you have tomlkit 0.15.3.\n"
OWN = "transformers 5.27.1 has requirement tokenizers<0.23, but you have tokenizers 0.24.\n"


def plan(*names):
    return SimpleNamespace(artifacts=[SimpleNamespace(name=name) for name in names])


def runner(report):
    def run(args, **_):
        return SimpleNamespace(returncode=1 if report else 0, stdout=report, stderr="", args=args)

    return run


class PackageCheckTests(unittest.TestCase):
    def test_a_leftover_package_is_reported_not_fatal(self):
        check_consistency("python", plan("tomlkit", "transformers"), runner(LEFTOVER))

    def test_a_broken_rf_package_still_fails(self):
        with self.assertRaises(subprocess.CalledProcessError):
            check_consistency("python", plan("tomlkit", "transformers"), runner(LEFTOVER + OWN))

    def test_a_clean_environment_passes(self):
        check_consistency("python", plan("transformers"), runner(""))


class WindowsPortableTests(unittest.TestCase):
    def test_build_windows_portable_bundles_desktop_exe_when_supplied(self):
        import json
        import tempfile
        import zipfile
        from pathlib import Path
        from unittest.mock import patch

        from ruinedfooocus.packaging import distribution

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runtime = root / "runtime"
            (runtime / "Lib" / "site-packages" / "pip").mkdir(parents=True)
            (runtime / "python.exe").write_bytes(b"py")

            fake_exe = root / "ruinedfooocus.exe"
            fake_exe.write_bytes(b"MZ-tauri")
            out_zip = root / "portable.zip"

            excluded = []

            def fake_source_archive(_root, dest, _ref="HEAD", *, exclude=()):
                excluded.extend(exclude)
                with zipfile.ZipFile(dest, "w") as zf:
                    zf.writestr("launch.py", "print('ok')\n")
                return {"kind": "source-archive", "source_commit": "abc123"}

            with patch.object(
                distribution, "build_source_archive", side_effect=fake_source_archive
            ):
                manifest = distribution.build_windows_portable(
                    root,
                    out_zip,
                    runtime,
                    {"version": "3.12.10"},
                    desktop_exe=fake_exe,
                )

            self.assertTrue(manifest["desktop_app_bundled"])
            self.assertEqual(manifest["desktop_exe"], "RuinedFooocus.exe")
            # Users get no developer folders.
            self.assertEqual(set(excluded), {"tests", "tools", ".github"})
            with zipfile.ZipFile(out_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("RuinedFooocus/RuinedFooocus.exe", names)
                self.assertIn("RuinedFooocus/python/python.exe", names)
                self.assertIn("RuinedFooocus/launch.py", names)
                parsed = json.loads(zf.read("RuinedFooocus/distribution.json").decode("utf-8"))
                self.assertTrue(parsed["desktop_app_bundled"])
                self.assertEqual(parsed["desktop_exe"], "RuinedFooocus.exe")

            missing_exe = root / "missing.exe"
            with self.assertRaisesRegex(ValueError, "desktop app executable"):
                distribution.build_windows_portable(
                    root,
                    root / "fail.zip",
                    runtime,
                    {"version": "3.12.10"},
                    desktop_exe=missing_exe,
                )
