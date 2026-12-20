"""Old llama.cpp builds go once no backend selects them."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.backends.llama import llama_update


class PruneBuildTests(unittest.TestCase):
    def test_only_unselected_unused_builds_are_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for tag in ("b12000", "b12977", "b13559", "b14000"):
                (root / tag / "pkg").mkdir(parents=True)
            (root / "rocm-10.0").mkdir()
            (root / "selected").mkdir()
            (root / "selected" / "Windows-amd64-Vulkan.json").write_text(
                json.dumps({"tag": "b14000"}), encoding="utf-8"
            )
            running = root / "b12000" / "pkg" / "llama-server.exe"
            running.write_bytes(b"x")

            class Process:
                def __init__(self, exe):
                    self.info = {"exe": str(exe)}

            with (
                patch.object(llama_update.installer, "VERSION", "b13559"),
                patch("psutil.process_iter", return_value=[Process(running)]),
            ):
                removed = llama_update.prune_unused_builds(root)
            self.assertEqual(removed, ["b12977"])
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["b12000", "b13559", "b14000", "rocm-10.0", "selected"],
            )

    def test_an_update_check_note_does_not_keep_an_old_build(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "b12000" / "pkg").mkdir(parents=True)
            (root / "selected").mkdir()
            (root / "selected" / "Windows-amd64-Vulkan.checked.json").write_text(
                json.dumps({"tag": "b12000", "checked_at": 1}), encoding="utf-8"
            )
            with patch("psutil.process_iter", return_value=[]):
                self.assertEqual(llama_update.prune_unused_builds(root), ["b12000"])

    def test_linux_keeps_its_rocm_build(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for tag in ("b12000", llama_update.installer.LINUX_ROCM_VERSION):
                (root / tag / "pkg").mkdir(parents=True)
            with (
                patch("platform.system", return_value="Linux"),
                patch("psutil.process_iter", return_value=[]),
            ):
                removed = llama_update.prune_unused_builds(root)
            self.assertEqual(removed, ["b12000"])


class PinnedVersionTests(unittest.TestCase):
    def test_only_linux_rocm_uses_its_own_build(self):
        installer = llama_update.installer
        self.assertEqual(installer.pinned_version("Linux", "ROCm"), installer.LINUX_ROCM_VERSION)
        for system, backend in (("Windows", "ROCm"), ("Linux", "Vulkan"), ("Linux", "Auto")):
            self.assertEqual(installer.pinned_version(system, backend), installer.VERSION)

    def test_every_pinned_package_is_in_its_saved_release(self):
        import json

        installer = llama_update.installer
        releases = Path(installer.__file__).with_name("releases")
        for system, machine, backend in (
            ("Windows", "AMD64", "Vulkan"),
            ("Windows", "AMD64", "ROCm"),
            ("Linux", "x86_64", "Vulkan"),
            ("Linux", "x86_64", "ROCm"),
        ):
            version, package, _ = installer.runtime_package(system, machine, True, backend)
            release = json.loads((releases / f"{version}.json").read_text(encoding="utf-8"))
            self.assertIn(package, [asset["name"] for asset in release["assets"]])


if __name__ == "__main__":
    unittest.main()
