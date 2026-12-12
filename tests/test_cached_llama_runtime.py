"""Installed native runtime selection with inert receipts; no native execution."""

from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.backends.llama import llama_installer as installer
from ruinedfooocus.packaging import hardware_inventory


class InstalledRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, LLAMA_SERVER=""))
        self.enterContext(patch.object(installer.platform, "system", return_value="Windows"))
        self.enterContext(patch.object(installer.platform, "machine", return_value="AMD64"))
        self.skip = self.enterContext(
            patch.object(installer, "skip_dependency_install", return_value=True)
        )
        self.enterContext(
            patch.object(
                installer,
                "package_directory",
                side_effect=lambda package, version=installer.VERSION: (
                    self.root
                    / "repositories"
                    / "llama.cpp"
                    / version
                    / package.removesuffix(".zip").removesuffix(".tar.gz")
                ),
            )
        )
        self.network = self.enterContext(patch.object(installer.requests, "get"))
        self.native = self.enterContext(patch.object(installer.subprocess, "run"))
        self.addCleanup(self.network.assert_not_called)
        self.addCleanup(self.native.assert_not_called)

    def bundle(
        self, version=installer.VERSION, backend="Vulkan", system="Windows", machine="AMD64"
    ):
        package = installer.package_name(
            system, machine, backend != "CPU", backend=backend, version=version
        )
        directory = installer.package_directory(package, version=version)
        directory.mkdir(parents=True)
        executable = directory / ("llama-server.exe" if system == "Windows" else "llama-server")
        executable.write_bytes(b"inert native fixture")
        saved = installer._runtime_manifest(directory, package, version=version)
        saved["archives"] = installer._pinned_archives(package, version) or [
            {
                "name": package,
                "url": f"https://github.com/ggml-org/llama.cpp/releases/download/{version}/{package}",
                "sha256": "a" * 64,
            }
        ]
        self.receipt(directory, saved)
        return directory, executable, saved

    @staticmethod
    def receipt(directory, saved):
        (directory / "rf-runtime.json").write_text(json.dumps(saved), encoding="utf-8")

    def load(self, backend="Vulkan", **kwargs):
        return installer.server_path(backend != "CPU", backend, **kwargs)

    def inventory(self):
        return hardware_inventory.llama_cached_servers("Windows", "AMD64")

    def test_current_pin_loads_and_inventory_agrees(self):
        _, executable, _ = self.bundle()
        self.assertEqual(self.load(), executable.resolve())
        self.assertEqual(self.inventory()["Vulkan"], str(executable.resolve()))

    def test_superseded_build_is_never_reused(self):
        # A synthetic older tag stands in for any build before the current pin.
        self.bundle("b1")
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.load()
        self.assertNotIn("Vulkan", self.inventory())

    def test_online_acquisition_installs_the_current_pin(self):
        self.bundle("b1")
        self.skip.return_value = False
        with patch.object(installer, "_install_server", return_value=Path("new-pin")) as install:
            self.assertEqual(self.load(), Path("new-pin"))
        self.assertEqual(install.call_args.kwargs["version"], installer.VERSION)

    def test_corrupt_or_incomplete_current_pin_is_rejected(self):
        directory, executable, _ = self.bundle()
        executable.write_bytes(b"tampered")
        with self.assertRaisesRegex(RuntimeError, "unverified"):
            self.load()
        executable.unlink()
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.load()
        self.assertNotIn("Vulkan", self.inventory())
        self.assertTrue(directory.is_dir())

    def test_custom_runtime_keeps_precedence(self):
        self.bundle()
        custom = self.root / "custom.exe"
        custom.write_bytes(b"explicit external runtime")
        with patch.dict(os.environ, LLAMA_SERVER=str(custom)):
            self.assertEqual(self.load(), custom.resolve())

    def test_cancelled_integrity_verification_propagates(self):
        self.bundle()
        checks = 0

        def cancelled():
            nonlocal checks
            checks += 1
            if checks == 3:
                raise CancelledError()

        with self.assertRaises(CancelledError):
            self.load(check_cancelled=cancelled)
        self.assertEqual(checks, 3)


if __name__ == "__main__":
    unittest.main()
