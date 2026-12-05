"""The two startup paths share one wheel-only bootstrap lock."""

from pathlib import Path
import unittest
from unittest.mock import patch

from ruinedfooocus.packaging import bootstrap_lock

ROOT = Path(__file__).resolve().parents[1]


class EarlyBootstrapLockTests(unittest.TestCase):
    def test_lock_includes_pinned_pip_and_transitive_wheels(self):
        lock = (ROOT / "requirements_versions.txt").read_text(encoding="utf-8")
        self.assertIn("--require-hashes", lock)
        self.assertIn("--only-binary=:all:", lock)
        packages = [
            line.replace(" \\\n", " ").splitlines()[0]
            for line in lock.split("\n\n")
            if "==" in line
        ]
        self.assertEqual(
            {line.split("==")[0] for line in packages},
            {
                "pip",
                "wheel",
                "packaging",
                "pygit2",
                "setuptools",
                "torchruntime",
                "cffi",
                "pycparser",
            },
        )
        for line in packages:
            self.assertRegex(line, r"==\d[^ ]*.*--hash=sha256:[0-9a-f]{64}")

    def test_can_use_only_the_verified_local_wheelhouse(self):
        wheelhouse = ROOT / "tmp" / "fixture-wheels"
        with patch.object(bootstrap_lock.subprocess, "run") as run:
            bootstrap_lock.install_bootstrap(ROOT, force=True, wheelhouse=wheelhouse)
        command = run.call_args.args[0]
        self.assertIn("--require-hashes", command)
        self.assertIn("--only-binary=:all:", command)
        self.assertIn("--force-reinstall", command)
        self.assertIn("--no-index", command)
        self.assertNotIn("--index-url", command)
        self.assertEqual(command[command.index("--find-links") + 1], str(wheelhouse))
        self.assertTrue(run.call_args.kwargs["check"])

    def test_online_source_is_explicit_and_config_is_disabled(self):
        with patch.object(bootstrap_lock.subprocess, "run") as run:
            bootstrap_lock.install_bootstrap(ROOT)
        download, install = run.call_args_list
        command = download.args[0]
        self.assertIn("--isolated", command)
        self.assertIn("--no-deps", command)
        self.assertIn("download", command)
        self.assertEqual(command[command.index("--index-url") + 1], "https://pypi.org/simple")
        offline = install.args[0]
        self.assertIn("--no-index", offline)
        self.assertIn("--require-hashes", offline)
        self.assertNotIn("--index-url", offline)
        self.assertEqual(
            offline[offline.index("--find-links") + 1], command[command.index("--dest") + 1]
        )
        for invocation in (download, install):
            self.assertEqual(invocation.kwargs["env"]["PIP_CONFIG_FILE"], bootstrap_lock.os.devnull)

    def test_failed_acquisition_cannot_start_install(self):
        import subprocess

        error = subprocess.CalledProcessError(1, ["pip", "download"])
        with patch.object(bootstrap_lock.subprocess, "run", side_effect=error) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                bootstrap_lock.install_bootstrap(ROOT)
        self.assertEqual(run.call_count, 1)
        self.assertIn("download", run.call_args.args[0])
