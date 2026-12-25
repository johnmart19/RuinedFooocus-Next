"""One new version of a small library must not fetch PyTorch and ROCm again."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ruinedfooocus.packaging import package_plan

INSTALLED = {"versions": {"torch": "2.15.0+rocm10.2.0", "rocm": "10.2.0"}}


class SmallUpdateTests(unittest.TestCase):
    def update(self, outdated, resolved, new_problem=""):
        """(whether it was enough, the pip commands that ran, the limits pip got)"""
        ran, limits = [], []

        def runner(command, **_options):
            ran.append(command[3])
            if "--dry-run" in command:
                limits.append(Path(command[command.index("--constraint") + 1]).read_text())
                entries = [
                    {
                        "metadata": {"name": name, "version": "2.0"},
                        "download_info": {
                            "url": f"https://files.example/{name}-2.0-py3-none-any.whl",
                            "archive_info": {"hashes": {"sha256": "a" * 64}},
                        },
                    }
                    for name in resolved
                ]
                report = Path(command[command.index("--report") + 1])
                report.write_text(json.dumps({"install": entries}))
            said = new_problem if command[3] == "check" and ran.count("check") == 2 else ""
            return SimpleNamespace(returncode=0, stdout=said)

        with tempfile.TemporaryDirectory() as folder:
            core, own = Path(folder, "core.txt"), Path(folder, "own.txt")
            core.write_text("torch\nnumpy>=1.25\n")
            own.write_text("imageio==2.0\nav==18.1\n")
            with (
                patch(
                    "ruinedfooocus.packaging.launch_util.requirement_is_met",
                    side_effect=lambda requirement: requirement.name not in outdated,
                ),
                patch(
                    "ruinedfooocus.packaging.install_lock.installation_lock",
                    return_value=tempfile.TemporaryDirectory(),
                ),
            ):
                enough = package_plan.update_outdated((core, own), INSTALLED, runner=runner)
        return enough, ran, "".join(limits)

    def test_only_the_outdated_library_is_fetched(self):
        enough, ran, limits = self.update({"imageio"}, ["imageio"])
        self.assertTrue(enough)
        self.assertEqual(ran, ["install", "check", "download", "install", "check"])
        self.assertIn("torch==2.15.0+rocm10.2.0", limits)

    def test_what_touches_pytorch_is_left_to_the_full_plan(self):
        self.assertEqual(self.update({"torch"}, [])[:2], (False, []))
        # A library that wants another ROCm: nothing is installed.
        self.assertEqual(self.update({"av"}, ["av", "rocm-sdk-core"])[:2], (False, ["install"]))

    def test_a_library_that_breaks_another_is_not_the_end(self):
        self.assertFalse(self.update({"av"}, ["av"], "x 1 requires av<18, you have av 18.1.")[0])

    def test_a_failed_download_goes_on_with_the_full_plan(self):
        def fail(command, **_options):
            raise subprocess.CalledProcessError(1, command)

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder, "a.txt")
            file.write_text("surely-not-installed-anywhere\n")
            self.assertFalse(package_plan.update_outdated((file,), INSTALLED, runner=fail))


if __name__ == "__main__":
    unittest.main()
