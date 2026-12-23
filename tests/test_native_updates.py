"""ComfyUI updates: only a real fault rejects one, and a wrong rejection is forgotten."""

from pathlib import Path
import tempfile
import unittest
from unittest import mock

from ruinedfooocus.packaging import native_channels as channels
from ruinedfooocus.packaging import package_plan
from ruinedfooocus.packaging.native_sources import required_builtin_nodes

REPOS = [{"name": "ComfyUI", "hash": "pin"}]
OWN = "ComfyUI import check failed: missing nodes: RFFaceDetail, RFTiledModel"
REAL = "ComfyUI import check failed: missing nodes: KSampler, RFFaceDetail"


class NativeUpdateTests(unittest.TestCase):
    def target(self, reason):
        state = {"repos": {"ComfyUI": {"last_good": "old", "rejected": {"new": reason}}}}
        plan = channels.plan(REPOS, "stable", state, lambda _: channels.Target("new", "v2"))
        return plan["ComfyUI"].revision

    def test_rfs_own_nodes_are_not_expected_in_comfyui(self):
        names = required_builtin_nodes()
        self.assertIn("KSampler", names)
        self.assertEqual([name for name in names if name.startswith("RF")], [])

    def test_an_update_rejected_for_rfs_own_nodes_is_tried_again(self):
        self.assertEqual(self.target(OWN), "new")

    def test_an_update_with_a_real_fault_stays_rejected(self):
        self.assertEqual(self.target(REAL), "old")
        self.assertEqual(self.target("ComfyUI import check failed: boom"), "old")

    def test_a_revision_that_works_after_all_is_no_longer_listed_as_rejected(self):
        state = {"repos": {"ComfyUI": {"rejected": {"new": OWN}}}}
        targets = {"ComfyUI": channels.Target("new", "v2")}
        entry = channels.record(state, "stable", targets, ok=True)["repos"]["ComfyUI"]
        self.assertEqual((entry["last_good"], entry["rejected"]), ("new", {}))

    def test_an_update_keeps_the_versions_the_api_was_tested_with(self):
        class Planned(Exception):
            pass

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, text in (
                ("repositories/ComfyUI/requirements.txt", "aiohttp\n"),
                ("pip/modules.txt", "pillow\n"),
                ("requirements_api_versions.txt", "httpx2==2.18.1\n"),
            ):
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text(text, encoding="utf-8", newline="\n")
            with (
                mock.patch.object(
                    package_plan.subprocess, "check_output", side_effect=["rev\n", b"aiohttp\n"]
                ),
                mock.patch.object(package_plan, "resolve_packages", side_effect=Planned) as resolve,
                self.assertRaises(Planned),
            ):
                package_plan.bootstrap_plan(root, "rev", "cpu", [], candidate=None)
        asked = [line for layer in resolve.call_args.args[0] for line in layer.requirements]
        self.assertIn("httpx2==2.18.1", asked)


if __name__ == "__main__":
    unittest.main()
