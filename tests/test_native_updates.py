"""ComfyUI updates: only a real fault rejects one, and a wrong rejection is forgotten."""

import unittest

from ruinedfooocus.packaging import native_channels as channels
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


if __name__ == "__main__":
    unittest.main()
