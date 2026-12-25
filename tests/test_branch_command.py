"""The #!branch command changes the files and the branch together, or nothing."""

import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pygit2


class BranchCommandTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.repo = pygit2.init_repository(self.root, initial_head="main")
        self.commit("main\n")
        dev = self.repo.create_branch("dev", self.repo.head.peel())
        self.repo.checkout(dev)
        self.commit("dev\n")
        self.repo.checkout(self.repo.lookup_branch("main"))

    def commit(self, text):
        (self.root / "code.txt").write_text(text, encoding="utf-8")
        self.repo.index.add("code.txt")
        self.repo.index.write()
        who = pygit2.Signature("Test", "test@example.com")
        parents = [] if self.repo.head_is_unborn else [self.repo.head.target]
        self.repo.create_commit("HEAD", who, who, "x", self.repo.index.write_tree(), parents)

    def switch(self):
        # The worker and the sampler need ComfyUI; this command uses neither.
        stubs = {
            "ruinedfooocus.app.async_worker": SimpleNamespace(add_result=lambda *_args: None),
            "comfy": SimpleNamespace(),
            "comfy.samplers": SimpleNamespace(KSampler=None),
        }
        before = os.getcwd()
        os.chdir(self.root)
        try:
            with patch.dict(sys.modules, stubs), patch("traceback.print_exc"):
                from ruinedfooocus.features.automation import hashbang_pipeline

                hashbang_pipeline.pipeline().process({"task_id": 0, "prompt": "#!branch\ndev"})
        finally:
            os.chdir(before)
        repo = pygit2.Repository(self.root)
        return repo.head.shorthand, (self.root / "code.txt").read_text("utf-8"), repo.status()

    def test_files_and_branch_change_together(self):
        self.assertEqual(self.switch(), ("dev", "dev\n", {}))

    def test_changed_files_are_kept(self):
        (self.root / "code.txt").write_text("mine\n", encoding="utf-8")
        branch, text, _ = self.switch()
        self.assertEqual((branch, text), ("main", "mine\n"))


if __name__ == "__main__":
    unittest.main()
