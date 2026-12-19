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
            for tag in ("b12000", "b12977", "b13368", "b14000"):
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
                patch.object(llama_update.installer, "VERSION", "b13368"),
                patch("psutil.process_iter", return_value=[Process(running)]),
            ):
                removed = llama_update.prune_unused_builds(root)
            self.assertEqual(removed, ["b12977"])
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["b12000", "b13368", "b14000", "rocm-10.0", "selected"],
            )


if __name__ == "__main__":
    unittest.main()
