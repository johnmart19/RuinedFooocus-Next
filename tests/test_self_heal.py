"""Startup repairs packages a crash or power cut left damaged."""

import base64
import hashlib
from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.packaging import self_heal


def install(root, name, files):
    """A fake installed distribution with pip's RECORD for ``files``."""
    rows = []
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{relative},sha256={digest},{len(data)}")
    info = root / f"{name}-1.0.dist-info"
    info.mkdir()
    rows.append(f"{info.name}/RECORD,,")
    (info / "RECORD").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return info


class SelfHealTests(unittest.TestCase):
    def test_damaged_packages_and_leftovers_are_found_and_removed(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            good = install(root, "good", {"good/__init__.py": b"x = 1\n"})
            bad = install(root, "bad", {"bad/__init__.py": b"y = 2\n", "bad/core.py": b"z\n"})
            (root / "bad" / "core.py").write_bytes(b"\x00" * 8)  # zero-filled by a power cut
            (root / "~nnxruntime").mkdir()

            leftovers, broken = self_heal.damaged(root)
            self.assertEqual([path.name for path in leftovers], ["~nnxruntime"])
            self.assertEqual(broken, [bad])

            installed = []

            def reinstall(name, version):
                installed.append((name, version))
                return True

            quiet = dict(log=lambda *a, **k: None, root=root, install=reinstall)
            # Everything was reinstalled directly: no full repair needed.
            self.assertEqual(self_heal.heal(**quiet), [])
            # The damaged package is reinstalled at its own version.
            self.assertEqual(installed, [("bad", "1.0")])
            self.assertFalse((root / "~nnxruntime").exists())
            self.assertFalse(bad.exists())
            self.assertFalse((root / "bad" / "core.py").exists())
            self.assertTrue(good.exists() and (root / "good" / "__init__.py").exists())
            # Nothing left to repair.
            self.assertIsNone(self_heal.heal(**quiet))

    def test_an_unreadable_record_marks_the_package_damaged(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            info = install(root, "pkg", {"pkg/__init__.py": b"a\n"})
            (info / "RECORD").write_bytes(b"\x00\x00")
            self.assertEqual(self_heal.damaged(root)[1], [info])
