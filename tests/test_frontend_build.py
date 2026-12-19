"""The launcher builds the browser UI (frontend/dist) when a source checkout lacks it."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.packaging import frontend_build


def _frontend(root: Path) -> Path:
    frontend = root / "frontend"
    (frontend / "src").mkdir(parents=True)
    (frontend / "package.json").write_text("{}", encoding="utf-8")
    (frontend / "package-lock.json").write_text("{}", encoding="utf-8")
    (frontend / "src" / "main.tsx").write_text("export {}", encoding="utf-8")
    return frontend


def _fake_build(calls):
    def run(command, cwd, check):
        calls.append(command[1:])
        if command[1:] == ["run", "build"]:
            (Path(cwd) / "dist").mkdir(exist_ok=True)
            (Path(cwd) / "dist" / "index.html").write_text("<html>", encoding="utf-8")
            (Path(cwd) / "tsconfig.tsbuildinfo").write_text("x", encoding="utf-8")
        else:
            (Path(cwd) / "node_modules").mkdir(exist_ok=True)

    return run


class FrontendBuildTests(unittest.TestCase):
    def test_missing_dist_is_built_once_then_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend = _frontend(Path(tmp))
            calls = []
            with patch.object(frontend_build, "_npm", return_value="npm"):
                self.assertTrue(
                    frontend_build.ensure_frontend(frontend, offline=False, run=_fake_build(calls))
                )
                self.assertEqual(calls, [["ci", "--no-audit", "--no-fund"], ["run", "build"]])
                # The build's own tsbuildinfo does not count as a source change.
                self.assertIsNone(frontend_build.build_needed(frontend))
                calls.clear()
                frontend_build.ensure_frontend(frontend, offline=False, run=_fake_build(calls))
                self.assertEqual(calls, [])

    def test_changed_sources_rebuild_without_reinstalling_packages(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend = _frontend(Path(tmp))
            calls = []
            with patch.object(frontend_build, "_npm", return_value="npm"):
                frontend_build.ensure_frontend(frontend, offline=False, run=_fake_build(calls))
                (frontend / "src" / "main.tsx").write_text("export const a = 1", encoding="utf-8")
                self.assertEqual(frontend_build.build_needed(frontend), "outdated")
                calls.clear()
                frontend_build.ensure_frontend(frontend, offline=False, run=_fake_build(calls))
            self.assertEqual(calls, [["run", "build"]])

    def test_without_npm_or_offline_nothing_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend = _frontend(Path(tmp))
            calls = []
            with patch.object(frontend_build, "_npm", return_value=None):
                self.assertFalse(
                    frontend_build.ensure_frontend(frontend, offline=False, run=_fake_build(calls))
                )
            self.assertFalse(
                frontend_build.ensure_frontend(frontend, offline=True, run=_fake_build(calls))
            )
            self.assertEqual(calls, [])

    def test_unstamped_developer_build_and_installed_app_are_left_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            frontend = _frontend(Path(tmp))
            (frontend / "dist").mkdir()
            (frontend / "dist" / "index.html").write_text("<html>", encoding="utf-8")
            self.assertIsNone(frontend_build.build_needed(frontend))
            self.assertIsNone(frontend_build.build_needed(Path(tmp) / "no-frontend"))


if __name__ == "__main__":
    unittest.main()
