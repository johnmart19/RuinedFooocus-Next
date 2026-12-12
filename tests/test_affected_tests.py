"""The affected-test selector finds the tests that name changed code or resources."""

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import affected_tests as selector  # noqa: E402


class AffectedTestsTests(unittest.TestCase):
    def run_with(self, changed, tests):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, source in tests.items():
                (root / name).write_text(source, encoding="utf-8")
            with (
                patch.object(selector, "TESTS", root),
                patch.object(selector, "changed_files", return_value=changed),
            ):
                return selector.affected("base")[1]

    def test_module_path_import_resource_and_changed_tests_are_selected(self):
        tests = {
            "test_dotted.py": "import ruinedfooocus.features.generation.native_sampling",
            "test_from.py": "from ruinedfooocus.features.generation import x, native_sampling as n",
            "test_path.py": 'ROOT / "ruinedfooocus/features/generation/native_sampling.py"',
            "test_resource.py": 'resource_path("defaults", "image", "native-ideogram46.json")',
            "test_unrelated.py": "from ruinedfooocus.features.generation import image_pipeline",
            "test_changed.py": "pass",
        }
        selected = self.run_with(
            [
                "ruinedfooocus/features/generation/native_sampling.py",
                "ruinedfooocus/resources/defaults/image/native-ideogram46.json",
                "tests/test_changed.py",
            ],
            tests,
        )
        self.assertEqual(
            selected,
            [
                "test_changed.py",
                "test_dotted.py",
                "test_from.py",
                "test_path.py",
                "test_resource.py",
            ],
        )

    def test_source_scanning_tests_follow_any_application_code_change(self):
        tests = {"test_scan.py": 'for path in ROOT.rglob("*.py"): pass'}
        self.assertEqual(self.run_with(["ruinedfooocus/ui/app.py"], tests), ["test_scan.py"])
        self.assertEqual(self.run_with(["docs/user-guide.md"], tests), [])

    def test_a_changed_fixture_selects_its_python_wrapper(self):
        tests = {"test_layout.py": "pass", "test_layout.js": "// fixture"}
        self.assertEqual(self.run_with(["tests/test_layout.js"], tests), ["test_layout.py"])
        self.assertEqual(self.run_with(["tests/test_orphan.js"], tests), [])


if __name__ == "__main__":
    unittest.main()
