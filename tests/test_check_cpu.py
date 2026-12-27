"""The test runner's parts hold every file once, and a failure in one is a failure."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import check_cpu


class PartTests(unittest.TestCase):
    def test_every_file_is_in_one_part_and_parts_are_alike(self):
        sizes = {f"test_{n}.py": n + 1 for n in range(40)}
        parts = check_cpu.split(sizes, sizes, 4)
        self.assertEqual(sorted(sum(parts, [])), sorted(sizes))
        weights = [sum(sizes[name] for name in part) for part in parts]
        self.assertLess(max(weights) - min(weights), max(sizes.values()))
        self.assertEqual(check_cpu.split(["one"], {"one": 1}, 4), [["one"]])

    def test_a_failed_part_or_one_without_tests_fails_the_run(self):
        class Done:
            stderr = ""

            def __init__(self, code, text):
                self.returncode, self.stdout = code, text

        with tempfile.TemporaryDirectory() as root:
            Path(root, "tests").mkdir()
            Path(root, "tests", "test_a.py").write_text("")
            for reply, code in (
                (Done(0, "Ran 3 tests in 1s\nOK"), 0),
                (Done(1, "Ran 3 tests in 1s\nFAILED"), 1),
                (Done(0, ""), 1),
            ):
                with patch.object(check_cpu, "run", return_value=reply), patch("builtins.print"):
                    self.assertEqual(check_cpu.run_parts(["test_*.py"], 2, root=root), code)
            with self.assertRaises(ValueError):
                check_cpu.run_parts(["test_none.py"], 2, root=root)


if __name__ == "__main__":
    unittest.main()
