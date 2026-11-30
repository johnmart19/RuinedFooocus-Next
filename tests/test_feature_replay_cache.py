"""Feature replay speed-ups: shared replay prefixes, parse cache and hung tests."""

import os
from pathlib import Path
import sys
import tempfile
import unittest

from tools import validate_feature_cherry_picks as picks


class FeatureReplayCacheTests(unittest.TestCase):
    def test_saved_prefixes_restore_only_snapshots_that_still_exist(self):
        prefixes = picks.AppliedPrefixes()
        prefixes.remember(["a", "b", "c"], ["A", "B", "C"])
        prefixes.remember(["a", "x"], ["A", "X"])
        restored = picks.AppliedPrefixes()
        restored.load(prefixes.to_json(), known={"A", "B", "X"})
        self.assertEqual(restored.longest(["a", "b", "c"]), (2, "B"))
        self.assertEqual(restored.longest(["a", "x", "y"]), (2, "X"))
        self.assertEqual(restored.size, 3)
        self.assertEqual(sorted(picks._heads(prefixes.to_json())), ["A", "B", "C", "X"])

    def test_hung_tests_fail_the_feature_instead_of_blocking(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "timed out after 2 s"):
                picks._run_cpu_test_process(
                    "import time; print('started', flush=True); time.sleep(60)",
                    Path(folder),
                    dict(os.environ),
                    timeout=2,
                )

    def test_parse_cache_never_hides_a_changed_file(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            package = root / "ruinedfooocus"
            package.mkdir()
            (package / "provider.py").write_text("VALUE = 1\n", encoding="utf-8")
            consumer = package / "consumer.py"
            consumer.write_text("from ruinedfooocus.provider import VALUE\n", encoding="utf-8")
            self.assertEqual(picks.python_contracts(root), 2)
            self.assertEqual(picks.python_contracts(root), 2)
            consumer.write_text("from ruinedfooocus.provider import OTHER\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "provider has no OTHER"):
                picks.python_contracts(root)

    def test_cli_offers_a_fresh_replay_and_a_test_timeout(self):
        argv = sys.argv
        try:
            sys.argv = ["validate", "--test-timeout", "0"]
            with self.assertRaises(SystemExit):
                picks.main()
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
