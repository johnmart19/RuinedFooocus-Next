"""Torch on Linux: one thread per core, not per logical processor."""

from pathlib import Path
import tempfile
import unittest

from ruinedfooocus.packaging.cpu_threads import limit_threads, physical_cores


class ThreadTests(unittest.TestCase):
    def test_two_logical_processors_of_a_core_count_once(self):
        with tempfile.TemporaryDirectory() as folder:
            for number in range(8):  # Two packages with two cores of two threads each.
                place = Path(folder) / f"cpu{number}" / "topology"
                place.mkdir(parents=True)
                (place / "physical_package_id").write_text(f"{number // 4}\n")
                (place / "core_id").write_text(f"{number % 4 // 2}\n")
            self.assertEqual(physical_cores(Path(folder), range(8)), 4)
            self.assertEqual(physical_cores(Path(folder), [0, 1]), 1)
            self.assertIsNone(physical_cores(Path(folder), [0, 99]))

    def test_only_on_linux_and_never_over_the_users_choice(self):
        for platform, before, after in (
            ("linux", {}, {"OMP_NUM_THREADS": "4"}),
            ("linux", {"OMP_NUM_THREADS": "2"}, {"OMP_NUM_THREADS": "2"}),
            ("win32", {}, {}),
        ):
            environ = dict(before)
            limit_threads(environ, platform, lambda: 4)
            self.assertEqual(environ, after)
        environ = {}
        limit_threads(environ, "linux", lambda: None)
        self.assertEqual(environ, {})


if __name__ == "__main__":
    unittest.main()
