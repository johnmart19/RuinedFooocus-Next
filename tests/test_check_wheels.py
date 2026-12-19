"""tools/check_wheels.py: a pin must install on every Python its marker selects."""

import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_wheels", ROOT / "tools" / "check_wheels.py")
check_wheels = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_wheels)

WHEEL = "py3-none-any.whl"


def release(name, version, requires=None, yanked=False):
    item = {"filename": f"{name}-{version}-{WHEEL}", "yanked": yanked}
    if requires:
        item["requires_python"] = requires
    return [item]


RELEASES = {
    "uvicorn": {
        "0.54.0": release("uvicorn", "0.54.0", ">=3.10"),
        "0.58.0": release("uvicorn", "0.58.0", ">=3.11"),
    },
    "oldpin": {"1.0": release("oldpin", "1.0", ">=3.10", yanked=True)},
}


def run(manifest):
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "m.txt").write_text(manifest, encoding="utf-8")
        with (
            mock.patch.object(check_wheels, "ROOT", Path(folder)),
            mock.patch.object(check_wheels, "MANIFESTS", ("m.txt",)),
        ):
            return check_wheels.check(fetch=lambda name: RELEASES[name])


class CheckWheelsTests(unittest.TestCase):
    def test_unmarked_pin_that_drops_a_python_is_reported(self):
        problems = run("uvicorn==0.58.0\n")
        self.assertEqual([item["python"] for item in problems], ["3.10"])
        self.assertEqual(problems[0]["problem"], "0.58.0 requires Python >=3.11")

    def test_pins_split_by_marker_pass(self):
        manifest = (
            'uvicorn==0.54.0; python_version < "3.11"\nuvicorn==0.58.0; python_version >= "3.11"\n'
        )
        self.assertEqual(run(manifest), [])

    def test_a_range_picks_the_newest_release_the_python_accepts(self):
        self.assertEqual(run("uvicorn>=0.54.0\n"), [])
        requirement = check_wheels.Requirement("uvicorn>=0.54.0")
        self.assertEqual(
            check_wheels.chosen_release(requirement, RELEASES["uvicorn"], "3.10"), "0.54.0"
        )
        self.assertEqual(
            check_wheels.chosen_release(requirement, RELEASES["uvicorn"], "3.12"), "0.58.0"
        )

    def test_a_yanked_pin_is_still_reported(self):
        problems = run('oldpin==1.0; python_version == "3.12"\n')
        self.assertEqual([item["problem"] for item in problems], ["1.0 is yanked"])


if __name__ == "__main__":
    unittest.main()
