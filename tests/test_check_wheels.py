"""tools/check_wheels.py decides wheel availability from PyPI file lists offline."""

import importlib.util
from pathlib import Path
import unittest

from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("check_wheels", ROOT / "tools/check_wheels.py")
check_wheels = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check_wheels)


def wheel(tag, yanked=False):
    return {"filename": f"pkg-1.0-{tag}.whl", "yanked": yanked}


class WheelTests(unittest.TestCase):
    def test_platform_wheels_must_match_python_and_os(self):
        files = [wheel("cp311-cp311-win_amd64"), wheel("cp311-cp311-manylinux_2_28_x86_64")]
        self.assertEqual(check_wheels.missing_wheels(files, "3.11"), [])
        self.assertEqual(check_wheels.missing_wheels(files, "3.10"), ["windows", "linux"])
        self.assertEqual(check_wheels.missing_wheels(files[:1], "3.11"), ["linux"])

    def test_abi3_and_pure_wheels_cover_later_pythons(self):
        abi3 = [wheel("cp311-abi3-win_amd64"), wheel("cp311-abi3-manylinux2014_x86_64")]
        self.assertEqual(check_wheels.missing_wheels(abi3, "3.13"), [])
        self.assertEqual(check_wheels.missing_wheels(abi3, "3.10"), ["windows", "linux"])
        self.assertEqual(check_wheels.missing_wheels([wheel("py3-none-any")], "3.14"), [])

    def test_source_archive_and_yanked_wheels_do_not_count(self):
        files = [{"filename": "pkg-1.0.tar.gz"}, wheel("py3-none-any", yanked=True)]
        self.assertEqual(check_wheels.missing_wheels(files, "3.12"), ["windows", "linux"])

    def test_ranges_resolve_to_newest_allowed_release_and_yanked_pins_are_named(self):
        releases = {
            "1.0": [wheel("py3-none-any")],
            "1.1": [wheel("py3-none-any")],
            "1.2": [wheel("py3-none-any", yanked=True)],
            "2.0": [wheel("py3-none-any")],
        }
        self.assertEqual(check_wheels.chosen_release(Requirement("pkg>=1.0,<2"), releases), "1.1")
        pinned = Requirement("pkg==1.2")
        self.assertIsNone(check_wheels.chosen_release(pinned, releases))
        self.assertEqual(check_wheels.yanked_pin(pinned, releases), "1.2")

    def test_check_reports_each_python_a_pin_cannot_install_on(self):
        def fetch(name):
            files = [wheel("cp311-abi3-win_amd64"), wheel("cp311-abi3-manylinux_2_17_x86_64")]
            return {"0": [wheel("py3-none-any")], **{v: files for v in self._pins(name)}}

        problems = check_wheels.check(fetch)
        self.assertTrue(problems)
        self.assertEqual({item["python"] for item in problems}, {"3.10"})
        self.assertTrue(all(item["problem"] == "no wheel for windows, linux" for item in problems))

    @staticmethod
    def _pins(name):
        return {
            str(spec.version)
            for path in check_wheels.MANIFESTS
            for item in check_wheels.requirements(path)
            if check_wheels.canonicalize_name(item.name) == name
            for spec in item.specifier
            if spec.operator in ("==", "<=")
        }


if __name__ == "__main__":
    unittest.main()
