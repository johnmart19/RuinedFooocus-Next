"""Dependabot proposes each pin only from a Python version that has to install it."""

from pathlib import Path
import re
import unittest

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / ".github/dependabot.yml"
TRACKS = ROOT / ".github/dependabot"
SUPPORTED = ("3.10", "3.11", "3.12", "3.13", "3.14")
MANIFESTS = ("requirements_versions.txt", "requirements_api_versions.txt", "pip/modules.txt")


def requirements(path):
    text = (ROOT / path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    for line in text.replace("\\\n", " ").splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith(("#", "-")):
            yield Requirement(re.split(r"\s+--hash", line)[0])


def applies(requirement, version):
    marker = requirement.marker
    return marker is None or marker.evaluate(
        {"python_version": version, "python_full_version": f"{version}.0"}
    )


def starting_at(version):
    """Packages with a pin that first applies at this Python version."""
    previous = SUPPORTED[SUPPORTED.index(version) - 1]
    return {
        canonicalize_name(item.name)
        for path in MANIFESTS
        for item in requirements(path)
        if item.marker and applies(item, version) and not applies(item, previous)
    }


class DependabotConfigTests(unittest.TestCase):
    def setUp(self):
        self.updates = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["updates"]
        self.python = {
            update["directory"].rsplit("python-", 1)[1]: update
            for update in self.updates
            if update["package-ecosystem"] == "pip" and "/python-" in update["directory"]
        }

    def test_each_track_reads_the_shared_manifests_with_its_python(self):
        for version, update in self.python.items():
            folder = ROOT / update["directory"].lstrip("/")
            self.assertEqual((folder / ".python-version").read_text().strip(), version)
            included = re.findall(r"^-r (\S+)$", (folder / "requirements.txt").read_text(), re.M)
            self.assertEqual(
                sorted((folder / path).resolve() for path in included),
                sorted((ROOT / path).resolve() for path in MANIFESTS),
            )

    def test_lowest_python_owns_unmarked_pins_and_later_tracks_allow_only_their_pins(self):
        self.assertNotIn("allow", self.python["3.10"])
        expected = {version: starting_at(version) for version in SUPPORTED[1:]}
        expected = {version: names for version, names in expected.items() if names}
        self.assertEqual(set(self.python) - {"3.10"}, set(expected), "Add or remove a track.")
        for version, names in expected.items():
            allowed = {
                canonicalize_name(item["dependency-name"]) for item in self.python[version]["allow"]
            }
            self.assertEqual(allowed, names, f"python-{version} allow list")

    def test_split_pins_name_different_releases(self):
        # Dependabot finds the line to change by its old requirement text.
        for path in MANIFESTS:
            seen = {}
            for item in requirements(path):
                key = (canonicalize_name(item.name), str(item.specifier))
                self.assertNotIn(key, seen, f"{path}: merge {item.name} into one unmarked pin")
                seen[key] = item

    def test_pip_updates_keep_range_lower_bounds(self):
        # "increase" would raise ">=old,<=max" to ">=new,<=new" and drop older stacks.
        for update in self.updates:
            if update["package-ecosystem"] == "pip":
                self.assertEqual(update.get("versioning-strategy"), "increase-if-necessary", update)

    def test_supporting_folders_and_group_names_are_unique(self):
        directories = [update["directory"] for update in self.updates]
        self.assertEqual(len(directories), len(set(directories)))
        groups = [name for update in self.updates for name in update.get("groups", {})]
        self.assertEqual(len(groups), len(set(groups)))
        for update in self.updates:
            self.assertTrue((ROOT / update["directory"].lstrip("/")).is_dir(), update)
        format_tools = TRACKS / "format-tools/requirements.txt"
        self.assertIn("-r ../../../tools/format/requirements.txt", format_tools.read_text())


if __name__ == "__main__":
    unittest.main()
