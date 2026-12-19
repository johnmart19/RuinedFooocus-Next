"""Check that every pinned release publishes a wheel each supported Python can install.

Dependabot filters releases by Requires-Python only, and only for its track's
Python. A release can still drop the CPython wheels for an older Python
(onnxruntime 1.24 kept ">=3.10" but stopped publishing cp310 wheels), and an
unmarked pin moved on a newer track can require a newer Python than 3.10 (uvicorn
0.55 requires ">=3.11"), so a proposal that passes Dependabot may not install.

For every requirement line in the runtime manifests and every supported Python
that its marker selects, this checks the release's Requires-Python and PyPI for
a wheel compatible with Windows x64 and with manylinux x86_64. A range is checked
at its newest allowed release whose Requires-Python accepts that Python, which pip
installs. Pure-Python packages without a wheel are listed in
SOURCE_ONLY; everything else must publish a wheel.

    venv/Scripts/python.exe tools/check_wheels.py [--json report.json]
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import urllib.request

from packaging.requirements import Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import InvalidVersion, Version

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ("requirements_versions.txt", "requirements_api_versions.txt", "pip/modules.txt")
SUPPORTED = ("3.10", "3.11", "3.12", "3.13", "3.14")
WINDOWS = ("win_amd64",)
LINUX = tuple(f"manylinux_2_{minor}_x86_64" for minor in range(35, 4, -1)) + (
    "manylinux2014_x86_64",
    "manylinux2010_x86_64",
    "manylinux1_x86_64",
)
PLATFORMS = {"windows": WINDOWS, "linux": LINUX}
# Pure-Python projects that publish only a source archive; pip builds them anywhere.
SOURCE_ONLY: frozenset[str] = frozenset()


def requirements(path: str):
    text = (ROOT / path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    for line in text.replace("\\\n", " ").splitlines():
        line = line.split(" #", 1)[0].strip()
        if line and not line.startswith(("#", "-")):
            yield Requirement(re.split(r"\s+--hash", line)[0])


def applies(requirement: Requirement, python: str) -> bool:
    marker = requirement.marker
    return marker is None or marker.evaluate(
        {"python_version": python, "python_full_version": f"{python}.0"}
    )


def supported_tags(python: str, platforms: tuple[str, ...]) -> set:
    version = tuple(int(part) for part in python.split("."))
    return set(cpython_tags(version, platforms=platforms)) | set(
        compatible_tags(version, platforms=platforms)
    )


def fetch_releases(name: str) -> dict:
    url = f"https://pypi.org/pypi/{canonicalize_name(name)}/json"
    with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - fixed PyPI URL
        return json.load(response)["releases"]


def requires_python(files: list[dict]) -> str | None:
    """The release's Requires-Python as PyPI reports it on its files, if any."""
    for item in files:
        if not item.get("yanked") and item.get("requires_python"):
            return item["requires_python"]
    return None


def python_allowed(files: list[dict], python: str) -> bool:
    text = requires_python(files)
    if not text:
        return True
    try:
        return SpecifierSet(text).contains(f"{python}.0", prereleases=True)
    except InvalidSpecifier:
        return True  # pip ignores metadata it cannot parse


def chosen_release(
    requirement: Requirement, releases: dict, python: str | None = None
) -> str | None:
    """The newest non-yanked release the specifier allows, as pip would pick.

    With ``python``, releases whose Requires-Python excludes it are skipped, as pip does.
    """
    candidates = []
    for text, files in releases.items():
        try:
            version = Version(text)
        except InvalidVersion:
            continue
        if files and not all(item.get("yanked") for item in files):
            if requirement.specifier.contains(version, prereleases=version.is_prerelease):
                if python is None or python_allowed(files, python):
                    candidates.append(version)
    return str(max(candidates)) if candidates else None


def yanked_pin(requirement: Requirement, releases: dict) -> str | None:
    """pip still installs a yanked release pinned with ==; return its version."""
    for spec in requirement.specifier:
        if spec.operator == "==" and releases.get(spec.version):
            return spec.version
    return None


def missing_wheels(files: list[dict], python: str) -> list[str]:
    """Platforms for which no wheel in these release files installs on this Python."""
    tags = set()
    for item in files:
        if item["filename"].endswith(".whl") and not item.get("yanked"):
            tags.update(parse_wheel_filename(item["filename"])[3])
    return [
        label
        for label, platforms in PLATFORMS.items()
        if not tags & supported_tags(python, platforms)
    ]


def check(fetch=fetch_releases) -> list[dict]:
    lines = [
        (path, requirement, python)
        for path in MANIFESTS
        for requirement in requirements(path)
        for python in SUPPORTED
        if applies(requirement, python)
    ]
    names = sorted({canonicalize_name(requirement.name) for _, requirement, _ in lines})
    with ThreadPoolExecutor(max_workers=16) as pool:
        releases = dict(zip(names, pool.map(fetch, names), strict=True))
    problems = []
    for path, requirement, python in lines:
        name = canonicalize_name(requirement.name)
        found = {"file": path, "requirement": str(requirement), "python": python}
        version = chosen_release(requirement, releases[name], python)
        if version is None:
            newest = chosen_release(requirement, releases[name])
            pinned = None if newest else yanked_pin(requirement, releases[name])
            if newest:
                needs = requires_python(releases[name][newest])
                problem = f"{newest} requires Python {needs}"
            elif pinned:
                problem = f"{pinned} is yanked"
            else:
                problem = "no release matches"
            problems.append(found | {"problem": problem})
            continue
        missing = [] if name in SOURCE_ONLY else missing_wheels(releases[name][version], python)
        if missing:
            problems.append(
                found | {"version": version, "problem": "no wheel for " + ", ".join(missing)}
            )
    return problems


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--json", type=Path, help="also write the problems as JSON")
    args = parser.parse_args(argv)
    problems = check()
    if args.json:
        args.json.write_text(json.dumps(problems, indent=2) + "\n", encoding="utf-8")
    for item in problems:
        version = f" -> {item['version']}" if "version" in item else ""
        print(
            f"{item['file']}: {item['requirement']}{version} on Python {item['python']}: {item['problem']}"
        )
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
