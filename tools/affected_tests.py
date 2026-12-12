"""List the CPU test files a change can affect, instead of running the whole suite.

A test file is selected when it is itself changed, or when its source names a
changed module (dotted path, ``module.py`` path or ``from package import module``),
or a changed resource or tool file by its file name. Tests that extract pipeline
source or read resources by name are found the same way, because they name the
file they read. Tests that scan every source file (``rglob("*.py")``) are selected
whenever application code changes, because they name no file.

    python tools/affected_tests.py                 # changes since origin/main
    python tools/affected_tests.py --base HEAD~2   # changes since another revision
    python tools/affected_tests.py --run           # run them through tools/check_cpu.py

Run the full suite only for cross-cutting changes (shared state, the worker,
startup), as docs/development.md describes.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
SOURCE_SCAN = re.compile(r"rglob\(\s*[\"']\*\.py[\"']\s*\)")


def changed_files(base, head=None):
    tracked = subprocess.run(
        ["git", "diff", "--name-only", base, *([head] if head else [])],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return sorted({*tracked, *([] if head else untracked)})


def needles(path):
    """Strings whose presence in a test's source ties it to this changed file."""
    path = Path(path)
    if path.suffix == ".py" and path.parts[0] == "ruinedfooocus":
        module = ".".join(path.with_suffix("").parts)
        if path.name == "__init__.py":
            module = ".".join(path.parent.parts)
        package, _, name = module.rpartition(".")
        return {
            module,
            path.as_posix(),
            # from ruinedfooocus.features.generation import native_sampling (as ...)
            re.compile(rf"from\s+{re.escape(package)}\s+import\s+[^\n]*\b{re.escape(name)}\b"),
        }
    if path.parts[0] in ("tools", "repositories") or "resources" in path.parts:
        return {path.name}
    return set()


def affected(base, head=None):
    files = changed_files(base, head)
    # A changed fixture such as tests/test_x.js runs through its Python wrapper test_x.py.
    selected = {Path(name).stem + ".py" for name in files if name.startswith("tests/test_")}
    patterns = [needle for name in files for needle in needles(name)]
    code_changed = any(name.startswith("ruinedfooocus/") and name.endswith(".py") for name in files)
    for test in sorted(TESTS.glob("test_*.py")):
        if test.name in selected:
            continue
        source = test.read_text(encoding="utf-8")
        if (code_changed and SOURCE_SCAN.search(source)) or any(
            needle.search(source) if isinstance(needle, re.Pattern) else needle in source
            for needle in patterns
        ):
            selected.add(test.name)
    return files, sorted(name for name in selected if (TESTS / name).is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base", default="origin/main", help="Revision to compare against.")
    parser.add_argument(
        "--head", help="Compare base with this revision instead of the working tree."
    )
    parser.add_argument("--run", action="store_true", help="Run the selection with check_cpu.")
    args, rest = parser.parse_known_args()
    files, tests = affected(args.base, args.head)
    print(f"{len(files)} changed files -> {len(tests)} test files", file=sys.stderr)
    if not args.run:
        sys.stdout.write("".join(f"{name}\n" for name in tests))
        return 0
    if not tests:
        print("No affected tests.", file=sys.stderr)
        return 0
    command = [sys.executable, str(ROOT / "tools/check_cpu.py"), *rest, *tests]
    return subprocess.run(command, cwd=ROOT).returncode


if __name__ == "__main__":
    raise SystemExit(main())
