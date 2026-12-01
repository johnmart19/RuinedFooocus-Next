"""Run CPU tests through check_cpu.py with line coverage and Python's development mode.

coverage is installed apart from the application's venv:

    venv/Scripts/python.exe -m pip install --target tools/format/.venv/app-coverage coverage==7.18.0

The test process imports it through PYTHONPATH only, so the application's own
packages stay as they are. Reports go to tmp/coverage/.
"""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import check_cpu

LIBRARY = ROOT / "tools" / "format" / ".venv" / "app-coverage"
OUTPUT = ROOT / "tmp" / "coverage"
STARTUP = "import coverage\ncoverage.process_startup()\n"


def coverage_command(*args):
    environment = dict(os.environ, PYTHONPATH=str(LIBRARY))
    return subprocess.run(
        [sys.executable, "-m", "coverage", *args, "--rcfile", str(ROOT / "pyproject.toml")],
        cwd=ROOT,
        env=environment,
        check=False,
    ).returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="*", default=["test_*.py"])
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument(
        "--dev-mode",
        action="store_true",
        help="Also run with python -X dev: reports unclosed files, asyncio misuse and similar.",
    )
    args = parser.parse_args()
    if not (LIBRARY / "coverage").is_dir():
        parser.error(f"coverage is not installed in {LIBRARY}; see this file's docstring.")
    (LIBRARY / "sitecustomize.py").write_text(STARTUP, encoding="utf-8")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for stale in OUTPUT.glob(".coverage*"):
        stale.unlink()
    os.environ.update(
        PYTHONPATH=os.pathsep.join(filter(None, (str(LIBRARY), os.environ.get("PYTHONPATH")))),
        COVERAGE_PROCESS_START=str(ROOT / "pyproject.toml"),
    )
    if args.dev_mode:
        os.environ["PYTHONDEVMODE"] = "1"
    status = check_cpu.run(args.patterns, timeout=args.timeout)
    coverage_command("combine", "--quiet")
    coverage_command("html", "--quiet")
    coverage_command("report", "--skip-covered", "--sort=cover", "--precision=0")
    print(f"HTML report: {OUTPUT / 'html' / 'index.html'}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
