"""Find mistakes such as a missing attribute or a wrong call before the code runs.

    python tools/check_types.py            # fails on findings that are not in the baseline
    python tools/check_types.py --update   # accept the current findings

Runs Pyright (through npx, nothing is installed into the project). RF's code is mostly
untyped, so many findings are harmless; those are listed in tools/data/type_baseline.txt.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "tools" / "data" / "type_baseline.txt"
VERSION = "1.1.414"
RULES = (
    "reportAttributeAccessIssue",
    "reportCallIssue",
    "reportIndexIssue",
    "reportUndefinedVariable",
    "reportPossiblyUnboundVariable",
    "reportUnhashable",
    "reportAbstractUsage",
    "reportUnusedCoroutine",
)


def findings():
    """Counter of "file | rule | message", without line numbers: they move."""
    npx = shutil.which("npx")
    if npx is None:
        sys.exit("Node.js (npx) is needed for the type check.")
    config = {
        "include": ["ruinedfooocus"],
        "exclude": ["**/vendor/**", "**/one_button/**"],
        "extraPaths": [".", "repositories/ComfyUI"],
        "venvPath": ".",
        "venv": "venv",
        "pythonVersion": "3.12",
        "typeCheckingMode": "off",
        "reportMissingImports": "none",
        "reportMissingModuleSource": "none",
        **dict.fromkeys(RULES, "error"),
    }
    # Pyright reads paths from where its configuration is: a short-lived file in the root.
    with tempfile.NamedTemporaryFile(
        "w", dir=ROOT, prefix=".pyright-", suffix=".json", delete=False, encoding="utf-8"
    ) as file:
        json.dump(config, file)
    try:
        result = subprocess.run(
            [npx, "--yes", f"pyright@{VERSION}", "-p", file.name, "--outputjson"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    finally:
        Path(file.name).unlink()
    try:
        report = json.loads(result.stdout)["generalDiagnostics"]
    except (ValueError, KeyError):
        sys.exit(f"Pyright did not run: {result.stderr.strip()[-500:]}")
    found, lines = Counter(), {}
    for item in report:
        name = Path(item["file"]).resolve().relative_to(ROOT).as_posix()
        message = re.sub(r"\s+", " ", item["message"].split("\n")[0])
        key = f"{name} | {item.get('rule', '')} | {message}"
        found[key] += 1
        lines.setdefault(key, item["range"]["start"]["line"] + 1)
    return found, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--update", action="store_true", help="accept the current findings")
    options = parser.parse_args()
    found, lines = findings()
    if options.update:
        BASELINE.write_text(
            "".join(f"{count} | {key}\n" for key, count in sorted(found.items())),
            encoding="utf-8",
            newline="\n",
        )
        print(f"{sum(found.values())} findings accepted.")
        return
    known = Counter()
    for line in BASELINE.read_text(encoding="utf-8").splitlines():
        count, key = line.split(" | ", 1)
        known[key] = int(count)
    new = found - known
    for key in sorted(new):
        name, rule, message = key.split(" | ", 2)
        print(f"{name}:{lines[key]}: {message} ({rule})")
    if new:
        sys.exit(f"{sum(new.values())} new findings. Fix them, or accept them with --update.")
    print("No new findings.")


if __name__ == "__main__":
    main()
