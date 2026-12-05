"""Install the repository's early Python bootstrap wheels without resolving new artifacts."""

import os
from pathlib import Path
import subprocess
import sys


def install_bootstrap(root, *, force=False, wheelhouse=None):
    root = Path(root).resolve()
    source = (
        ["--index-url", "https://pypi.org/simple"]
        if wheelhouse is None
        else ["--no-index", "--find-links", str(Path(wheelhouse).resolve())]
    )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "--disable-pip-version-check",
            "install",
            "--quiet",
            "--require-hashes",
            "--only-binary=:all:",
            *source,
            *(["--force-reinstall"] if force else []),
            "-r",
            str(root / "requirements_versions.txt"),
        ],
        cwd=root,
        env={**os.environ, "PIP_CONFIG_FILE": os.devnull},
        check=True,
    )
