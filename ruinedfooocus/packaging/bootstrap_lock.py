"""Stage locked bootstrap wheels before an offline installation."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def install_bootstrap(root, *, force=False, wheelhouse=None):
    root = Path(root).resolve()
    pip = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
    locked = [
        "--quiet",
        "--require-hashes",
        "--only-binary=:all:",
        "-r",
        str(root / "requirements_versions.txt"),
    ]
    options = dict(cwd=root, env={**os.environ, "PIP_CONFIG_FILE": os.devnull}, check=True)

    def install(staged):
        subprocess.run(
            [
                *pip,
                "install",
                *locked,
                "--no-index",
                "--find-links",
                str(staged),
                *(["--force-reinstall"] if force else []),
            ],
            **options,
        )

    if wheelhouse is not None:
        install(Path(wheelhouse).resolve())
        return

    with TemporaryDirectory(prefix="ruinedfooocus-bootstrap-") as staging:
        subprocess.run(
            [
                *pip,
                "download",
                *locked,
                "--no-deps",
                "--index-url",
                "https://pypi.org/simple",
                "--dest",
                staging,
            ],
            **options,
        )
        install(staging)
