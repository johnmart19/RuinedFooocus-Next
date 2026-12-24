"""Stage locked bootstrap wheels before an offline installation."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def already_installed(root):
    """Whether exactly the locked versions are there: pip would then download them only to
    find nothing to do. Before the first install ``packaging`` itself is missing."""
    try:
        from importlib.metadata import version
        from packaging.requirements import Requirement

        lines = (Path(root) / "requirements_versions.txt").read_text(encoding="utf-8").splitlines()
        locked = [Requirement(line.rstrip("\\ ")) for line in lines if line[:1].isalpha()]
        wanted = [item for item in locked if item.marker is None or item.marker.evaluate()]
        return bool(wanted) and all(
            str(item.specifier) == f"=={version(item.name)}" for item in wanted
        )
    except Exception:  # Missing or unreadable: pip decides.
        return False


def install_bootstrap(root, *, force=False, wheelhouse=None):
    root = Path(root).resolve()
    if not force and already_installed(root):
        return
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
