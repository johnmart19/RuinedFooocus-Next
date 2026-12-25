"""Stage locked bootstrap wheels before an offline installation."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


_PIP = [sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check"]
_DOWNLOAD_FAILED = (
    "The base packages could not be downloaded from pypi.org. Check the internet connection, "
    "the proxy (HTTPS_PROXY) and free disk space, then start RuinedFooocus again."
)
_INSTALL_FAILED = (
    "The base packages could not be installed. Close other RuinedFooocus windows, check free "
    "disk space and that this folder is writable, then start again: "
)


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


def ensure_pip():
    """Put pip into this Python when it has none: creating a venv was interrupted, or
    Debian and Ubuntu made one without their python3-venv package."""
    if subprocess.run([*_PIP, "--version"], capture_output=True).returncode == 0:
        return
    print("This Python has no working pip; adding it...", flush=True)
    done = subprocess.run([sys.executable, "-I", "-m", "ensurepip", "--upgrade"])
    if done.returncode:
        raise SystemExit(
            f"pip could not be added to {sys.executable}. On Debian and Ubuntu install "
            "python3-venv (sudo apt install python3-venv) and start again; elsewhere delete "
            "the venv folder and start again."
        )


def install_bootstrap(root, *, force=False, wheelhouse=None):
    root = Path(root).resolve()
    if not force and already_installed(root):
        return
    ensure_pip()
    pip = _PIP
    locked = [
        "--quiet",
        "--require-hashes",
        "--only-binary=:all:",
        "-r",
        str(root / "requirements_versions.txt"),
    ]
    options = dict(cwd=root, env={**os.environ, "PIP_CONFIG_FILE": os.devnull}, check=True)

    def install(staged):
        try:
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
        except subprocess.CalledProcessError:
            raise SystemExit(_INSTALL_FAILED + sys.prefix) from None

    if wheelhouse is not None:
        install(Path(wheelhouse).resolve())
        return

    with TemporaryDirectory(prefix="ruinedfooocus-bootstrap-") as staging:
        try:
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
        except subprocess.CalledProcessError:
            raise SystemExit(_DOWNLOAD_FAILED) from None
        install(staging)
