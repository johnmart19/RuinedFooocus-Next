"""Find and remove installed packages whose files no longer match what pip recorded.

A crash or power cut during an install can leave truncated or zero-filled files that
stop Python before RF's installer runs, so --repair never gets the chance. This module
uses only the standard library: the damaged package may be one RF itself imports
(packaging). Removed packages are reinstalled by the normal startup install.
"""

import base64
import csv
import hashlib
import io
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig


def site_packages() -> Path:
    return Path(sysconfig.get_paths()["purelib"]).resolve()


def _digest(path):
    sha = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            sha.update(chunk)
    return base64.urlsafe_b64encode(sha.digest()).rstrip(b"=").decode("ascii")


def _record(info):
    """pip's RECORD rows for one .dist-info folder, or None when it is unreadable."""
    try:
        text = (info / "RECORD").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    if "\x00" in text:
        return None
    return [row for row in csv.reader(io.StringIO(text)) if row]


def _intact(info, root):
    rows = _record(info)
    if rows is None:
        return False
    for row in rows:
        if len(row) < 2 or not row[1].startswith("sha256="):
            continue
        try:
            if _digest((root / row[0]).resolve()) != row[1][len("sha256=") :]:
                return False
        except OSError:
            return False
    return True


def damaged(root=None):
    """(half-removed leftovers, .dist-info folders whose files do not match RECORD)."""
    root = Path(root or site_packages())
    leftovers = sorted(path for path in root.iterdir() if path.name.startswith("~"))
    broken = [info for info in sorted(root.glob("*.dist-info")) if not _intact(info, root)]
    return leftovers, broken


def _delete(path):
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)


def remove(leftovers, broken, root=None, prefix=None):
    """Delete leftovers and each broken package's recorded files, inside ``prefix`` only
    (by default the Python install that owns ``root``: <prefix>/Lib/site-packages)."""
    root = Path(root or site_packages())
    prefix = Path(prefix or root.parent.parent).resolve()
    for path in leftovers:
        _delete(path)
    for info in broken:
        for row in _record(info) or ():
            path = (root / row[0]).resolve()
            if prefix in path.parents and path.is_file():
                path.unlink(missing_ok=True)
        _delete(info)


def _pip_install(name, version):
    """Reinstall one package at its installed version; False when pip cannot (a package
    from another index, such as a ROCm or CUDA torch build, or no network)."""
    result = subprocess.run(
        [
            *(sys.executable, "-m", "pip", "install", "--quiet", "--no-deps"),
            *("--disable-pip-version-check", "--no-warn-script-location"),
            f"{name}=={version}",
        ],
        check=False,
    )
    return result.returncode == 0


def heal(log=print, root=None, install=_pip_install):
    """Remove damaged packages and reinstall what PyPI has at the same version (startup
    reads settings before the package plan runs). None when nothing was damaged,
    otherwise the packages left for the next package install (a full repair)."""
    root = Path(root or site_packages())
    leftovers, broken = damaged(root)
    if not leftovers and not broken:
        return None
    names = sorted({info.name.split("-")[0] for info in broken})
    log(
        f"Repairing {len(names)} damaged package(s)"
        + (f": {', '.join(names[:12])}" if names else "")
        + (" and removing half-installed leftovers" if leftovers else ""),
        flush=True,
    )
    remove(leftovers, broken, root)
    if any(name.lower() == "pip" for name in names):
        # pip itself was damaged: restore the copy Python ships.
        subprocess.run([sys.executable, "-m", "ensurepip", "--upgrade"], check=False)
    later = []
    for info in broken:
        name, _, version = info.name.removesuffix(".dist-info").partition("-")
        if name.lower() != "pip" and not install(name, version):
            later.append(name)
    if later:
        log(f"Reinstalling with the next package install: {', '.join(later)}", flush=True)
    return later
