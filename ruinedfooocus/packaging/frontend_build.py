"""Build the browser UI (``frontend/dist``) for a source checkout.

A Git clone or source ZIP carries the frontend's sources but not its build, and
without ``frontend/dist`` the server answers 404 for the app page. The launcher
builds it with npm when it is missing or was built from other sources (after an
update), and says what to install when npm is absent. The desktop app embeds its
own UI and does not need this.
"""

import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

STAMP = ".rf-source-sha256"
LOCK_STAMP = ".rf-lock-sha256"
# Inputs of `npm run build`; src-tauri (the desktop shell) and outputs are not.
_SKIP = frozenset({"node_modules", "dist", "src-tauri"})
NPM_HINT = (
    "Run install_prerequisites.bat to install it, or install Node.js 22 or newer "
    "(https://nodejs.org), then start RuinedFooocus again."
    if sys.platform == "win32"
    else "Install Node.js 22 or newer (https://nodejs.org) and start RuinedFooocus again."
)


def _npm():
    for name in ("npm.cmd", "npm") if sys.platform == "win32" else ("npm",):
        found = shutil.which(name)
        if found:
            return found
    return None


def source_digest(frontend: Path) -> str:
    """SHA-256 over the frontend's build inputs (paths and contents)."""
    digest = hashlib.sha256()
    files = []
    for root, folders, names in os.walk(frontend):
        folders[:] = sorted(name for name in folders if name not in _SKIP or Path(root) != frontend)
        if Path(root) == frontend:
            names = [name for name in names if not name.endswith(".tsbuildinfo")]
        files.extend(Path(root) / name for name in names)
    for path in sorted(files):
        digest.update(path.relative_to(frontend).as_posix().encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def build_needed(frontend: Path) -> str | None:
    """Why the UI must be built, or None when ``dist`` matches the sources."""
    if not (frontend / "package.json").is_file():
        return None  # Not a source checkout with a frontend (installed desktop app).
    dist = frontend / "dist"
    if not (dist / "index.html").is_file():
        return "missing"
    stamp = _read(dist / STAMP)
    if stamp is None:
        return None  # A build from before stamps (a developer's own): keep it.
    return None if stamp == source_digest(frontend) else "outdated"


def ensure_frontend(frontend: Path, *, offline: bool, run=subprocess.run) -> bool:
    """Build ``frontend/dist`` when needed. True when a usable UI is present."""
    reason = build_needed(frontend)
    if reason is None:
        return True
    usable = reason == "outdated"
    if offline:
        print(
            "The browser UI is not built"
            if not usable
            else "The browser UI was built from older sources",
            "(frontend/dist); offline, so it is not built now.",
        )
        return usable
    npm = _npm()
    if npm is None:
        print(f"The browser UI (frontend/dist) needs Node.js to build. {NPM_HINT}")
        return usable
    lock = frontend / "package-lock.json"
    lock_sha = hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else ""
    installed = frontend / "node_modules" / LOCK_STAMP
    try:
        if _read(installed) != lock_sha:
            print("Installing the browser UI's packages (npm ci)...", flush=True)
            run([npm, "ci", "--no-audit", "--no-fund"], cwd=frontend, check=True)
            installed.write_text(lock_sha, encoding="utf-8")
        print("Building the browser UI (npm run build)...", flush=True)
        digest = source_digest(frontend)
        run([npm, "run", "build"], cwd=frontend, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        print(
            f"Building the browser UI failed ({error}). Run `npm ci` and `npm run build` in frontend."
        )
        return usable or (frontend / "dist" / "index.html").is_file()
    (frontend / "dist" / STAMP).write_text(digest, encoding="utf-8")
    return True
