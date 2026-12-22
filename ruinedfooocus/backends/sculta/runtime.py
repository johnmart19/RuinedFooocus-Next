"""Install Sculta's official release build for this PC and find its programs.

The CLI archive comes from the project's latest GitHub release. Before anything is
unpacked, the download is checked against both GitHub's SHA-256 digest for the
asset and the ``.sha256`` checksum file the release publishes beside it.
Sculta runs on the CPU only, so every PC gets the same build for its OS.
"""

import hashlib
import json
import platform
import re
import shutil
import tarfile
import threading
import zipfile
from pathlib import Path
from tempfile import mkdtemp

from ruinedfooocus.core.native_runtime_paths import native_runtime_root

REPOSITORY = "wrong-nebula/sculta"
RELEASE_API = f"https://api.github.com/repos/{REPOSITORY}/releases/latest"
_TIMEOUT = 60
_BUSY = ("checking", "downloading", "unpacking")
_STATE = {"phase": "idle", "message": "", "done": 0, "total": 0, "error": None}
_LOCK = threading.Lock()


def root() -> Path:
    return native_runtime_root("sculta")


def _receipt() -> Path:
    return root() / "installed.json"


def exe_name(name="sculta") -> str:
    return f"{name}.exe" if platform.system() == "Windows" else name


def installed() -> dict | None:
    """{tag, asset, directory} of the installed build, or None."""
    try:
        data = json.loads(_receipt().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    directory = Path(str(data.get("directory") or ""))
    if not (directory / exe_name()).is_file():
        return None
    return data


def cli_path() -> Path | None:
    info = installed()
    return Path(info["directory"]) / exe_name() if info else None


def asset_name(system=None, machine=None) -> str | None:
    """The release's CLI archive for this OS and CPU, or None when Sculta ships none."""
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    arm = machine in ("arm64", "aarch64")
    if system == "Windows":
        # x64 build; Windows on Arm runs it under emulation.
        return "sculta-windows-x86_64.zip"
    if system == "Linux":
        return f"sculta-linux-{'aarch64' if arm else 'x86_64'}-musl.tar.gz"
    if system == "Darwin":
        return f"sculta-macos-{'aarch64' if arm else 'x86_64'}.tar.gz"
    return None


def latest_release() -> dict:
    import requests

    # A named client: GitHub answers some API calls from the library's default
    # agent with HTTP 429.
    response = requests.get(
        RELEASE_API,
        timeout=_TIMEOUT,
        headers={"User-Agent": "RuinedFooocus", "Accept": "application/vnd.github+json"},
    )
    response.raise_for_status()
    from ruinedfooocus.core.config_io import answer_json

    return answer_json(response, "GitHub")


_LATEST = {"at": -1e9, "tag": None}


def latest_tag(max_age=6 * 3600) -> str | None:
    """The newest release's tag, checked at most every 6 hours; None offline or on an
    error (the page then shows no update notice)."""
    import time

    import ruinedfooocus.app.state as shared

    if getattr(getattr(shared, "models", None), "offline", False):
        return None
    now = time.monotonic()
    if now - _LATEST["at"] >= max_age:
        _LATEST["at"] = now
        try:
            _LATEST["tag"] = latest_release().get("tag_name")
        except Exception:
            _LATEST["tag"] = None
    return _LATEST["tag"]


def status() -> dict:
    with _LOCK:
        return dict(_STATE)


def busy() -> bool:
    return status()["phase"] in _BUSY


def claim() -> bool:
    """Mark an install as started; False when one is already running."""
    with _LOCK:
        if _STATE["phase"] in _BUSY:
            return False
        _STATE.update(
            phase="checking", message="Reading Sculta's latest release", error=None, done=0
        )
        return True


def _set(**fields):
    with _LOCK:
        _STATE.update(fields)


def _published_checksum(release_assets: dict, name: str) -> str:
    """The SHA-256 the release's ``.sha256`` file lists for ``name``."""
    import requests

    stem = name.removesuffix(".zip").removesuffix(".tar.gz")
    checksum = release_assets.get(f"{stem}.sha256")
    if checksum is None:
        raise ValueError(f"The release has no checksum file for {name}")
    response = requests.get(checksum["browser_download_url"], timeout=_TIMEOUT)
    response.raise_for_status()
    for line in response.text.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].lstrip("*") == name:
            return parts[0].lower()
    raise ValueError(f"The release's checksum file does not list {name}")


def _download(asset, expected: str, target: Path, cancelled):
    import requests

    digest = str(asset.get("digest") or "")
    if not digest.startswith("sha256:"):
        raise ValueError(f"{asset['name']} has no SHA-256 digest in the release")
    if digest.split(":", 1)[1].lower() != expected:
        raise ValueError(f"{asset['name']}: the release's two checksums disagree")
    sha = hashlib.sha256()
    part = target.with_name(target.name + ".part")
    with requests.get(asset["browser_download_url"], stream=True, timeout=_TIMEOUT) as response:
        response.raise_for_status()
        with part.open("wb") as out:
            for chunk in response.iter_content(1024 * 1024):
                if cancelled():
                    raise RuntimeError("Cancelled")
                out.write(chunk)
                sha.update(chunk)
                with _LOCK:
                    _STATE["done"] += len(chunk)
    if sha.hexdigest() != expected:
        part.unlink(missing_ok=True)
        raise ValueError(f"{asset['name']} does not match its SHA-256 digest")
    part.replace(target)


def _unpack(archive: Path, directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                destination = (directory / member.filename).resolve()
                if not destination.is_relative_to(directory.resolve()):
                    raise ValueError("The archive writes outside its folder")
            bundle.extractall(directory)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(directory, filter="data")


def install(cancelled=lambda: False) -> dict:
    """Download, verify and unpack the latest build; the previous one stays until the
    new one is in place. Call claim() first when starting from a request."""
    _set(phase="checking", message="Reading Sculta's latest release", error=None, done=0)
    staging = None
    try:
        name = asset_name()
        if name is None:
            raise ValueError(f"Sculta publishes no build for {platform.system()}")
        release = latest_release()
        tag = str(release.get("tag_name") or "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
            raise ValueError(f"The release tag {tag!r} is not a version name")
        assets = {asset["name"]: asset for asset in release.get("assets", [])}
        if name not in assets:
            raise ValueError(f"The release {tag} has no {name}")
        expected = _published_checksum(assets, name)
        _set(
            phase="downloading",
            message=f"Downloading Sculta {tag}",
            total=int(assets[name].get("size") or 0),
        )
        directory = root() / tag
        directory.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=f".staging-{tag}-", dir=directory.parent))
        archive = staging / name
        _download(assets[name], expected, archive, cancelled)
        _set(phase="unpacking", message=f"Unpacking {name}")
        _unpack(archive, staging / "build")
        archive.unlink()
        # The archive holds sculta and sculta-mcp, at the top or in one folder.
        cli = next((staging / "build").rglob(exe_name()), None)
        if cli is None:
            raise ValueError(f"{name} has no {exe_name()}")
        if platform.system() != "Windows":
            for program in cli.parent.iterdir():
                if program.is_file():
                    program.chmod(program.stat().st_mode | 0o111)
        relative = cli.parent.relative_to(staging / "build")
        if cancelled():
            raise RuntimeError("Cancelled")
        previous = installed()
        shutil.rmtree(directory, ignore_errors=True)
        (staging / "build").replace(directory)
        info = {"tag": tag, "asset": name, "directory": str(directory / relative)}
        _receipt().write_text(json.dumps(info, indent=2), encoding="utf-8")
        old = root() / str((previous or {}).get("tag") or "")
        if previous and old != directory and old.parent.resolve() == root().resolve():
            shutil.rmtree(old, ignore_errors=True)
        _set(phase="ready", message=f"Sculta {tag} is installed")
        return info
    except Exception as error:
        if cancelled():
            _set(phase="cancelled", message="Download cancelled.", error=None)
        else:
            _set(phase="failed", message=str(error), error=str(error))
        raise
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
