"""Install audio.cpp's official release build for this PC and find its programs.

The build comes from the project's latest GitHub release; GitHub's SHA-256 digest
for each asset is checked before anything is unpacked. AMD and Intel GPUs use the
Vulkan build, NVIDIA GPUs the CUDA build (with its CUDA runtime archive), other
PCs the CPU build.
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

RELEASES_API = "https://api.github.com/repos/0xShug0/audio.cpp/releases"
RELEASE_API = f"{RELEASES_API}/latest"
_TIMEOUT = 60
_STATE = {"phase": "idle", "message": "", "done": 0, "total": 0, "error": None}
_LOCK = threading.Lock()


def root() -> Path:
    return native_runtime_root("audio.cpp")


def _receipt() -> Path:
    return root() / "installed.json"


def installed() -> dict | None:
    """{tag, backend, directory} of the installed build, or None."""
    try:
        data = json.loads(_receipt().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    directory = Path(data.get("directory", ""))
    if not (directory / _exe("audiocpp_server")).is_file():
        return None
    # Linux receipts from before build_kind named the Vulkan build "cuda".
    return {**data, "backend": build_kind(data.get("backend"))}


def build_kind(kind):
    """The backend of the build installed for a PC's ``kind``: audio.cpp releases no
    CUDA build for Linux, so NVIDIA GPUs there run the Vulkan one."""
    return "vulkan" if kind == "cuda" and platform.system() == "Linux" else kind


def _exe(name):
    return f"{name}.exe" if platform.system() == "Windows" else name


def server_path() -> Path | None:
    info = installed()
    return Path(info["directory"]) / _exe("audiocpp_server") if info else None


def backend() -> str:
    """audio.cpp's backend for this PC: cuda, vulkan, metal or cpu."""
    if platform.system() == "Darwin":
        return "metal" if platform.machine() == "arm64" else "cpu"
    try:
        import torch

        if torch.cuda.is_available() and not getattr(torch.version, "hip", None):
            return "cuda"
        if torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return "vulkan"  # AMD (ROCm) and Intel GPUs.
    except Exception:  # No Torch here: the portable CPU build always runs.
        pass
    # CPU PyTorch (an Intel iGPU without XPU, or an image-only CPU choice) says
    # nothing about Vulkan: an AMD or Intel GPU in the PCI scan still has a driver.
    try:
        from ruinedfooocus.packaging.hardware_inventory import detect_gpus

        if any(gpu.get("vendor") in ("amd", "intel") for gpu in detect_gpus()):
            return "vulkan"
    except Exception:  # Detection is best effort; the CPU build always runs.
        pass
    return "cpu"


def gpu_vendor() -> str | None:
    """Who made the GPU audio.cpp runs on: amd, nvidia, intel, or None without one."""
    try:
        import torch

        if torch.cuda.is_available():
            return "amd" if getattr(torch.version, "hip", None) else "nvidia"
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "intel"
    except Exception:  # No Torch here: the PCI scan still names the GPU.
        pass
    try:
        from ruinedfooocus.packaging.hardware_inventory import detect_gpus

        found = {gpu.get("vendor") for gpu in detect_gpus()}
    except Exception:
        return None
    return next((vendor for vendor in ("nvidia", "amd", "intel") if vendor in found), None)


# CUDA 13 builds need an NVIDIA driver from the 580 series on; older drivers get the
# CUDA 12.4 build, which runs on drivers from 527.
CUDA13_DRIVER = 580


def nvidia_driver_major() -> int | None:
    """The installed NVIDIA driver's major version (nvidia-smi), or None."""
    import subprocess

    try:
        output = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        return int(output.strip().splitlines()[0].split(".")[0])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def asset_names(tag: str, kind: str, driver: int | None = None) -> list[str]:
    """The release archives to install for ``kind`` (cuda, vulkan, metal, cpu).
    ``driver``: the NVIDIA driver's major version, when known."""
    system = platform.system()
    prefix = f"audio-{tag}"
    if system == "Windows":
        if kind == "cuda":
            cuda = "cuda12.4" if driver is not None and driver < CUDA13_DRIVER else "cuda13.3"
            return [
                f"{prefix}-bin-windows-x64-{cuda}.zip",
                f"{prefix}-cudart-windows-x64-{cuda}.zip",
            ]
        flavour = "vulkan-portable" if kind == "vulkan" else "cpu-portable"
        return [f"{prefix}-bin-windows-x64-{flavour}.zip"]
    if system == "Darwin":
        flavour = "arm64-metal" if kind == "metal" else "x64-cpu"
        return [f"{prefix}-bin-macos-{flavour}.tar.gz"]
    flavour = "vulkan-portable" if build_kind(kind) == "vulkan" else "cpu-portable"
    return [f"{prefix}-bin-ubuntu-x64-{flavour}.tar.gz"]


def release_of(tag: str) -> dict:
    """The release an installed build came from, also after newer ones appeared."""
    return _read_release(f"{RELEASES_API}/tags/{tag}")


def latest_release() -> dict:
    return _read_release(RELEASE_API)


def _read_release(url: str) -> dict:
    import requests

    # A named client: GitHub answers some API calls from the library's default
    # agent with HTTP 429.
    response = requests.get(
        url,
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


def _set(**fields):
    with _LOCK:
        _STATE.update(fields)


def claim() -> bool:
    with _LOCK:
        if _STATE["phase"] in ("checking", "downloading", "unpacking"):
            return False
        _STATE.update(
            phase="checking",
            message="Reading audio.cpp's latest release",
            done=0,
            total=0,
            error=None,
        )
        return True


def _download(asset, target: Path, cancelled):
    import requests

    digest = str(asset.get("digest") or "")
    if not digest.startswith("sha256:"):
        raise ValueError(f"{asset['name']} has no SHA-256 digest in the release")
    expected = digest.split(":", 1)[1]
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
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                destination = (directory / member.filename).resolve()
                if not destination.is_relative_to(directory.resolve()):
                    raise ValueError("The archive writes outside its folder")
            bundle.extractall(directory)
    else:
        with tarfile.open(archive) as bundle:
            bundle.extractall(directory, filter="data")


# AMD GPUs run audio.cpp's Vulkan build by default (faster for most models); its ROCm
# build runs the families Vulkan cannot (models.ROCM_FAMILIES), installed beside it.
ROCM_ASSETS = {
    "Windows": "{prefix}-bin-windows-x64-rocm10.0.0-test.zip",
    "Linux": "{prefix}-bin-ubuntu-x64-rocm10.0.0-test.tar.gz",
}


def rocm_possible() -> bool:
    """An AMD GPU with PyTorch ROCm beside a Vulkan audio.cpp: the ROCm build can run."""
    info = installed() or {}
    if info.get("backend") != "vulkan" or platform.system() not in ROCM_ASSETS:
        return False
    try:
        import torch

        return bool(getattr(torch.version, "hip", None)) and torch.cuda.is_available()
    except Exception:
        return False


def rocm_server() -> Path | None:
    """The ROCm build's server, when installed for the current release."""
    info = installed()
    if not info:
        return None
    found = next((root() / info["tag"] / "hip").rglob(_exe("audiocpp_server")), None)
    return found


def rocm_library_dirs() -> list[str]:
    """PyTorch ROCm's runtime library folders, which the ROCm build loads."""
    import importlib.util

    dirs = []
    for name in ("_rocm_sdk_core", "_rocm_sdk_libraries"):
        spec = importlib.util.find_spec(name)
        if spec and spec.submodule_search_locations:
            base = Path(next(iter(spec.submodule_search_locations)))
            dirs += [str(base / sub) for sub in ("bin", "lib") if (base / sub).is_dir()]
    return dirs


def install_rocm(cancelled=lambda: False) -> Path:
    """Download and unpack the current release's ROCm build beside the Vulkan one."""
    info = installed()
    if not info:
        raise RuntimeError("Install audio.cpp first.")
    tag = info["tag"]
    name = ROCM_ASSETS[platform.system()].format(prefix=f"audio-{tag}")
    asset = next((a for a in release_of(tag).get("assets", []) if a["name"] == name), None)
    if asset is None:
        raise RuntimeError(f"audio.cpp {tag} has no ROCm build to download.")
    target = root() / tag / "hip"
    staging = Path(mkdtemp(prefix=f".staging-{tag}-hip-", dir=root()))
    try:
        archive = staging / name
        _download(asset, archive, cancelled)
        _unpack(archive, staging / "build")
        shutil.rmtree(target, ignore_errors=True)
        shutil.move(str(staging / "build"), str(target))
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    server = rocm_server()
    if server is None:
        raise RuntimeError("The ROCm build has no audiocpp_server.")
    return server


def install(cancelled=lambda: False) -> dict:
    """Download, verify and unpack the latest build; keeps the previous one until the
    new one is in place."""
    _set(phase="checking", message="Reading audio.cpp's latest release", error=None, done=0)
    staging = None
    try:
        release = latest_release()
        tag = release["tag_name"]
        if not isinstance(tag, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", tag):
            raise ValueError("The audio.cpp release tag is invalid.")
        kind = build_kind(backend())
        names = asset_names(tag, kind, nvidia_driver_major() if kind == "cuda" else None)
        assets = {asset["name"]: asset for asset in release.get("assets", [])}
        missing = [name for name in names if name not in assets]
        if missing:
            raise ValueError(f"The release has no {', '.join(missing)}")
        _set(
            phase="downloading",
            message=f"Downloading audio.cpp {tag} ({kind})",
            total=sum(assets[name]["size"] for name in names),
        )
        runtime_root = root()
        directory = runtime_root / tag / kind
        runtime_root.mkdir(parents=True, exist_ok=True)
        staging = Path(mkdtemp(prefix=f".staging-{tag}-{kind}-", dir=runtime_root))
        for name in names:
            archive = staging / name
            _download(assets[name], archive, cancelled)
            _set(phase="unpacking", message=f"Unpacking {name}")
            _unpack(archive, staging / "build")
            archive.unlink()
        build = staging / "build"
        executable = next(build.rglob(_exe("audiocpp_server")), None)
        if executable is None:
            raise ValueError("The release build has no audiocpp_server")
        relative_dir = executable.parent.relative_to(build)
        if cancelled():
            raise RuntimeError("Cancelled")
        previous = installed()
        shutil.rmtree(directory, ignore_errors=True)
        directory.parent.mkdir(parents=True, exist_ok=True)
        build.replace(directory)
        info = {"tag": tag, "backend": kind, "directory": str(directory / relative_dir)}
        _receipt().write_text(json.dumps(info, indent=2), encoding="utf-8")
        if previous:
            old = Path(previous["directory"]).resolve()
            current = directory.resolve()
            if (
                old.is_relative_to(runtime_root.resolve())
                and not old.is_relative_to(current)
                and not current.is_relative_to(old)
            ):
                shutil.rmtree(old, ignore_errors=True)
                # A new release has its own ROCm build: the old one would stay unused.
                if previous["tag"] and previous["tag"] != tag:
                    shutil.rmtree(runtime_root / previous["tag"], ignore_errors=True)
        _set(phase="ready", message=f"audio.cpp {tag} ({kind}) is installed")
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


_SPECS_CACHE: dict = {}


def specs() -> list[dict]:
    """audio.cpp's model specs (``model_specs/*.json``) from the installed build,
    read once per installed release (and again if its folder changes). Callers
    treat them as read-only."""
    info = installed()
    if not info:
        return []
    folder = Path(info["directory"]) / "model_specs"
    try:
        key = (str(folder), folder.stat().st_mtime_ns)
    except OSError:
        return []
    if key in _SPECS_CACHE:
        return _SPECS_CACHE[key]
    result = []
    for path in sorted(folder.glob("*.json")):
        try:
            spec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(spec, dict) and spec.get("family"):
            result.append(spec)
    _SPECS_CACHE.clear()
    _SPECS_CACHE[key] = result
    return result
