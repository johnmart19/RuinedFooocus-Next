"""Application resources and writable data, independent of the launch directory.

The default data root preserves existing clone installations. RF_DATA_DIR allows
an archive/read-only application to keep writable state somewhere else. Legacy
model path values are relative to the former modules/ directory by design.
"""

import os
from pathlib import Path
import stat

APP_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = APP_ROOT / "ruinedfooocus"
RESOURCE_ROOT = PACKAGE_ROOT / "resources"
ASSET_ROOT = RESOURCE_ROOT / "assets"


def source_checkout(root):
    """Git is a file in a worktree, a directory in a conventional clone."""
    return (Path(root) / ".git").exists()


_DATA_PATH_CACHE = (None, {})
_DATA_PATH_CACHE_LIMIT = 2048


def _data_base():
    configured = os.environ.get("RF_DATA_DIR")
    base = Path(configured).expanduser() if configured else APP_ROOT
    if not base.is_absolute():
        base = APP_ROOT / base
    return configured, base


def _data_cache_for(configured):
    global _DATA_PATH_CACHE
    home_key = (
        (os.environ.get("USERPROFILE"), os.environ.get("HOME"))
        if configured and configured.startswith("~")
        else None
    )
    key = (configured, APP_ROOT, home_key)
    cached_key, cache = _DATA_PATH_CACHE
    if cached_key != key:
        cache = {}
        _DATA_PATH_CACHE = (key, cache)
    return cache


def data_path(*parts):
    configured, base = _data_base()
    cache = _data_cache_for(configured)
    key = tuple(os.fspath(part) for part in parts)
    cached = cache.get(key)
    if cached is not None:
        return cached
    resolved = base.joinpath(*key).resolve()
    if len(cache) < _DATA_PATH_CACHE_LIMIT:
        cache[key] = resolved
    return resolved


# Caches libraries would otherwise keep in the user's home folder or the system temp
# folder, kept under RF's cache instead (Settings -> Maintenance clears them). A
# variable the user set stays as it is; the Hugging Face login (HF_HOME) is not moved.
TOOL_CACHES = {
    "HF_XET_CACHE": ("downloads", "hf-xet"),
    "HF_HUB_CACHE": ("huggingface-hub",),
    "TORCH_HOME": ("torch-hub",),
    "MIOPEN_USER_DB_PATH": ("gpu-kernels", "miopen"),
    "MIOPEN_CUSTOM_CACHE_DIR": ("gpu-kernels", "miopen-cache"),
    "TRITON_CACHE_DIR": ("gpu-kernels", "triton"),
    "TORCHINDUCTOR_CACHE_DIR": ("gpu-kernels", "inductor"),
    "CUDA_CACHE_PATH": ("gpu-kernels", "cuda"),
}
TEMP_FOLDER = ("tmp",)
# ComfyUI's working folders, inside RF's cache (backends/comfy/model_paths.py sets them).
COMFY_FOLDERS = {
    "output": "comfy-output",
    "temp": "comfy-temp",
    "input": "comfy-input",
    "user": "comfy-user",
}


def redirect_tool_caches(environ=None) -> dict:
    """Point the libraries' caches and the temp folder into ``data_path("cache")``
    (child processes inherit it). Returns what was set."""
    import tempfile

    environ = os.environ if environ is None else environ
    root = data_path("cache")
    changed = {}
    for name, parts in TOOL_CACHES.items():
        if not environ.get(name):
            environ[name] = str(root.joinpath(*parts))
            changed[name] = environ[name]
    temp = root.joinpath(*TEMP_FOLDER)
    try:
        temp.mkdir(parents=True, exist_ok=True)
    except OSError:  # Read-only data folder: keep the system temp folder.
        return changed
    for name in ("TMP", "TEMP", "TMPDIR"):
        environ[name] = str(temp)
        changed[name] = str(temp)
    if environ is os.environ:
        tempfile.tempdir = str(temp)
    return changed


def prune_temp(max_age=86400, *, system_temp=None) -> int:
    """Delete day-old entries of RF's temp folder and ComfyUI's working folders, which a
    stopped program leaves, and what earlier versions left in ComfyUI's own folder and
    (``ruinedfooocus-*``) in the system temp folder."""
    import shutil
    import time

    now = time.time()
    removed = 0
    comfy = APP_ROOT / "repositories" / "ComfyUI"
    places = [(data_path("cache", *TEMP_FOLDER), "*")]
    places += [(data_path("cache", COMFY_FOLDERS[kind]), "*") for kind in ("output", "temp")]
    places += [
        (data_path("cache", COMFY_FOLDERS["input"]), "rf-*"),
        (comfy / "temp", "ComfyUI_temp_*"),
        (comfy / "input", "rf-*"),
    ]
    if system_temp:
        places.append((Path(system_temp), "ruinedfooocus-bootstrap-*"))
    for folder, pattern in places:
        try:
            entries = list(folder.glob(pattern))
        except OSError:
            continue
        for entry in entries:
            try:
                if now - entry.lstat().st_mtime < max_age or entry.is_symlink():
                    continue
                if entry.is_dir():
                    shutil.rmtree(entry)
                else:
                    entry.unlink()
                removed += 1
            except OSError:  # In use by another process.
                continue
    return removed


def ensure_app_directory(*parts, existing_links=False):
    """Recreate only owned data leaves, without following links or missing mounts.

    With existing_links, a link or junction the user already placed (a models
    folder on another drive) is used as the directory it leads to; nothing is
    ever created through a link that is missing its target.
    """
    relative = Path(*parts)
    if (
        relative.is_absolute()
        or not relative.parts
        or relative.parts[0] not in {"settings", "outputs", "cache", "presets", "models"}
        or ".." in relative.parts
    ):
        raise ValueError("Not an application-owned storage directory")
    configured = os.environ.get("RF_DATA_DIR")
    base = Path(configured).expanduser() if configured else APP_ROOT
    if not base.is_absolute():
        base = APP_ROOT / base
    base = Path(os.path.abspath(base))
    # An explicit missing data root may be an unmounted drive, not a new folder.
    # Only its known children are recovered automatically.
    cursor = base
    for index, part in enumerate((None, *relative.parts)):
        if part is not None:
            cursor = cursor / part
        try:
            status = cursor.lstat()
        except FileNotFoundError:
            if index == 0:
                raise
            cursor.mkdir(exist_ok=True)
            status = cursor.lstat()
        if stat.S_ISLNK(status.st_mode) or getattr(status, "st_file_attributes", 0) & 0x400:
            if not existing_links:
                raise OSError(
                    f"Application storage cannot follow a link or reparse point: {cursor}"
                )
            if not cursor.is_dir():
                raise NotADirectoryError(f"The link does not lead to a folder: {cursor}")
            continue
        if not stat.S_ISDIR(status.st_mode):
            raise NotADirectoryError(str(cursor))
    return cursor


def resource_path(*parts):
    return RESOURCE_ROOT.joinpath(*parts)


def settings_path(profile=None):
    if profile in (None, "", "default"):
        return data_path("settings", "settings.json")
    return data_path("settings", profile, "settings.json")


def asset_path(name):
    return ASSET_ROOT / name


def startup_marker(name):
    """Read legacy clone markers, but create new markers in writable data."""
    writable = data_path(name)
    legacy = APP_ROOT / name
    return legacy if not writable.exists() and legacy.exists() else writable


def legacy_model_path(value):
    path = Path(value).expanduser()
    # One resolution of the joined path; resolving the data root first as well
    # gave the same result at twice the cost (called for every model listing).
    return path if path.is_absolute() else data_path("modules", path)


def content_roots(kind, legacy):
    """User entries override bundled entries with the same relative identity.

    New user locations take precedence over the old folder; neither is moved or
    modified by discovery. The bundled folder is always read-only to the loader.
    """
    return (resource_path(kind), data_path(legacy), data_path(kind))
