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
ASSET_ROOT = PACKAGE_ROOT / "ui" / "assets"


def source_checkout(root):
    """Git is a file in a worktree, a directory in a conventional clone."""
    return (Path(root) / ".git").exists()


def data_path(*parts):
    configured = os.environ.get("RF_DATA_DIR")
    base = Path(configured).expanduser() if configured else APP_ROOT
    if not base.is_absolute():
        base = APP_ROOT / base
    return base.joinpath(*parts).resolve()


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
