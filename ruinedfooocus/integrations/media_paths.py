"""Explicit owner-UI media roots when mutable data is outside the application."""

from pathlib import Path
import time
from urllib.parse import quote

from ruinedfooocus.core.cache_contract import configured_cache_root
from ruinedfooocus.core.paths import asset_path

PUBLIC_CACHE_MEDIA = (
    "card-previews",
    "catalogue-previews",
    "default-previews",
    "native-image-previews",
    "native-image-exports",
    "library-thumbnails",
    "editor-sessions",
    "uploads",
    "thumbnails",
    "chat-attachments",
)


def upload_folder(manager=None):
    """Application-owned upload cache directory."""
    folder = configured_cache_root(manager) / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def unlocked_folder(manager=None, max_age=86400):
    """Where the copies of protected PDFs without their password are, for the open chat that
    asks about them. Day-old ones are deleted here: at every start and with every new one."""
    folder = Path(upload_folder(manager)) / "unlocked"
    folder.mkdir(exist_ok=True)
    for path in folder.glob("*.pdf"):
        try:
            if time.time() - path.stat().st_mtime > max_age:
                path.unlink()
        except OSError:  # Being read, or gone already.
            continue
    return folder


def media_file_url(path, *, base_url="", thumb=False):
    """Build an authenticated backend media URL for any allowed file path."""
    resolved = Path(path).resolve()
    query = "path=" + quote(resolved.as_posix(), safe="/:")
    if thumb:
        query += "&thumb=1"
    prefix = base_url.rstrip("/") if base_url else ""
    return f"{prefix}/api/v1/media/file?{query}"


def owner_media_paths(manager, models, settings):
    """Retain existing media access and add only dedicated application media leaves."""
    cache = configured_cache_root(manager)
    roots = [
        upload_folder(manager),
        asset_path("."),
        manager.model_paths["temp_outputs_path"],
    ]
    from ruinedfooocus.core import rescue

    roots.extend(rescue.served_paths())
    roots.extend(models.cache_paths.values())
    roots.extend(settings.get("archive_folders", []))
    for name in PUBLIC_CACHE_MEDIA:
        candidate = (cache / name).resolve()
        # A redirected leaf must not turn this allowlist into access to private data.
        if candidate.is_relative_to(cache):
            roots.append(candidate)
    return list(dict.fromkeys(str(Path(root).expanduser().resolve()) for root in roots))
