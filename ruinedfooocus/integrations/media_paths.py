"""Explicit owner-UI media roots when mutable data is outside the application."""

from pathlib import Path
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
# Model artwork caches the owner interface serves through `Models.cache_paths`.
MODEL_CACHE_MEDIA = ("checkpoints", "loras", "embeddings")


def upload_folder(manager=None):
    """Application-owned upload cache directory."""
    folder = configured_cache_root(manager) / "uploads"
    folder.mkdir(parents=True, exist_ok=True)
    return str(folder)


def media_file_url(path, *, base_url="", thumb=False):
    """Build an authenticated backend media URL for any allowed file path."""
    resolved = Path(path).resolve()
    query = "path=" + quote(resolved.as_posix(), safe="/:")
    if thumb:
        query += "&thumb=1"
    prefix = base_url.rstrip("/") if base_url else ""
    return f"{prefix}/api/v1/media/file?{query}"


def card_picture_roots(manager=None, cache=None):
    """Cache folders whose pictures a card may name by address.

    The same leaves `owner_media_paths` serves, so an address never names a
    file the interface would refuse. `cache` is the cache root when the caller
    holds it instead of a path manager.
    """
    cache = (
        Path(cache).expanduser().resolve() if cache is not None else configured_cache_root(manager)
    )
    roots = []
    for name in (*PUBLIC_CACHE_MEDIA, *MODEL_CACHE_MEDIA):
        candidate = (cache / name).resolve()
        if candidate.is_relative_to(cache):
            roots.append(candidate)
    return tuple(roots)


def card_picture(path, roots):
    """A picture descriptor for a model/style card: canonical path + served URL."""
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "url": media_file_url(resolved),
    }


def owner_media_paths(manager, models, settings):
    """Retain existing media access and add only dedicated application media leaves."""
    cache = configured_cache_root(manager)
    roots = [
        upload_folder(manager),
        asset_path("."),
        manager.model_paths["temp_outputs_path"],
    ]
    roots.extend(models.cache_paths.values())
    roots.extend(settings.get("archive_folders", []))
    for name in PUBLIC_CACHE_MEDIA:
        candidate = (cache / name).resolve()
        # A redirected leaf must not turn this allowlist into access to private data.
        if candidate.is_relative_to(cache):
            roots.append(candidate)
    return list(dict.fromkeys(str(Path(root).expanduser().resolve()) for root in roots))
