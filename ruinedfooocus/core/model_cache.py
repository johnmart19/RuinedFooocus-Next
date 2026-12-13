"""Where a model's cached metadata, preview and trigger words live.

Files directly in a model folder keep their plain name, as before. Files in a
subfolder keep that subfolder too, so `sdxl/style.safetensors` and
`sd15/style.safetensors` no longer share one record, preview and keyword file.
"""

import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil

# Everything kept per model beside its .json record.
_COMPANION_SUFFIXES = (".txt", ".jpeg", ".jpg", ".png", ".webp", ".gif", ".mp4", ".webm")


def cache_key(name):
    """The relative cache location for a model name, never outside the cache folder."""
    text = str(name).replace("\\", "/")
    if PureWindowsPath(text).drive or text.startswith("/"):
        # An absolute path has no model-folder name; only its file name is known.
        return Path(PurePosixPath(text).name)
    parts = [part for part in PurePosixPath(text).parts if part not in ("", ".", "..")]
    return Path(*parts) if parts else Path(PurePosixPath(text).name)


def cache_file(cache_dir, name):
    return Path(cache_dir) / cache_key(name)


def relative_name(path, roots):
    """A model file's name within the first model folder that holds it."""
    path = Path(path)
    if not path.is_absolute():
        return path.as_posix()
    for root in roots:
        try:
            return path.relative_to(Path(root)).as_posix()
        except ValueError:
            continue
    return path.name


def adopt_legacy_record(cache_dir, name, signature):
    """Move an older flat record to a subfolder model's own location, when it is its own.

    The flat record was shared by every model with this file name, so it is only
    taken over when the file signature it recorded is exactly this file's; the
    others then fetch their own. Returns the cache file without its suffix.
    """
    target = cache_file(cache_dir, name)
    key = cache_key(name)
    if len(key.parts) < 2 or target.with_suffix(".json").exists():
        return target
    legacy = Path(cache_dir) / key.name
    record = legacy.with_suffix(".json")
    try:
        data = json.loads(record.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return target
    if not isinstance(data, dict) or data.get("_rf_file_signature") != list(signature):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".json", *_COMPANION_SUFFIXES):
        source = legacy.with_suffix(suffix)
        if source.is_file() and not target.with_suffix(suffix).exists():
            shutil.copy2(source, target.with_suffix(suffix))
    return target


def model_cache_file(models, model_type, path, *, source=None):
    """Where a model's record, preview and words are kept, without a suffix.

    Reads the scanner's cache folders and model folders; with the model file as
    source, a subfolder model takes over its older flat record when it is its own.
    """
    directory = Path(models.cache_paths[model_type])
    roots = (getattr(models, "model_dirs", None) or {}).get(model_type, ())
    name = relative_name(path, roots)
    if source is not None and len(cache_key(name).parts) > 1:
        from ruinedfooocus.features.models.model_identity import file_signature

        try:
            return adopt_legacy_record(directory, name, file_signature(source))
        except OSError:
            pass
    return cache_file(directory, name)
