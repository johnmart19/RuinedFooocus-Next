"""Cheap catalogue projections: no downloads, weight hashing or runtime imports."""

from pathlib import Path

from ruinedfooocus.features.chat import gguf_split


def catalogue_local_file(value, downloads, roots):
    """Existing declared destination only; a custom same-named file is separate."""
    if not value or Path(value).is_absolute():
        return None
    for key in (str(value), "llm/" + str(value), "vision/" + str(value)):
        entry = downloads.get(key)
        if not isinstance(entry, dict):
            continue
        for folder in (roots or {}).get(entry.get("path"), ()):
            target = Path(folder) / entry.get("filename", "")
            if not target.is_file():  # First: finding a path's final name takes much longer.
                continue
            target = target.resolve()
            # A split GGUF counts only with every part beside it.
            if target.is_relative_to(Path(folder).resolve()) and not gguf_split.missing_parts(
                target
            ):
                return target
    return None
