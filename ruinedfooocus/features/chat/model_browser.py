"""Cheap catalogue projections: no downloads, weight hashing or runtime imports."""

from pathlib import Path


def catalogue_local_file(value, downloads, roots):
    """Existing declared destination only; a custom same-named file is separate."""
    if not value or Path(value).is_absolute():
        return None
    for key in (str(value), "llm/" + str(value), "vision/" + str(value)):
        entry = downloads.get(key)
        if not isinstance(entry, dict):
            continue
        for folder in (roots or {}).get(entry.get("path"), ()):
            root = Path(folder).resolve()
            target = (root / entry.get("filename", "")).resolve()
            if target.is_relative_to(root) and target.is_file():
                # A split GGUF counts only with every part beside it.
                from ruinedfooocus.features.chat import gguf_split

                if not gguf_split.missing_parts(target):
                    return target
    return None
