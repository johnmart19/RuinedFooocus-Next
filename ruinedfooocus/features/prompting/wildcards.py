"""Shared wildcard discovery, with user roots preceding shipped defaults."""

import os
from pathlib import Path
from functools import lru_cache
import locale

from ruinedfooocus.core.paths import APP_ROOT, data_path, resource_path


def wildcard_roots(directories=None):
    if directories is None:
        directories = ["wildcards"]
    elif isinstance(directories, (str, os.PathLike)):
        directories = [directories]
    roots = []
    for directory in directories:
        root = Path(directory).expanduser()
        root = root.resolve() if root.is_absolute() else data_path(root)
        if root not in roots:
            roots.append(root)
    # Retain user files left in the former bundled location without migrating them.
    for official in (APP_ROOT / "wildcards_official", resource_path("wildcards")):
        if official not in roots:
            roots.append(official)
    return roots


def wildcard_files(directories=None):
    files = {}
    for root in wildcard_roots(directories):
        for file in sorted(root.rglob("*.txt")):
            files.setdefault(file.stem, file)
    return files


@lru_cache(maxsize=32)
def _read_choices(filename, mtime_ns, size):
    content = Path(filename).read_bytes()
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:  # Saved by an older editor in the system's own encoding.
        text = content.decode(locale.getpreferredencoding(False), errors="replace")
    return tuple(
        word.strip()
        for word in text.splitlines()
        # Indented comments are comments too; blank lines stay intentional choices.
        if not word.lstrip().startswith("#")
    )


def wildcard_choices(path):
    """Cache file contents by cheap filesystem identity, not generation-time hashes."""
    path = Path(path).resolve()
    stat = path.stat()
    return _read_choices(str(path), stat.st_mtime_ns, stat.st_size)
