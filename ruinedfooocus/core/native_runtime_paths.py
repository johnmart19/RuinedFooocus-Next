"""Persistent native installations and explicit non-destructive cache migration.

Call migration only while native workers/installers are stopped. Discovery never
migrates; a lock cannot stop an older app writing its legacy cache.
"""

import json
from pathlib import Path
import stat

from ruinedfooocus.core.paths import data_path

FAMILIES = ("llama.cpp", "audio.cpp", "onnx", "sdcpp", "sculta")
MAX_ENTRIES = 100_000
MAX_BYTES = 64 * 1024**3


def native_runtime_root(name, *parts, data_root=None):
    """Resolve installed payloads/receipts without creating or moving anything."""
    if name not in FAMILIES:
        raise ValueError(f"Unknown native runtime family: {name}")
    root = Path(data_root) if data_root is not None else data_path()
    base = root / "repositories" / name
    result = base.joinpath(*parts)
    if not result.resolve().is_relative_to(base.resolve()):
        raise ValueError("Native runtime path escapes its repository")
    return result


def _plain(path):
    status = path.lstat()
    if path.is_symlink() or getattr(status, "st_file_attributes", 0) & 0x400:
        raise RuntimeError(f"Runtime migration refuses symlink/reparse paths: {path}")
    if not (stat.S_ISDIR(status.st_mode) or stat.S_ISREG(status.st_mode)):
        raise RuntimeError(f"Runtime migration refuses special files: {path}")
    return status


def _json(path):
    if path.stat().st_size > 16 * 1024**2:
        raise RuntimeError(f"Runtime receipt is oversized: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise RuntimeError(f"Runtime receipt is invalid: {path}")
    return value
