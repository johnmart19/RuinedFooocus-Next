"""Persistent native installations and explicit non-destructive cache migration.

Call migration only while native workers/installers are stopped. Discovery never
migrates; a lock cannot stop an older app writing its legacy cache.
"""

from pathlib import Path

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
