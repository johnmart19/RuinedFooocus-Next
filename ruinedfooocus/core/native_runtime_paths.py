"""Where the engines RF installs (llama.cpp, audio.cpp...) are kept."""

from pathlib import Path

from ruinedfooocus.core.paths import data_path

FAMILIES = ("llama.cpp", "audio.cpp", "onnx", "sdcpp", "sculta")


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
