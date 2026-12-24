"""GGUF models split into parts (``name-00001-of-00003.gguf``).

llama.cpp loads every part when given the first one, if all parts sit in the same
folder. RF shows such a model once, by its first part, and calls it installed only
when every part is present.
"""

import re
from pathlib import Path

_SPLIT = re.compile(r"^(?P<stem>.+)-(?P<index>\d{5})-of-(?P<count>\d{5})\.gguf$", re.IGNORECASE)


def part(name) -> tuple[str, int, int] | None:
    """``(stem, index, count)`` of a split part's file name, else None."""
    match = _SPLIT.match(Path(str(name)).name)
    if match is None:
        return None
    index, count = int(match["index"]), int(match["count"])
    if not 1 <= index <= count:
        return None
    return match["stem"], index, count


def whole_name(name) -> str:
    """The model's file name without its part: "Qwen-00001-of-00002.gguf" is "Qwen.gguf"."""
    found = part(name)
    return f"{found[0]}.gguf" if found else Path(str(name)).name


def is_later_part(name) -> bool:
    """A second or later part: never listed or loaded on its own."""
    found = part(name)
    return found is not None and found[1] > 1


def part_names(name) -> list[str]:
    """Every part's file name for a split model (just ``name`` when not split)."""
    found = part(name)
    if found is None:
        return [Path(str(name)).name]
    stem, _, count = found
    return [f"{stem}-{index:05d}-of-{count:05d}.gguf" for index in range(1, count + 1)]


def missing_parts(path) -> list[str]:
    """The part files not next to ``path`` (empty for a complete or unsplit model)."""
    folder = Path(path).parent
    return [name for name in part_names(path) if not (folder / name).is_file()]
