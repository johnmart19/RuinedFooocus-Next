"""Inspect installed chat runtimes without downloading or loading models."""

import os
from pathlib import Path
import shutil

from ruinedfooocus.core.native_runtime_paths import native_runtime_root


MAX_BUILDS = 8


def _installed_binaries():
    override = os.environ.get("LLAMA_SERVER")
    if override:
        return [Path(shutil.which(override) or override)], False
    root = native_runtime_root("llama.cpp")
    executable = "llama-server.exe" if os.name == "nt" else "llama-server"
    pending = [(root, 0)]
    found = []
    inspected = 0
    truncated = False
    while pending and len(found) <= MAX_BUILDS and inspected < 1024:
        directory, depth = pending.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    inspected += 1
                    if inspected > 1024:
                        truncated = True
                        break
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        if depth < 5 and (depth > 0 or entry.name.startswith("b")):
                            pending.append((Path(entry.path), depth + 1))
                    elif entry.name == executable and entry.is_file(follow_symlinks=False):
                        found.append(Path(entry.path))
                        if len(found) > MAX_BUILDS:
                            break
        except OSError:
            continue
    return sorted(found[:MAX_BUILDS]), truncated or bool(pending) or len(found) > MAX_BUILDS


def _build_label(binary):
    if os.environ.get("LLAMA_SERVER"):
        return "Custom llama.cpp: " + binary.name
    root = native_runtime_root("llama.cpp")
    try:
        relative = binary.relative_to(root)
        build = relative.parts[0]
    except ValueError:
        build = "cached build"
    return build + " / " + binary.parent.name


def runtime_metadata():
    """Package/cache identity only, safe for explicit global CPU mode."""
    binaries, truncated = _installed_binaries()
    lines = [
        "**llama.cpp:** "
        + (", ".join(_build_label(binary) for binary in binaries) or "not installed")
    ]
    if truncated:
        lines.append("Cached build listing limited to eight entries.")
    return "\n\n".join(lines)
