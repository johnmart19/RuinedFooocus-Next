"""Assets of the official workflow templates, through the package's own API.

`comfyui-workflow-templates` ships its media (thumbnails, audio samples, inputs)
across several bundle packages; `comfyui_workflow_templates_core` reads the
manifest and resolves each template's declared assets to files
(`get_template_entry`, `get_asset_path`, `iter_assets`). RF asks it instead of
globbing the bundles' folders, so a reorganised bundle layout keeps working.
"""

from __future__ import annotations

import functools
from pathlib import Path


def _core():
    try:
        import comfyui_workflow_templates_core as core
    except ImportError:  # Templates package not installed (CPU tests, early start).
        return None
    return core


def template_assets(template_id: str, suffix: str) -> list[Path]:
    """The installed asset files of ``template_id`` ending in ``suffix`` (".webp",
    ".mp3"), the first numbered one ("-1") first."""
    core = _core()
    if core is None or not template_id:
        return []
    try:
        entry = core.get_template_entry(template_id)
    except (KeyError, ValueError, LookupError):
        return []
    if entry is None:
        return []
    found = []
    for asset in getattr(entry, "assets", ()) or ():
        name = getattr(asset, "filename", "")
        if not name.lower().endswith(suffix):
            continue
        try:
            path = Path(core.get_asset_path(template_id, name))
        except (FileNotFoundError, KeyError, ValueError):
            continue
        if path.is_file():
            found.append(path)
    return sorted(found, key=lambda path: (not path.stem.endswith("-1"), path.name))


@functools.lru_cache(maxsize=1)
def media_roots() -> tuple[Path, ...]:
    """Folders holding template media, for the file server's allow list."""
    core = _core()
    if core is None:
        return ()
    roots = set()
    try:
        for _name, path in core.iter_assets():
            roots.add(Path(path).resolve().parent)
    except Exception:  # A broken bundle: no template media served.
        return ()
    return tuple(sorted(roots))
