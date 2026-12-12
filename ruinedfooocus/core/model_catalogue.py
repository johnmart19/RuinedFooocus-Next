"""Bundled model catalogue loader and validator.

ComfyUI's templates are listed live by `features/models/comfy_template_catalogue.py`.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlparse

from ruinedfooocus.core.paths import resource_path


def catalogue_directory() -> Path:
    return resource_path("model_catalogue")


def manifests_directory() -> Path:
    return resource_path("model_catalogue", "manifests")


def load_manifest(name: str) -> dict:
    """Load a multi-file downloadable manifest from resources/model_catalogue/manifests/."""
    candidate = manifests_directory() / name
    if not candidate.is_file():
        candidate = resource_path(name)
    return json.loads(candidate.read_text(encoding="utf-8"))


def load_catalogue(folder: Path | None = None) -> tuple[dict, dict[str, str]]:
    """Deterministically load all model_catalogue/*.json files and track source provenance."""
    root = Path(folder) if folder is not None else catalogue_directory()
    entries: dict = {}
    provenance: dict[str, str] = {}
    if not root.is_dir():
        return entries, provenance
    for path in sorted(root.glob("*.json"), key=lambda item: item.name.casefold()):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as error:
            print(f"Error reading {path.name}: {error}")
            continue
        if not isinstance(data, dict):
            continue
        for key, value in data.items():
            if not isinstance(value, dict):
                continue
            entries[key] = value
            provenance[key] = path.name
    return entries, provenance


def validate_catalogue(entries: dict | None = None) -> list[str]:
    """Validate catalogue entries for safe filenames, valid URLs, sizes, and SHA256."""
    if entries is None:
        entries, _ = load_catalogue()
    issues: list[str] = []
    for key, info in sorted(entries.items()):
        if not isinstance(info, dict):
            issues.append(f"{key}: entry must be a JSON object")
            continue
        url = info.get("url")
        if not isinstance(url, str) or urlparse(url).scheme not in ("https", "http"):
            issues.append(f"{key}: invalid URL {url!r}")
        folder = info.get("path")
        if not isinstance(folder, str) or not folder.startswith("path_"):
            issues.append(f"{key}: invalid path key {folder!r}")
        filename = info.get("filename")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).is_absolute()
            or ".." in Path(filename).parts
        ):
            issues.append(f"{key}: unsafe filename {filename!r}")
        size = info.get("size")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size <= 0):
            issues.append(f"{key}: size must be a positive integer")
        sha256 = info.get("sha256")
        if sha256 is not None:
            if (
                not isinstance(sha256, str)
                or len(sha256) != 64
                or any(ch not in "0123456789abcdefABCDEF" for ch in sha256)
            ):
                issues.append(f"{key}: invalid sha256 digest")
    return issues
