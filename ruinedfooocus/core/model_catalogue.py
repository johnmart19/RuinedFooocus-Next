"""Bundled model catalogue loader and validator.

ComfyUI's templates are listed live by `features/models/comfy_template_catalogue.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

from ruinedfooocus.core.paths import resource_path


def catalogue_directory() -> Path:
    return resource_path("model_catalogue")


def manifests_directory() -> Path:
    return resource_path("model_catalogue", "manifests")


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
