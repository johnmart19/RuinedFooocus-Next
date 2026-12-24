"""Offline presentation of scanned adapters; the caller supplies their verified kind.

No weights, hashes, remote URLs or model service are opened while building cards.
Metadata sidecars and the existing preview cache remain the source of publisher art.
"""

from functools import lru_cache
from pathlib import Path

from ruinedfooocus.features.models.model_identity import file_signature
from ruinedfooocus.features.models.model_previews import (
    is_warning,
    local_preview,
    valid_preview,
)


def _cache_name(path, kind=None):
    """The model's name within its model folder, which is where its cache files live.

    Uses the running app's model folders without importing app state; outside the
    app (or for a file in no model folder) the plain file name is the name.
    """
    import sys

    shared = sys.modules.get("ruinedfooocus.app.state")
    models = getattr(shared, "models", None)
    if models is not None and hasattr(models, "model_name"):
        kinds = {"LoRA": ("loras",), "Embedding": ("embeddings",)}.get(
            kind, ("loras", "embeddings")
        )
        for model_type in kinds:
            name = models.model_name(model_type, path)
            if name != Path(path).name:
                return name
    return Path(path).name


def _cache_dirs(cache_dir):
    if cache_dir is None:
        return []
    if isinstance(cache_dir, (str, Path)):
        cache_dir = [cache_dir]
    return [Path(directory) for directory in cache_dir]


@lru_cache(maxsize=256)
def _valid_preview(path, signature):
    return valid_preview(path) and not is_warning(path)


def resource_preview(path, kind, cache_dir=None):
    """The path of the author's artwork beside the file or in the preview cache, or None."""
    if kind not in ("LoRA", "Embedding"):
        raise ValueError("Choose a verified LoRA or Embedding resource kind.")
    path = Path(path)
    local = local_preview(path)
    if local:
        return local
    from ruinedfooocus.core.model_cache import cache_file

    # Only this model's own preview: a flat one may belong to a same-named model.
    name = _cache_name(path, kind)
    candidates = []
    for directory in _cache_dirs(cache_dir):
        candidates.extend(
            cache_file(directory, name).with_suffix(suffix)
            for suffix in (".jpeg", ".jpg", ".png", ".webp", ".gif")
        )
    for candidate in candidates:
        try:
            signature = tuple(file_signature(candidate))
            if _valid_preview(str(candidate), signature):
                return str(candidate)
        except OSError:
            continue
    return None
