"""Offline presentation of scanned adapters; the caller supplies their verified kind.

No weights, hashes, remote URLs or model service are opened while building cards.
Metadata sidecars and the existing preview cache remain the source of publisher art.
"""

from functools import lru_cache
import hashlib
import threading
import io
from pathlib import Path

from PIL import Image

from ruinedfooocus.core.paths import asset_path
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


DEFAULT_PREVIEW_ROLES = {
    "image-model": ("Image model", "Image models"),
    "chat-model": ("Chat model", "Chat models"),
    "vision-projector": ("Vision / projectors", "Vision projector"),
    "text-encoder": ("Text encoder", "Text encoders"),
    # Detection (the face detector) reuses the lens-and-sensor artwork until it has its own.
    "vision-encoder": ("Vision encoder", "Vision encoders", "Detection"),
    "vae": ("VAE", "VAEs"),
    "lora": ("LoRA", "LoRAs"),
    "embedding": ("Embedding", "Embeddings"),
    "controlnet": ("ControlNet",),
    "model-patch": ("Model patch", "Model patches"),
    "upscaler": ("Upscaler", "Upscalers"),
    "latent-upscaler": ("Latent upscaler", "Latent upscalers"),
    "depth": ("Depth",),
    "background-removal": ("Background removal",),
    "face-restoration": ("Face restoration",),
    "model-component": ("Model component", "Component"),
}
_DEFAULT_ROLES = {
    label.casefold(): slug for slug, labels in DEFAULT_PREVIEW_ROLES.items() for label in labels
}


@lru_cache(maxsize=16)
def _bundled_default(path, signature):
    data = Path(path).read_bytes()
    return data, hashlib.sha256(data).hexdigest()


def _default_artwork(kind):
    slug = _DEFAULT_ROLES.get(str(kind).casefold(), "model-component")
    path = asset_path(f"model-previews/{slug}.jpeg")
    data, revision = _bundled_default(str(path), tuple(file_signature(path)))
    return slug, data, revision


@lru_cache(maxsize=16)
def _placeholder_image(data):
    with Image.open(io.BytesIO(data)) as image:
        return image.convert("RGB")


def _placeholder(kind):
    """Conceptual category artwork; the UI supplies its localized default label."""
    return _placeholder_image(_default_artwork(kind)[1])


_default_lock = threading.Lock()


def resource_preview(path, kind, cache_dir=None):
    """Prefer local author artwork, then reuse the shared cached-thumbnail lookup."""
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
    return _placeholder(kind).copy()
