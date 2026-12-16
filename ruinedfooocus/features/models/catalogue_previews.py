"""Bounded publisher artwork for exact catalogue identities, without weight reads."""

import functools
from pathlib import Path
import re
import threading

from PIL import Image

from ruinedfooocus.features.models.model_previews import (
    valid_preview,
    write_preview,
)
from ruinedfooocus.features.models import model_sources


def _read(url, limit):
    return model_sources.hf_metadata.read(url, limit)


_PREVIEW_DEPRIORITIZED = (
    "logo",
    "badge",
    "icon",
    "diagram",
    "architecture",
    "flowchart",
    "workflow",
    "license",
    "benchmark",
    "chart",
    "graph",
    "plot",
    "loss",
    "table",
    "qr",
    "qrcode",
    "wechat",
    "discord",
    "twitter",
    "github",
)
_PREVIEW_PREFERRED = (
    "preview",
    "cover",
    "thumb",
    "sample",
    "example",
    "showcase",
    "demo",
    "output",
    "result",
    "gallery",
    "hero",
    "banner",
)


def _preview_rank(filename):
    """Prefer real showcase/preview raster artwork over logos, diagrams, or GIFs."""
    lower = filename.lower()
    suffix = Path(lower).suffix
    is_gif = suffix == ".gif"
    tokens = set(re.findall(r"[a-z0-9]+", lower))
    is_deprioritized = bool(tokens.intersection(_PREVIEW_DEPRIORITIZED))
    is_preferred = bool(tokens.intersection(_PREVIEW_PREFERRED))
    return (is_gif, is_deprioritized, not is_preferred, filename)


_template_lock = threading.Lock()


def _template_thumbnail(stem):
    """The installed official thumbnail of a ComfyUI workflow template, if any."""
    import importlib.util

    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.origin:
        return None
    packages = Path(spec.origin).resolve().parent.parent
    for candidate in sorted(
        packages.glob(f"comfyui_workflow_templates_media_*/templates/{stem}-*.webp"),
        key=lambda path: (not path.name.endswith("-1.webp"), path.name),
    ):
        if candidate.is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=1)
def _templates_by_model_file():
    """Map model file names to the official templates that load them (still images first)."""
    import importlib.util

    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.origin:
        return {}
    found = {}
    folder = Path(spec.origin).resolve().parent / "templates"
    for path in sorted(
        folder.glob("*.json"),
        key=lambda p: (not p.name.startswith("image_"), p.name),
    ):
        if path.name == "index.json":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue
        for name in set(
            re.findall(r'"name"\s*:\s*"([^"/\\]+\.(?:safetensors|gguf|ckpt|pth))"', text)
        ):
            found.setdefault(name, path.stem)
    return found


def _class_template(model_class):
    """The most used text-to-image template of a ComfyUI model class, or None."""
    try:
        from ruinedfooocus.backends.comfy import template_classes
        from ruinedfooocus.features.generation.comfy_templates import template_index

        index = template_index()
        found = [
            (-int((index.get(name) or {}).get("usage") or 0), name)
            for name in template_classes.templates_for(model_class)
            if "Text to Image" in ((index.get(name) or {}).get("tags") or [])
        ]
    except Exception:  # No template data here: no preview.
        return None
    return min(found)[1] if found else None


def template_preview(family, cache_dir, filename=None):
    """Preview from the official ComfyUI template for the model.

    For models whose publisher page offers none to an anonymous read (a gated
    repository such as Ideogram 4.6). The template that loads this exact file,
    else the text-to-image template of the model's ComfyUI class. Local and
    offline; the copy lives in the served card-preview cache.
    """
    if not (family or filename) or not cache_dir:
        return None
    stem = _templates_by_model_file().get(Path(str(filename)).name) if filename else None
    if stem is None and family:
        stem = _class_template(str(family))
    thumbnail = _template_thumbnail(stem) if stem else None
    if thumbnail is None:
        return None
    destination = Path(cache_dir) / "card-previews" / f"template-{stem}.jpeg"
    with _template_lock:
        if not valid_preview(destination):
            try:
                write_preview(thumbnail.read_bytes(), destination)
            except (OSError, ValueError, Image.DecompressionBombError):
                return None
    return str(destination)
