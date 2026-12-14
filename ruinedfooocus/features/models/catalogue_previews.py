"""Bounded publisher artwork for exact catalogue identities, without weight reads."""

from datetime import datetime, timezone
import functools
import hashlib
from pathlib import Path
import re
import threading
from urllib.parse import urlsplit

from PIL import Image

from ruinedfooocus.core.config_io import save_json
from ruinedfooocus.features.models.model_previews import (
    VIDEO_SUFFIXES,
    valid_preview,
    write_preview,
)
from ruinedfooocus.features.models import model_sources


def preview_identity(row):
    annotation = row.get("annotation") or {}
    artifact = annotation.get("artifact") or {}
    source, digest = artifact.get("pinned_url"), artifact.get("sha256")
    if not isinstance(source, str) or not isinstance(digest, str):
        return None
    parsed = urlsplit(source)
    parts = parsed.path.strip("/").split("/")
    if (
        parsed.scheme != "https"
        or parsed.netloc != "huggingface.co"
        or parsed.query
        or parsed.fragment
        or len(parts) < 5
        or parts[2] != "resolve"
        or not re.fullmatch(r"[a-fA-F0-9]{40}", parts[3])
        or not re.fullmatch(r"[a-fA-F0-9]{64}", digest)
        or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) for name in parts[:2])
    ):
        return None
    return dict(
        source=source,
        sha256=digest.lower(),
        repository="/".join(parts[:2]),
        revision=parts[3],
        key=hashlib.sha256((source + "\0" + digest.lower()).encode()).hexdigest(),
    )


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


def fetch_registered_preview(identity, destination, *, offline=False):
    """Two bounded reads: pinned metadata, then one declared picture or clip.

    An artifact digest must match that revision's published manifest. No guessed
    repository search, social thumbnail, model bytes or model hash. A clip is
    used only when the repository declares no picture; its still frame is kept.
    """
    repository, revision = identity["repository"], identity["revision"]
    is_offline = offline if callable(offline) else lambda: offline
    metadata = model_sources.huggingface_manifest(repository, revision, offline=is_offline())
    if not isinstance(metadata, dict) or metadata.get("sha") != revision:
        return None
    siblings = metadata.get("siblings")
    if not isinstance(siblings, list) or not any(
        isinstance(row, dict)
        and isinstance(row.get("lfs"), dict)
        and isinstance(row["lfs"].get("sha256"), str)
        and row["lfs"]["sha256"].lower() == identity["sha256"]
        for row in siblings
    ):
        return None
    # Artwork addresses use the repository's current name after a rename.
    current = metadata.get("id") if isinstance(metadata.get("id"), str) else repository
    images = model_sources.extract_hf_artwork_urls(
        metadata,
        current,
        revision,
        offline=is_offline(),
        rank=_preview_rank,
    )
    if not images:
        return None
    last_error = None
    for image_url in images[:3]:
        if is_offline():
            return None
        try:
            video = Path(urlsplit(image_url).path).suffix.lower() in VIDEO_SUFFIXES
            body = _read(image_url, (48 if video else 12) * 1024 * 1024)
            # write_preview decodes and bounds a picture, animation or video.
            published = write_preview(body, destination)
            save_json(
                destination.with_suffix(".source.json"),
                dict(
                    source=identity["source"],
                    sha256=identity["sha256"],
                    revision=revision,
                    image_url=image_url,
                    checked_utc=datetime.now(timezone.utc).isoformat(),
                ),
            )
            return published
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            if not _access_refused(error):
                last_error = error
            continue
    # Artwork only in a gated repository (401/403) is not available, not a transient
    # failure: answering "none" keeps it from being requested again every few minutes.
    if last_error is not None:
        raise last_error
    return None


def _access_refused(error):
    status = getattr(getattr(error, "response", None), "status_code", None)
    return status in (401, 403)


_template_lock = threading.Lock()


def _template_thumbnail(stem):
    """The installed official thumbnail of a ComfyUI workflow template, if any."""
    import importlib.util

    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.origin:
        return None
    packages = Path(spec.origin).resolve().parent.parent
    for candidate in sorted(
        packages.glob(f"comfyui_workflow_templates_media_*/templates/{stem}-1.webp")
    ):
        if candidate.is_file():
            return candidate
    return None


@functools.lru_cache(maxsize=1)
def _templates_by_model_file():
    """Map model file names to the official still-image templates that load them."""
    import importlib.util

    spec = importlib.util.find_spec("comfyui_workflow_templates_json")
    if spec is None or not spec.origin:
        return {}
    found = {}
    folder = Path(spec.origin).resolve().parent / "templates"
    for path in sorted(folder.glob("image_*.json")):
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
