"""Which media a model belongs to: images, video, audio or 3d.

ComfyUI's templates say it for the files they load; for anything else (a Civitai
checkpoint, a LoRA, a file in an old flat folder) the model family or base model
name decides, and images is the default.
"""

import functools
import re

from ruinedfooocus.core.model_folders import MEDIA, media_of
from ruinedfooocus.core.remembered import remembered

# Words that name a video, audio or 3D family. (?<![a-z]) and (?![a-z]) stand for word
# edges that also break at "_" and digits, as file names use them: wan_motion, wan2.1.
_W = r"(?<![a-z])"
_E = r"(?![a-z])"
_FAMILY_WORDS = (
    (
        "video",
        rf"{_W}(wan|ltxv?|ltx[ _-]?video|hunyuan[ _-]?video|hunyuanvideo|mochi|cogvideox?|svd|"
        rf"stable[ _-]?video|animatediff|kandinsky[ _-]?5|video|lumiere|cosmos[ _-]?predict|"
        rf"skyreels|framepack|vace|i2v|t2v|v2v){_E}",
    ),
    (
        "audio",
        rf"{_W}(ace[ _-]?step|stable[ _-]?audio|audio|music|speech|tts|whisper|mmaudio|foley|"
        rf"vibevoice|chatterbox|voice|kokoro|f5[ _-]?tts){_E}",
    ),
    (
        "3d",
        rf"{_W}(hunyuan[ _-]?3d|hunyuan3d|trellis2?|triposr|tripo|triposplat|"
        rf"stable[ _-]?fast[ _-]?3d|pixal3d|splat){_E}",
    ),
)


def family_media_or_none(*names) -> str | None:
    """video, audio or 3d when a family, base model or file name names one; else None."""
    text = " ".join(str(n) for n in names if n).casefold()
    for media, pattern in _FAMILY_WORDS:
        if re.search(pattern, text):
            return media
    return None


def family_media(*names) -> str:
    """The media a family, base model or file name points to; images when none says."""
    return family_media_or_none(*names) or "images"


@functools.lru_cache(maxsize=1)
def _class_media_table(_stamp) -> dict:
    """ComfyUI model class -> the media of the templates that run it."""
    from collections import Counter

    from ruinedfooocus.backends.comfy import template_classes
    from ruinedfooocus.features.models.comfy_template_catalogue import template_media

    votes: dict[str, Counter] = {}
    for template, row in template_classes.load().items():
        if row.get("class"):
            votes.setdefault(row["class"], Counter())[template_media(template)] += 1
    return {cls: count.most_common(1)[0][0] for cls, count in votes.items()}


def class_media(native_class) -> str | None:
    """The media of a ComfyUI model class (Anima -> images, WAN22 -> video)."""
    if not native_class:
        return None
    try:
        from ruinedfooocus.backends.comfy import template_classes

        table = _class_media_table(template_classes.freshness())
    except Exception:
        return family_media_or_none(native_class)
    return table.get(native_class) or family_media_or_none(native_class)


# Tensor names only a video model's weights (and LoRAs for it) have: Wan's image
# cross-attention and its block layout.
_VIDEO_KEYS = re.compile(r"cross_attn\.k_img|(^|\.)blocks\.\d+\.(self_attn|cross_attn)\.[qkvo]\b")


def weights_media(path) -> str | None:
    """The media a model file's own weights point to, whatever the file is called:
    ComfyUI's class for a full model, the training metadata or tensor names of a
    LoRA, a GGUF file's architecture. None when they don't say."""
    from pathlib import Path

    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".gguf":
            from ruinedfooocus.features.models.gguf_metadata import read_gguf_header

            _header, architecture = read_gguf_header(path)
            return family_media_or_none(architecture)
        if suffix not in (".safetensors", ".sft"):
            return None
        from ruinedfooocus.features.models.model_identity import cached_safetensors_header

        header = cached_safetensors_header(path)
    except Exception:
        return None
    try:
        from ruinedfooocus.backends.comfy.template_classes import classify

        found = class_media(classify(header))
        if found:
            return found
    except Exception:
        pass
    meta = header.get("__metadata__") or {}
    for key in (
        "modelspec.architecture",
        "ss_base_model_version",
        "ss_sd_model_name",
        "base_model",
        "ss_network_module",
    ):
        value = meta.get(key)
        if isinstance(value, str) and (found := class_media(value)):
            return found
    keys = [k for k in header if k != "__metadata__"]
    if any(_VIDEO_KEYS.search(k) for k in keys[:4000]):
        return "video"
    return None


def template_file_media() -> dict:
    """File name -> the media whose templates use it most (ties go to images first)."""
    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    root = catalogue.templates_root()
    if root is None:
        return {}
    return _template_file_media(str(root), (root / "index.json").stat().st_mtime)


@functools.lru_cache(maxsize=2)
@remembered("file media")
def _template_file_media(root_text: str, _stamp: float) -> dict:
    from pathlib import Path

    from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

    counts: dict[str, dict[str, int]] = {}
    roots = [Path(root_text)]
    own = catalogue.own_root()
    if own is not None:
        roots.append(own)
    for path in (path for root in roots for path in root.glob("*.json")):
        if path.name == "index.json":
            continue
        files = catalogue.required_files(path.stem, path.parent) or []
        for item in files:
            per = counts.setdefault(item["name"], {})
            per[item["media"]] = per.get(item["media"], 0) + 1
    return {
        name: max(MEDIA, key=lambda m, per=per: (per.get(m, 0), -MEDIA.index(m)))
        for name, per in counts.items()
    }


def file_media(path, *, family=None, template_files=None, read_weights=False, base=None) -> str:
    """Where a model file belongs: its identified family; its media folder; the templates that load a file of
    this name; the base model Civitai gives for its hash; with read_weights, what its
    weights say (a renamed or user-made Anima model is still Anima); its family and
    name; images otherwise."""
    from pathlib import Path

    # An image editor built on a video model (ChronoEdit on Wan 2.1) is an image model,
    # though ComfyUI's class for it makes video.
    from ruinedfooocus.features.generation.comfy_templates import name_variant

    if template_files and name_variant(path) and template_files.get(Path(path).name) == "images":
        return "images"
    # A detected checkpoint family takes precedence over a misplaced file.
    for identified in (family, base):
        if identified and (found := class_media(identified)):
            return found
    found = media_of(path)
    if found:
        return found
    name = Path(path).name
    if template_files and name in template_files:
        return template_files[name]
    found = family_media_or_none(base) if base else None
    if found is None and read_weights:
        found = weights_media(path)
    return found or family_media(family, name)
