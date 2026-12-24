"""Model display names are presentation; filenames remain the selection identity."""

from collections import Counter
from pathlib import Path
import hashlib
import re

from ruinedfooocus.core.translation_manager import localize, request_locale
from ruinedfooocus.features.models.image_scope import retired_family
from ruinedfooocus.features.models.utility_models import is_image_utility


def catalogue_label(metadata):
    """The catalogue's readable name for a file verified against a catalogue entry.

    Hugging Face sources have no display title, so without it a card shows the
    repository id (for example "ideogram-ai/Ideogram-4.6-dev-Comfy").
    """
    source = metadata.get("_rf_verified_native_source")
    artifact = source.get("artifact") if isinstance(source, dict) else None
    if not isinstance(artifact, str) or not artifact:
        return None
    from ruinedfooocus.features.models.model_registry import load_registry

    try:
        row = load_registry().artifact(artifact)
    except (OSError, ValueError, KeyError):
        return None
    label = row.get("label") if row else None
    return label if isinstance(label, str) and label.strip() else None


# How a file stores its numbers, which says nothing about what it draws.
_FORMAT_WORD = re.compile(
    r"^(?:int[48]|fp(?:8|16|32)(?:mixed)?|bf16(?:mix)?|convrot|scaled|e4m3fn|pruned|gptq|rco|dit)$",
    re.I,
)
_NAMES = {
    "pixal3d": "Pixal3D",
    "hunyuan3d": "Hunyuan3D",
    "trellis": "TRELLIS",
    "omnigen2": "OmniGen2",
    "minimax": "MiniMax",
    "moss": "MOSS",
    "h3": "H3",
    "sft": "SFT",
    "mv": "multi-view",
    "multiview": "multi-view",
}


def file_label(name, *, formats=False):
    """A file's name as words: "boogu_image_edit_int8_convrot" is "Boogu Image Edit".
    ``formats`` keeps how it is stored, to tell two versions of one model apart."""
    stem = re.sub(r"(?:[ _.-]+[a-f0-9]{8,64})$", "", Path(name).stem, flags=re.I)
    words = stem.replace("_", " ").split()
    if re.search("[A-Z]", re.sub(r"\dB(?![A-Za-z])", "", stem)):  # Written with care.
        kept = [word for word in words if formats or not _FORMAT_WORD.match(word)]
        return " ".join(kept or words) or Path(name).stem
    words = [part for word in words for part in word.split("-")]
    kept = [word for word in words if formats or not _FORMAT_WORD.match(word)] or words
    return (
        " ".join(
            word
            if _FORMAT_WORD.match(word)
            else _NAMES.get(word)
            or (word[:1].upper() + word[1:] if re.match(r"[a-z]{3,}", word) else word)
            for word in kept
        )
        or Path(name).stem
    )


def model_label(name, metadata=None):
    metadata = metadata or {}
    model = metadata.get("model")
    title = model.get("name") if isinstance(model, dict) else None
    header = metadata.get("__metadata__", {})
    header = header if isinstance(header, dict) else {}
    title = (
        metadata.get("rf_display_name")
        or title
        or metadata.get("modelspec.title")
        or header.get("modelspec.title")
        or catalogue_label(metadata)
        or metadata.get("hf_repo_id")
    )
    if not isinstance(title, str) or not title.strip():
        return file_label(name)
    title = " ".join(title.strip(" ✨★☆⭐").split())
    # Publisher titles often list every merge ancestor after the primary name.
    short = re.sub(r"\s+trained$", "", title.split(" + ", 1)[0], flags=re.IGNORECASE)
    short = short if len(short) <= 80 else short[:77] + "…"
    version = metadata.get("name")
    if isinstance(version, str) and version.strip() and version.casefold() not in short.casefold():
        version = " ".join(version.replace("_", " ").split())
        separator = " " if version.lower().startswith("v") else " · "
        short += separator + version
    return short


def checkpoint_records(names, metadata=None, query=""):
    records = []
    for name in names:
        info = metadata(name) if metadata else {}
        if retired_family(info.get("baseModel")) or is_image_utility(info):
            continue
        if info.get("baseModel") == "SDXLRefiner":
            continue  # Only finishes an SDXL image; chosen under SDXL base -> refiner.
        records.append(
            {"name": name, "label": model_label(name, info), "family": info.get("baseModel")}
        )
    counts = Counter(record["label"] for record in records)
    for record in records:
        if counts[record["label"]] > 1 and record["label"] == file_label(record["name"]):
            record["label"] = file_label(record["name"], formats=True)
    counts = Counter(record["label"] for record in records)
    seen = Counter()
    for record in records:
        label = record["label"]
        seen[label] += 1
        if counts[record["label"]] > 1:
            record["label"] += f" · {seen[label]}"
        record["caption"] = resource_caption(record["label"], record["name"])
    search = (query or "").casefold().strip()
    return [r for r in records if search in (r["label"] + " " + r["name"]).casefold()]


def resource_caption(label, identity):
    # Hash only the selection identity string, never weights. The short visible
    # ID rejects queued clicks after a same-title file replaces a gallery item.
    short_id = hashlib.sha256(str(identity).encode("utf-8")).hexdigest()[:10]
    return f"{label} · {short_id}"


def checkpoint_choices(names, selected=None, metadata=None, *, locale=None):
    names = list(names)
    choices = [(r["label"], r["name"]) for r in checkpoint_records(names, metadata)]
    if selected and selected not in [value for _, value in choices]:
        if metadata and (
            retired_family(metadata(selected).get("baseModel"))
            or is_image_utility(metadata(selected))
        ):
            return choices
        locale = locale or request_locale()
        status = (
            localize("Outside image filter", locale)
            if selected in names
            else localize("Not installed", locale)
        )
        if locale == "en":
            status = status.lower()
        choices.append((f"{model_label(selected)} ({status})", selected))
    return choices


def primary_checkpoint_selection(selected, metadata=None, *, names=(), require_installed=False):
    if require_installed and selected not in names:
        return next((record["name"] for record in checkpoint_records(names, metadata)), None)
    info = metadata(selected) if selected and metadata else {}
    if retired_family(info.get("baseModel")) or is_image_utility(info):
        return next((record["name"] for record in checkpoint_records(names, metadata)), None)
    return selected


def selected_checkpoint(records, index, caption):
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(records):
        raise ValueError("The model list changed. Select the checkpoint again.")
    selected = records[index]
    if selected["caption"] != caption:
        raise ValueError("The model list changed. Select the checkpoint again.")
    return selected["name"]


def clean_trigger_words(words):
    """A LoRA's trigger words as Civitai lists them, without the stray spaces and
    commas authors leave around them (" hanfu, long sleeves", "D-ART Style, ")."""
    cleaned = (" ".join(str(word).split()).strip(" ,") for word in words or ())
    return list(dict.fromkeys(word for word in cleaned if word))
