"""Validate Library selections and saved resources without loading model weights."""

import math
from pathlib import Path
import re

from ruinedfooocus.features.gallery.image_metadata import read_metadata
from ruinedfooocus.features.models.model_identity import checkpoint_hashes, file_signature


def _require_still_source(path):
    from ruinedfooocus.features.models.image_scope import require_image_path

    require_image_path(path)
    # Native EXR/AVIF imports already validate a single decoded still image,
    # including the AVIF auxiliary alpha stream. Ordinary raster formats use
    # Pillow's frame count so animations cannot silently become frame zero.
    if path.suffix.lower() not in (".exr", ".avif"):
        from PIL import Image

        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) != 1:
                raise ValueError("Choose a single still image.")


def source_record(path):
    path = Path(path).resolve()
    _require_still_source(path)
    return {"path": str(path), "caption": f"{path.name}\n{path}", "signature": file_signature(path)}


def source_path(record):
    if not isinstance(record, dict) or not isinstance(record.get("path"), str):
        raise ValueError("Select an image in Gallery first.")
    path = Path(record["path"])
    from ruinedfooocus.features.models.image_scope import require_image_path

    require_image_path(path)
    try:
        unchanged = file_signature(path) == record.get("signature")
    except OSError:
        unchanged = False
    if not unchanged:
        raise ValueError(
            "The selected file changed or was removed. Refresh Gallery and select it again."
        )
    _require_still_source(path)
    return path


def resolve_resource(models, kind, name, recorded_hash=None):
    names = models.get_names(kind)
    if not isinstance(name, str) or not name:
        raise ValueError(
            "This picture was not made from a prompt here: it has no settings to use again."
        )
    expected = (
        recorded_hash.lower()
        if isinstance(recorded_hash, str)
        and re.fullmatch(r"[a-fA-F0-9]{64}|[a-fA-F0-9]{10}", recorded_hash)
        else None
    )
    normalized = name.replace("\\", "/").casefold()
    candidates = [n for n in names if n.replace("\\", "/").casefold() == normalized]
    if not candidates:
        candidates = [
            n
            for n in names
            if Path(n.replace("\\", "/")).name.casefold()
            == Path(name.replace("\\", "/")).name.casefold()
        ]
    if not candidates and not Path(name).suffix:
        # A1111-style text names a model by its file stem.
        candidates = [
            n
            for n in names
            if Path(n.replace("\\", "/")).stem.casefold()
            == Path(name.replace("\\", "/")).name.casefold()
        ]

    def matches(candidate):
        if not models.get_file(kind, candidate):
            return False
        if not expected:
            return True
        info = models.get_models_by_path(kind, candidate, fetch=False)
        recorded = checkpoint_hashes(info).get("SHA256", "").lower()
        if len(expected) == 10:
            # An AutoV2 hash is the SHA-256 prefix; an unhashed same-named file keeps
            # the name match rather than hashing gigabytes during a UI action.
            return recorded.startswith(expected) if recorded else candidate in candidates
        return recorded == expected

    found = [candidate for candidate in candidates if matches(candidate)]
    if not found and expected:
        found = [
            candidate for candidate in names if candidate not in candidates and matches(candidate)
        ]
    if len(found) != 1:
        raise ValueError(
            f"Cannot uniquely match the saved {kind} resource: {name}. Install/refresh the recorded file or choose a model manually."
        )
    return found[0]


# What a pasted setup sets for its own model only: another model needs its own.
_MODEL_SAMPLING = ("steps", "cfg", "clip_skip", "sampler_name", "scheduler")


def pasted_setup(text, models):
    """(setup, name of its model when that is not installed) from the generation
    parameters Civitai, Forge and A1111 copy as text."""
    from ruinedfooocus.features.gallery.generation_parameters import parse_generation_text

    setup = parse_generation_text(text)
    if setup is None:
        raise ValueError(
            "Paste generation parameters that end with a settings line starting with Steps:"
        )
    name, digest = setup.pop("base_model_name", None), setup.pop("base_model_hash", None)
    missing = None
    if name:
        try:
            setup["base_model_name"] = resolve_resource(models, "checkpoints", name, digest)
        except ValueError:
            missing = name
    if "base_model_name" not in setup:
        for key in _MODEL_SAMPLING:
            setup.pop(key, None)
    return setup, missing


def resolve_setup(value, models):
    metadata = read_metadata(value)
    if metadata is None or not isinstance(metadata["prompt"], str):
        raise ValueError("Select an image with valid generation metadata first.")
    metadata.setdefault("negative", "")
    if not isinstance(metadata["negative"], str):
        raise ValueError("The saved negative prompt must be text.")
    saved = str(metadata.get("base_model_name") or "")
    from ruinedfooocus.features.generation.audiocpp_pipeline import model_id

    if model_id(saved):
        # An audio.cpp model: Create selects it while its package is installed.
        from ruinedfooocus.backends.audiocpp import models as audiocpp_models

        _spec, package = audiocpp_models.find_package(model_id(saved))
        if package is None or not audiocpp_models.is_installed(package):
            raise ValueError(f"Install the audio.cpp model {model_id(saved)} in Models first.")
        checkpoint = saved
    elif metadata.get("comfy_as_is"):
        # A workflow run as shipped (Editor) used its own models, not a checkpoint.
        checkpoint = None
    else:
        checkpoint = resolve_resource(
            models, "checkpoints", metadata.get("base_model_name"), metadata.get("base_model_hash")
        )
    loras = []
    entries = metadata.get("loras") or []
    if not isinstance(entries, list):
        raise ValueError("Invalid saved LoRA list.")
    for entry in entries:
        if isinstance(entry, dict):
            name, weight, digest = entry.get("name"), entry.get("weight"), entry.get("hash")
        elif (
            isinstance(entry, (tuple, list))
            and len(entry) == 2
            and isinstance(entry[1], str)
            and " - " in entry[1]
        ):
            weight, name = entry[1].split(" - ", 1)
            digest = entry[0]
        else:
            raise ValueError("Invalid saved LoRA entry.")
        if name in (None, "None", ""):
            continue
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            raise ValueError("Saved LoRA weights must be finite numbers.") from None
        if not math.isfinite(weight):
            raise ValueError("Saved LoRA weights must be finite numbers.")
        loras.append((resolve_resource(models, "loras", name, digest), weight))
    return metadata, checkpoint, loras
