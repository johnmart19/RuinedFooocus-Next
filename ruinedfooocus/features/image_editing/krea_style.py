"""Captured model-only Krea2 style LoRA; native loaders own weight application."""

from dataclasses import dataclass
import math
from pathlib import PurePosixPath

KEY = "_native_krea_style"
DEFAULT_LORA = "krea2_style_reference.safetensors"
FIELDS = ("krea_style_lora", "krea_style_strength")
DEFAULTS = dict(krea_style_lora=DEFAULT_LORA, krea_style_strength=1.0)


@dataclass(frozen=True)
class KreaStyle:
    name: str
    strength: float


def values(data):
    name = data.get("krea_style_lora")
    if name is None or name == "":
        name = DEFAULT_LORA
    if not isinstance(name, str):
        raise ValueError("Choose a Krea style LoRA by its relative local filename.")
    name = name.replace("\\", "/")
    path = PurePosixPath(name)
    if path.is_absolute() or ":" in name or ".." in path.parts or len(name) > 512:
        raise ValueError("Choose a Krea style LoRA by its relative local filename.")
    strength = data.get("krea_style_strength")
    if strength is None:
        strength = 1.0
    if (
        type(strength) not in (int, float)
        or not math.isfinite(strength)
        or not -10 <= strength <= 10
    ):
        raise ValueError("Krea style LoRA strength must be finite and between -10 and 10.")
    return KreaStyle(name, float(strength))


def capture_assets(data, manager, models, controls):
    from ruinedfooocus.features.generation.image_preparation import (
        _artifact,
        _control_checkpoint_family,
    )
    from ruinedfooocus.features.models.image_components import ALIASES

    result = dict(data)
    result.pop(KEY, None)
    result.pop("native_krea_style", None)
    if (controls or {}).get("type") != "edit":
        # The panel always sends its values; they only apply to Krea 2 edits.
        for key in FIELDS:
            result.pop(key, None)
        return result, ()
    family = _control_checkpoint_family(models, result.get("base_model_name"))
    family = ALIASES.get(family, family)
    active = (
        family == "Krea2"
        and (controls or {}).get("type") == "edit"
        and result.get("native_edit_recipe", "auto") in ("auto", "krea2-style")
    )
    if not active:
        # The panel always sends its values; they only apply to Krea 2 edits.
        for key in FIELDS:
            result.pop(key, None)
        return result, ()
    if result.get("input_image") is None or result.get("inpaint_toggle"):
        raise ValueError("Krea style references require a primary image without an inpaint mask.")
    plan = values(result)
    item = _artifact(manager, "krea-style-lora", "loras", plan.name)
    result.update(krea_style_lora=plan.name, krea_style_strength=plan.strength)
    result[KEY] = plan
    return result, (item,)
