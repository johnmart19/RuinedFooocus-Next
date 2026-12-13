"""Bounded native LoRA hook schedules, captured before the compute queue."""

from dataclasses import dataclass
from functools import wraps
import json
import math
from pathlib import Path, PurePosixPath

from ruinedfooocus.core.model_formats import NATIVE_STATE_DICT_SUFFIXES
from ruinedfooocus.features.models.model_identity import file_signature
from ruinedfooocus.features.image_editing import lora_hook_sources as source_recipes

KEY = "_lora_hook_plan"
MODES = ("off", "keyframes", "interpolated", "floats")
INTERPOLATIONS = ("linear", "ease_in", "ease_out", "ease_in_out")
DEFAULTS = {
    "lora_hook_mode": "off",
    "lora_hook_model": "",
    "lora_hook_model_strength": 1.0,
    "lora_hook_clip_strength": 0.0,
    "lora_hook_schedule_clip": False,
    "lora_hook_keyframes": '[{"start":0,"strength":1},{"start":0.5,"strength":0}]',
    "lora_hook_interpolation": "linear",
    "lora_hook_start": 0.0,
    "lora_hook_end": 1.0,
    "lora_hook_strength_start": 1.0,
    "lora_hook_strength_end": 0.0,
    "lora_hook_keyframe_count": 5,
    **source_recipes.DEFAULTS,
}
FIELDS = tuple(DEFAULTS)
# Explicitly reviewed native scheduled text/reference callers. Families without an
# external CLIP keep model-only hooks. New catalogue families need their own review.
CLIP_FAMILIES = frozenset(
    (
        "Anima",
        "BaseModel",
        "Boogu",
        "Chroma",
        "ChromaRadiance",
        "ErnieImage",
        "Fibo2",
        "Flux",
        "Flux2",
        "Flux2Klein4B",
        "Flux2Klein9B",
        "Flux3",
        "HiDream",
        "Ideogram4",
        "Ideogram46",
        "JoyImage",
        "Kandinsky5Image",
        "Krea2",
        "Lens",
        "LongCatImage",
        "Lumina2",
        "MageFlow",
        "MOSSImage",
        "MingImage",
        "NewBieImage",
        "Omnigen2",
        "PixelDiTT2I",
        "QwenImage",
        "QwenImage21",
        "SD20",
        "SD3",
        "SDXL",
        "SDXLRefiner",
        "SD_X4Upscaler",
        "ZImage",
    )
)


def _number(value, low, high, name):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be a finite number between {low} and {high}.")
    return float(value)


def settings(data, *, _sources=True):
    values = {key: data.get(key, default) for key, default in DEFAULTS.items()}
    if values["lora_hook_mode"] not in MODES:
        raise ValueError("Choose Off, manual, interpolated or strength-list LoRA keyframes.")
    name = values["lora_hook_model"]
    relative = PurePosixPath(str(name).replace("\\", "/"))
    if (
        not isinstance(name, str)
        or len(name) > 1024
        or (name and (relative.is_absolute() or ".." in relative.parts or ":" in name))
    ):
        raise ValueError("Choose a local scheduled LoRA from its configured folder.")
    values["lora_hook_model"] = relative.as_posix() if name else ""
    for key in ("lora_hook_model_strength", "lora_hook_clip_strength"):
        values[key] = _number(values[key], -20, 20, key)
    if type(values["lora_hook_schedule_clip"]) is not bool:
        raise ValueError("CLIP scheduling must be enabled or disabled.")
    if values["lora_hook_interpolation"] not in INTERPOLATIONS:
        raise ValueError("Choose a native LoRA hook interpolation.")
    for key in ("lora_hook_start", "lora_hook_end"):
        values[key] = _number(values[key], 0, 1, key)
    if values["lora_hook_start"] >= values["lora_hook_end"]:
        raise ValueError("Interpolated LoRA hook start must precede its end.")
    for key in ("lora_hook_strength_start", "lora_hook_strength_end"):
        values[key] = _number(values[key], 0, 10, key)
    count = values["lora_hook_keyframe_count"]
    count = _number(count, 2, 100, "LoRA keyframe count")
    if count != int(count):
        raise ValueError("Choose between 2 and 100 interpolated LoRA keyframes.")
    values["lora_hook_keyframe_count"] = int(count)
    text = values["lora_hook_keyframes"]
    if not isinstance(text, str) or len(text) > 16384:
        raise ValueError("LoRA keyframes must be a JSON list of at most 100 entries.")
    try:
        rows = json.loads(text)
    except ValueError:
        raise ValueError(
            "LoRA keyframes must be a JSON list of start and strength pairs."
        ) from None
    if not isinstance(rows, list) or not 1 <= len(rows) <= 100:
        raise ValueError("LoRA keyframes require between 1 and 100 entries.")
    keyframes = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"start", "strength"}:
            raise ValueError("Each LoRA keyframe requires only start and strength.")
        start = _number(row["start"], 0, 1, "LoRA keyframe start")
        strength = _number(row["strength"], -20, 20, "LoRA keyframe strength")
        if keyframes and start <= keyframes[-1][0]:
            raise ValueError("LoRA keyframe starts must be strictly increasing.")
        keyframes.append((start, strength))
    if keyframes[0][0] != 0:
        raise ValueError("The first manual LoRA keyframe must start at 0.")
    values["lora_hook_keyframes"] = json.dumps(
        [dict(start=start, strength=strength) for start, strength in keyframes],
        separators=(",", ":"),
    )
    values.update(source_recipes.settings(values, settings, _number, sources=_sources))
    return values, tuple(keyframes)


def replay_values(data):
    return settings(data)[0]


def capabilities(family):
    from ruinedfooocus.features.models.image_components import ALIASES, IMAGE_COMPONENTS

    family = ALIASES.get(family, family)
    return dict(
        model=family in IMAGE_COMPONENTS,
        clip=family in CLIP_FAMILIES,
        modes=list(MODES),
        source_types=list(source_recipes.SOURCE_TYPES),
        max_sources=8,
    )


def choices(manager, source_type="lora"):
    """List native state dictionaries only when enabled; never load weights/headers."""
    result = set()
    for folder in manager.get_model_folders(
        "checkpoints" if source_type == "checkpoint" else "loras"
    ):
        root = Path(folder).resolve()
        pending, seen = [root], set()
        while pending:
            directory = pending.pop().resolve()
            if not directory.is_relative_to(root) or directory in seen:
                continue
            seen.add(directory)
            try:
                children = list(directory.iterdir())
            except OSError:
                continue
            for path in children:
                if path.is_dir():
                    pending.append(path)
                elif (
                    path.suffix.lower() in NATIVE_STATE_DICT_SUFFIXES
                    and path.is_file()
                    and path.resolve().is_relative_to(root)
                ):
                    result.add(path.relative_to(root).as_posix())
    return sorted(result, key=str.casefold)


@dataclass(frozen=True)
class HookPlan:
    checkpoint: tuple
    family: str
    artifact: object
    values: tuple
    keyframes: tuple
    sources: tuple = ()

    def settings(self):
        return dict(self.values)


def capture_assets(data, manager, models, controls):
    result = dict(data)
    result.pop(KEY, None)
    result.pop("native_lora_hooks", None)
    # Off is deliberately zero file/header/native-hook work, even with a stale name.
    if result.get("lora_hook_mode", "off") == "off":
        return result, ()
    kind = str((controls or {}).get("type", "")).lower()
    if kind in ("rembg", "upscale", "detect", "segment", "depth-map"):
        result.update(DEFAULTS)
        return result, ()
    values, frames = settings(result)
    specs = source_recipes.specs(values, settings)
    if not specs:
        raise ValueError("Choose at least one scheduled LoRA or checkpoint source.")
    if str(result.get("image_engine", "auto")).startswith("sdcpp-"):
        raise ValueError("LoRA hook scheduling requires the native image engine.")
    from ruinedfooocus.features.generation.image_preparation import (
        _artifact,
        _control_checkpoint_family,
    )
    from ruinedfooocus.features.models.image_components import ALIASES, IMAGE_COMPONENTS

    checkpoint = models.get_file("checkpoints", result.get("base_model_name")) if models else None
    if checkpoint is None:
        raise ValueError("Choose an installed image checkpoint for LoRA hook scheduling.")
    family = _control_checkpoint_family(models, result.get("base_model_name"))
    family = ALIASES.get(family, family)
    if family not in IMAGE_COMPONENTS:
        raise ValueError("LoRA hook scheduling requires a native still-image diffusion checkpoint.")
    sources = []
    for index, spec in enumerate(specs):
        options = spec.settings()
        if not any(options[key] for key in ("lora_hook_model_strength", "lora_hook_clip_strength")):
            raise ValueError("Each scheduled source needs a nonzero model or CLIP strength.")
        if options["lora_hook_clip_strength"] and family not in CLIP_FAMILIES:
            raise ValueError(
                "This checkpoint has no external CLIP target. Set CLIP strength to 0 for model-only hooks."
            )
        category = "checkpoints" if spec.kind == "checkpoint" else "loras"
        item = _artifact(
            manager, "lora-hook" if index == 0 else f"lora-hook-{index}", category, spec.name
        )
        path = item.request.destination.resolve()
        if (
            item.signature is None
            or path.suffix.lower() not in NATIVE_STATE_DICT_SUFFIXES
            or not any(
                path.is_relative_to(Path(root).resolve())
                for root in manager.get_model_folders(category)
            )
        ):
            raise ValueError(
                "Install a native LoRA state dictionary or checkpoint in its configured model folder."
            )
        if tuple(file_signature(path)) != item.signature:
            raise ValueError("The scheduled source changed during capture. Select it again.")
        sources.append(source_recipes.CapturedSource(spec, item))
    result.update(values)
    result[KEY] = HookPlan(
        tuple(file_signature(checkpoint)),
        family,
        sources[0].artifact,
        tuple(values.items()),
        frames,
        tuple(sources),
    )
    return result, tuple(source.artifact for source in sources)


def template_only(function):
    """Refuse scheduled LoRAs and GLIGEN layouts on the native pipeline: ComfyUI's
    nodes run them inside the model's template (``comfy_templates``)."""

    @wraps(function)
    def process(owner, gen_data=None, callback=None):
        if gen_data and (
            gen_data.get(KEY) is not None or gen_data.get("lora_hook_mode", "off") != "off"
        ):
            raise ValueError(
                "Scheduled LoRAs run through the model's ComfyUI template. This request "
                f"stays on the native pipeline ({gen_data.get('image_engine_route') or 'see the console'})."
            )
        if gen_data and gen_data.get("_native_gligen_layout") is not None:
            raise ValueError(
                "GLIGEN layouts run through the model's ComfyUI template. This request "
                f"stays on the native pipeline ({gen_data.get('image_engine_route') or 'see the console'})."
            )
        return function(owner, gen_data=gen_data, callback=callback)

    return process
