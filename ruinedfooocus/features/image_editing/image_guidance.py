"""GPU-free image guidance schema and request-scoped native model patches."""

import functools
import math
import re
from ruinedfooocus.features.generation.hires_fix import (
    HIRES_UPSCALE_METHODS,
    HIRES_UPSCALER_LATENT,
    MAX_COMFY_SEED,
    resolve_hires_upscaler,
)
from ruinedfooocus.features.models.image_components import IMAGE_COMPONENTS, ALIASES

MOSS_EDIT_FORMATS = ("Disabled", "ai-toolkit", "ai-toolkit (kv_cache off)", "Moss-Image-Edit")
CFG_GUIDANCE_MODES = ("Off", "CFG-Zero*", "TCFG", "Mahiro", "APG", "FreSca", "RescaleCFG")
STARTUP_SHIFT_LABELS = {
    "auraflow_shift": "AuraFlow",
    "lumina2_shift": "Lumina 2 / Z Image",
    "hidream_shift": "HiDream",
    "sd3_shift": "SD3",
    "qwen_image_shift": "Qwen Image",
    "newbieimage_shift": "NewBieImage",
    "anima_image_shift": "Anima",
}
FIELD_SCHEMA = {
    "qwen_image21_schedule": {"choices": ("auto", "standard", "turbo_8"), "default": "auto"},
    "moss_image_edit_format": {"choices": MOSS_EDIT_FORMATS, "default": "Disabled"},
    "moss_image_edit_strength": {"minimum": 0.0, "maximum": 100.0, "step": 0.05, "default": 1.0},
    "moss_image_slg": {"default": False},
    "moss_image_slg_double_layers": {"default": ""},
    "moss_image_slg_single_layers": {"default": "22"},
    "moss_image_slg_start": {"minimum": 0.0, "maximum": 1.0, "step": 0.001, "default": 0.0},
    "moss_image_slg_end": {"minimum": 0.0, "maximum": 1.0, "step": 0.001, "default": 0.5},
    "sampling_shift": {"minimum": 0.01, "maximum": 100.0, "step": 0.01, "default": None},
    "cfg_norm_strength": {"minimum": 0.0, "maximum": 100.0, "step": 0.01, "default": None},
    "cfg_norm_auto": {"default": False},
    "cfg_norm_pre_cfg": {"default": False},
    "cfg_guidance_mode": {"choices": CFG_GUIDANCE_MODES, "default": "Off"},
    "pag_scale": {"minimum": 0.0, "maximum": 100.0, "step": 0.5, "default": None},
    "differential_diffusion": {"default": False},
    "freeu_v2": {"default": False},
    "hidream_o1_noise_scale": {"minimum": 0.0, "maximum": 64.0, "step": 0.01, "default": None},
    "hidream_o1_seam_smoothing": {"default": None},
    "hidream_o1_seam_start": {"minimum": 0.0, "maximum": 1.0, "step": 0.01, "default": 0.8},
    "hidream_o1_seam_end": {"minimum": 0.0, "maximum": 1.0, "step": 0.01, "default": 1.0},
    "hidream_o1_seam_pattern": {
        "choices": ("single_shift", "symmetric"),
        "default": "single_shift",
    },
    "hidream_o1_seam_passes": {
        "choices": ("2", "4", "ramp_2_4", "ramp_2_4_8"),
        "default": "ramp_2_4",
    },
    "hidream_o1_seam_blend": {"choices": ("average", "window", "median"), "default": "median"},
    "hidream_o1_seam_strength": {"minimum": 0.0, "maximum": 1.0, "step": 0.01, "default": 1.0},
    "lcm_noise": {"minimum": 0.0, "maximum": 64.0, "step": 0.01, "default": None},
    "lcm_noise_end": {"minimum": 0.0, "maximum": 64.0, "step": 0.01, "default": None},
    "lcm_noise_clip": {"minimum": 0.0, "maximum": 10.0, "step": 0.01, "default": None},
    "image_resize_mode": {"choices": ("preserve", "pad", "crop"), "default": "preserve"},
    "vae_tiled": {"default": False},
    "vae_tile_size": {"minimum": 64, "maximum": 4096, "step": 32, "default": None},
    "vae_overlap": {"minimum": 0, "maximum": 4096, "step": 32, "default": None},
    "hires_enabled": {"default": False},
    "hires_scale": {"minimum": 1.05, "maximum": 4.0, "step": 0.05, "default": 1.5},
    "hires_upscaler": {"default": HIRES_UPSCALER_LATENT},
    "hires_upscale_method": {"choices": HIRES_UPSCALE_METHODS, "default": "nearest-exact"},
    "hires_steps": {"minimum": 1, "maximum": 200, "step": 1, "default": 20},
    "hires_denoise": {"minimum": 0.05, "maximum": 1.0, "step": 0.05, "default": 0.6},
    "hires_seed": {"minimum": -1, "maximum": MAX_COMFY_SEED, "step": 1, "default": None},
}
GUIDANCE_RANGES = (
    ("moss_image_slg_start", "moss_image_slg_end", "SLG"),
    ("hidream_o1_seam_start", "hidream_o1_seam_end", "Seam smoothing"),
)
SHIFT_FAMILIES = {
    "ChromaRadiance": "AuraFlow",
    "Anima": "AuraFlow",
    "AuraFlow": "AuraFlow",
    "Lumina2": "AuraFlow",
    "ZImage": "AuraFlow",
    "ZImagePixelSpace": "AuraFlow",
    "HiDream": "SD3",
    "SD3": "SD3",
    "NewBieImage": "AuraFlow",
    "QwenImage": "AuraFlow",
    "MOSSImage": "AuraFlow",
    "MageFlow": "AuraFlow",
    "MingImage": "AuraFlow",
}


# CFG normalization, the CFG guidance modes and PAG act on the CFG pass. Recipes
# that sample through BasicGuider at CFG 1 (Ideogram 4.6, Flux 2) have none, so
# these leave their images unchanged (measured pixel-identical for Ideogram 4.6;
# PAG only doubled the time).
CFG_PATCH_KEYS = ("cfg_norm_strength", "cfg_norm_pre_cfg", "cfg_guidance_mode", "pag_scale")


@functools.lru_cache(maxsize=256)
def samples_without_cfg(family):
    """True when the family's ComfyUI workflow samples through BasicGuider (no CFG)."""
    from ruinedfooocus.features.models.resource_defaults import load_family_recipe

    try:
        recipe = load_family_recipe(family)
    except (OSError, ValueError, KeyError, TypeError):
        return False
    return any(
        row.get("node") == "BasicGuider" and row.get("mode", 0) == 0
        for row in (recipe or {}).get("source_workflow_controls", ())
    )


def capabilities(family):
    family = ALIASES.get(family, family)
    return {
        "cfg_patches": not samples_without_cfg(family),
        # Pixel-space models decode through a pass-through stand-in, not a VAE.
        "vae_decoding": (IMAGE_COMPONENTS.get(family) or {}).get("vae_name") != "pixel_space",
        "qwen_image21": family == "QwenImage21",
        "moss_edit": family == "MOSSImage",
        "moss_slg": family == "MOSSImage",
        "hidream_o1": family == "HiDreamO1",
        "sampling_shift": family in SHIFT_FAMILIES,
        "cfg_norm": family in IMAGE_COMPONENTS,
        "multiple_refs": family
        in (
            "Boogu",
            "Krea2",
            "MiniMaxH3Image",
            "MOSSImage",
            "MageFlow",
            "Fibo2",
            "HiDreamO1",
            "QwenImage",
            "QwenImage21",
            "Flux2",
            "Flux2Klein4B",
            "Flux2Klein9B",
        ),
    }


def normalize_reference_images(references, primary, family, edit_format="Disabled"):
    """Accept PIL images/Gallery entries, never paths or remote URLs."""
    from PIL import Image, ImageOps

    if references is None:
        return []
    if not isinstance(references, (list, tuple)) or len(references) > 15:
        raise ValueError("Use at most 15 additional reference images.")
    if not references:
        return []
    family = ALIASES.get(family, family)
    if family in ("QwenImage", "Krea2") and len(references) > 2:
        raise ValueError("This native recipe accepts at most two additional references.")
    if primary is None:
        raise ValueError("Additional references require a primary input image.")
    if not isinstance(primary, Image.Image):
        raise ValueError("The primary reference must be an image.")
    if not capabilities(family)["multiple_refs"] or (
        family == "MOSSImage" and edit_format == "Disabled"
    ):
        raise ValueError("Additional references require a supported native edit workflow.")
    result = []
    for entry in references:
        image = entry[0] if isinstance(entry, (tuple, list)) and len(entry) == 2 else entry
        if (
            not isinstance(image, Image.Image)
            or min(image.size) <= 0
            or image.width * image.height > 16777216
        ):
            raise ValueError("Each additional reference must be an image of at most 16 megapixels.")
        try:
            result.append(
                ImageOps.exif_transpose(image).convert(
                    "RGBA" if family in ("QwenImage21", "MiniMaxH3Image") else "RGB"
                )
            )
        except (OSError, ValueError) as error:
            raise ValueError("Invalid additional reference image.") from error
    return result


def validate_guidance(values):
    result = {key: value for key, value in values.items() if key in FIELD_SCHEMA}
    for key, value in result.items():
        if key == "qwen_image21_schedule":
            if value not in FIELD_SCHEMA[key]["choices"]:
                raise ValueError("Choose Auto, Standard or Turbo 8-step for the Qwen schedule.")
        elif key == "moss_image_edit_format":
            if value not in MOSS_EDIT_FORMATS:
                raise ValueError("Choose a supported MOSS Image edit format.")
        elif key == "image_resize_mode":
            if value not in FIELD_SCHEMA[key]["choices"]:
                raise ValueError(
                    "Choose Preserve proportions, Fit selected size or Crop to selected size."
                )
        elif key == "hidream_o1_seam_smoothing":
            if isinstance(value, str) and value in ("auto", "on", "off"):
                value = {"auto": None, "on": True, "off": False}[value]
            if value is not None and type(value) is not bool:
                raise ValueError("Seam smoothing: choose Auto, On or Off.")
            result[key] = value
        elif key == "cfg_guidance_mode":
            if value not in CFG_GUIDANCE_MODES:
                raise ValueError("Choose Off or a supported ComfyUI CFG guidance mode.")
        elif key in (
            "moss_image_slg",
            "cfg_norm_pre_cfg",
            "cfg_norm_auto",
            "differential_diffusion",
            "freeu_v2",
            "vae_tiled",
            "hires_enabled",
        ):
            if type(value) is not bool:
                raise ValueError(f"{key}: choose on or off.")
        elif key == "hires_upscaler":
            if value in (None, ""):
                result[key] = HIRES_UPSCALER_LATENT
            elif not isinstance(value, str):
                raise ValueError("Choose Latent or a supported pixel upscaler for hires fix.")
            else:
                resolve_hires_upscaler(value)
                result[key] = value
        elif key == "hires_upscale_method":
            if value not in HIRES_UPSCALE_METHODS:
                raise ValueError("Choose a supported latent upscale method.")
        elif key == "hires_seed":
            if value in (None, ""):
                result[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError("hires_seed: enter a whole seed number or leave blank.")
            try:
                seed_value = int(str(value).strip()) if isinstance(value, str) else int(value)
            except (TypeError, ValueError):
                raise ValueError("hires_seed: enter a whole seed number or leave blank.") from None
            if isinstance(value, float) and not value.is_integer():
                raise ValueError("hires_seed: enter a whole seed number or leave blank.")
            if not -1 <= seed_value <= MAX_COMFY_SEED:
                raise ValueError(f"hires_seed: value must be between -1 and {MAX_COMFY_SEED}.")
            result[key] = seed_value
        elif key.startswith("hidream_o1_") and "choices" in FIELD_SCHEMA[key]:
            if value not in FIELD_SCHEMA[key]["choices"]:
                raise ValueError(f"{key}: choose a supported option.")
        elif key in ("moss_image_slg_double_layers", "moss_image_slg_single_layers"):
            if (
                not isinstance(value, str)
                or len(value) > 1024
                or not re.fullmatch(r"\s*(?:[0-9]+\s*(?:,\s*[0-9]+\s*)*)?", value)
            ):
                raise ValueError("SLG layers: enter comma-separated block numbers, or leave blank.")
            result[key] = value.strip()
        else:
            if FIELD_SCHEMA[key]["default"] is None and value in (None, ""):
                result[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key}: enter a finite number.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key}: enter a finite number.") from None
            spec = FIELD_SCHEMA[key]
            if not math.isfinite(number) or not spec["minimum"] <= number <= spec["maximum"]:
                raise ValueError(
                    f"{key}: value must be between {spec['minimum']} and {spec['maximum']}."
                )
            if key in ("vae_tile_size", "vae_overlap"):
                if not number.is_integer() or number % 32:
                    raise ValueError("VAE tile size and overlap must be whole multiples of 32.")
                number = int(number)
            elif key == "hires_steps":
                if not number.is_integer():
                    raise ValueError("hires_steps: enter a whole number of steps.")
                number = int(number)
            result[key] = number
    for start, end, label in GUIDANCE_RANGES:
        if start in result and end in result and result[start] > result[end]:
            raise ValueError(f"{label}: start must not exceed end.")
    return result


def resolve_guidance(request, defaults, family, checkpoint=None):
    """Missing fields inherit defaults; explicit None/blank means Auto or Off."""
    family = ALIASES.get(family, family)
    values = {
        key: request[key] if key in request else defaults.get(key, spec["default"])
        for key, spec in FIELD_SCHEMA.items()
    }
    if family != "QwenImage21":
        values["qwen_image21_schedule"] = "auto"
    if samples_without_cfg(family):
        values.update({key: FIELD_SCHEMA[key]["default"] for key in CFG_PATCH_KEYS})
        values["cfg_norm_auto"] = False
    if family != "MOSSImage":
        values.update(
            {
                key: spec["default"]
                for key, spec in FIELD_SCHEMA.items()
                if key.startswith("moss_image_")
            }
        )
    if family != "HiDreamO1":
        values.update(
            {
                key: spec["default"]
                for key, spec in FIELD_SCHEMA.items()
                if key.startswith("hidream_o1_")
            }
        )
        values["hidream_o1_seam_smoothing"] = False
    values = validate_guidance(values)
    recipe = request.get("_model_default_guidance") or {}
    if family == "Krea2" and request.get("_native_krea_style") is not None:
        values["_model_sampling_flux"] = dict(
            max_shift=1.15, base_shift=0.5, width=request["width"], height=request["height"]
        )
    if family == "Lens" and values["cfg_norm_auto"] and values["cfg_norm_strength"] is None:
        strength = recipe.get("cfg_norm_strength")
        if strength is not None:
            values["cfg_norm_strength"] = validate_guidance({"cfg_norm_strength": strength})[
                "cfg_norm_strength"
            ]
    if (
        family == "MingImage"
        and values["sampling_shift"] is None
        and recipe.get("model_sampling_flux")
    ):
        width, height = request.get("width"), request.get("height")
        if any(type(side) is not int or side <= 0 for side in (width, height)):
            raise ValueError(
                "Ming Image's model recipe requires the actual target width and height."
            )
        values["_model_sampling_flux"] = dict(
            recipe["model_sampling_flux"], width=width, height=height
        )
    if values["sampling_shift"] is not None and family not in SHIFT_FAMILIES:
        raise ValueError("Sampling shift is not supported by this image model family.")
    return values


def restore_guidance_metadata(metadata, family=None):
    """Restore only validated scalar guidance, never reference pixels or paths.

    Flat fields take precedence over grouped metadata. Replay effective flow
    shifts only in the override node's units. Native exponential shifts stay Auto.
    Legacy metadata without guidance contributes no overrides.
    """
    if not isinstance(metadata, dict):
        return {}
    group = metadata.get("image_guidance", {})
    group = group if isinstance(group, dict) else {}
    recorded = {
        key: metadata[key] if key in metadata else group[key]
        for key in FIELD_SCHEMA
        if key in metadata or key in group
    }
    restored = {}
    for key, value in recorded.items():
        try:
            restored.update(validate_guidance({key: value}))
        except ValueError:
            continue  # Invalid metadata is not a trusted generation override.
    if restored.get("qwen_image21_schedule", "auto") == "auto" and (
        family is None or capabilities(family)["qwen_image21"]
    ):
        from ruinedfooocus.features.models.model_recommendations import QWEN_IMAGE21_TURBO_SIGMAS

        sigmas = metadata.get("effective_sampling_sigmas", group.get("effective_sampling_sigmas"))
        if (
            isinstance(sigmas, list)
            and all(type(value) in (int, float) for value in sigmas)
            and sigmas == list(QWEN_IMAGE21_TURBO_SIGMAS)
        ):
            restored["qwen_image21_schedule"] = "turbo_8"
    for start, end, _label in GUIDANCE_RANGES:
        try:
            validate_guidance(
                {key: restored.get(key, FIELD_SCHEMA[key]["default"]) for key in (start, end)}
            )
        except ValueError:
            restored.pop(start, None)
            restored.pop(end, None)
    from ruinedfooocus.features.generation.image_sampling import LCM_FIELDS

    for key in LCM_FIELDS:
        actual = metadata.get("effective_" + key, group.get("effective_" + key))
        if recorded.get(key) in (None, "") and actual is not None:
            try:
                restored.update(validate_guidance({key: actual}))
            except ValueError:
                pass
    if recorded.get("hidream_o1_noise_scale") in (None, "") and (
        family is None or capabilities(family)["hidream_o1"]
    ):
        actual = metadata.get(
            "effective_hidream_o1_noise_scale", group.get("effective_hidream_o1_noise_scale")
        )
        if actual is not None:
            try:
                restored.update(validate_guidance({"hidream_o1_noise_scale": actual}))
            except ValueError:
                pass
    supported = metadata.get("sampling_shift_supported", group.get("sampling_shift_supported"))
    mode = metadata.get("effective_sampling_shift_mode", group.get("effective_sampling_shift_mode"))
    # Qwen's native Flux sampler uses exponential shift; the AuraFlow override
    # uses a direct ratio. Untyped older Qwen Auto metadata is ambiguous too.
    compatible = mode == "flow" or mode is None and ALIASES.get(family, family) != "QwenImage"
    can_promote = (
        compatible
        and supported is not False
        and (family is None or capabilities(family)["sampling_shift"])
    )
    if recorded.get("sampling_shift") in (None, "") and can_promote:
        actual = metadata.get("effective_sampling_shift", group.get("effective_sampling_shift"))
        if actual not in (None, ""):
            try:
                restored.update(validate_guidance({"sampling_shift": actual}))
            except ValueError:
                pass
    return restored


def read_preset_metadata(filename):
    if not filename:
        return {}
    import json
    from PIL import Image

    try:
        with Image.open(filename) as image:
            metadata = json.loads(image.info.get("parameters", ""))
        if not isinstance(metadata, dict) or metadata.get("software") != "RuinedFooocus":
            return None
        return metadata
    except (OSError, ValueError, TypeError):
        return None


def effective_preset_checkpoint(checkpoint, preset, mode):
    metadata = read_preset_metadata(preset)
    if metadata is None:
        return None
    selected = metadata.get("base_model_name", checkpoint) if preset and mode & 4 else checkpoint
    return selected if isinstance(selected, str) and selected else None
