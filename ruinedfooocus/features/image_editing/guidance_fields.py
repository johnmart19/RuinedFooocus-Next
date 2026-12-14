"""Per-model guidance controls for the desktop UI, built from ``FIELD_SCHEMA``.

``fields_for(family, locale)`` lists the guidance fields that change the image for
one model family, with their ranges, choices and translated labels. The Create page
renders the list as it comes, so a control only appears where it has an effect.
"""

from ruinedfooocus.core.translation_manager import localize
from ruinedfooocus.features.image_editing import image_guidance
from ruinedfooocus.features.models.image_components import ALIASES

# Where a field is shown: "model" in the guidance panel, "lcm" while the sampler
# is lcm, "vae" while tiled VAE decoding is on, "hires" inside Hires fix.
GROUPS = ("model", "lcm", "vae", "hires")


def _labels(locale):
    return {
        "cfg_norm_strength": localize("CFG normalisation strength", locale),
        "cfg_norm_auto": localize("Model's CFG normalisation", locale),
        "cfg_norm_pre_cfg": localize("Normalise before CFG", locale),
        "qwen_image21_schedule": localize("Qwen Image 2.1 schedule", locale),
        "moss_image_edit_format": localize("MOSS edit format", locale),
        "moss_image_edit_strength": localize("MOSS edit strength", locale),
        "moss_image_slg": localize("Skip layer guidance", locale),
        "moss_image_slg_double_layers": localize("SLG double-stream layers", locale),
        "moss_image_slg_single_layers": localize("SLG single-stream layers", locale),
        "moss_image_slg_start": localize("SLG start", locale),
        "moss_image_slg_end": localize("SLG end", locale),
        "hidream_o1_noise_scale": localize("HiDream O1 noise scale", locale),
        "hidream_o1_seam_smoothing": localize("Seam smoothing", locale),
        "hidream_o1_seam_start": localize("Seam smoothing start", locale),
        "hidream_o1_seam_end": localize("Seam smoothing end", locale),
        "hidream_o1_seam_pattern": localize("Seam shift pattern", locale),
        "hidream_o1_seam_passes": localize("Seam smoothing passes", locale),
        "hidream_o1_seam_blend": localize("Seam blend", locale),
        "hidream_o1_seam_strength": localize("Seam smoothing strength", locale),
        "lcm_noise": localize("LCM noise", locale),
        "lcm_noise_end": localize("LCM noise at the end", locale),
        "lcm_noise_clip": localize("LCM noise clip", locale),
        "vae_tile_size": localize("VAE tile size", locale),
        "vae_overlap": localize("VAE tile overlap", locale),
        "hires_upscale_method": localize("Latent upscale method", locale),
        "hires_seed": localize("Hires fix seed", locale),
    }


def _choice_labels(locale):
    return {
        "qwen_image21_schedule": {
            "auto": localize("Auto", locale),
            "standard": localize("Standard", locale),
            "turbo_8": localize("Turbo 8-step", locale),
        },
        "moss_image_edit_format": {"Disabled": localize("Disabled", locale)},
        "hidream_o1_seam_smoothing": {
            "auto": localize("Auto", locale),
            "on": localize("On", locale),
            "off": localize("Off", locale),
        },
        "hidream_o1_seam_pattern": {
            "single_shift": localize("Single shift", locale),
            "symmetric": localize("Symmetric", locale),
        },
        "hidream_o1_seam_passes": {
            "ramp_2_4": localize("Ramp 2 to 4", locale),
            "ramp_2_4_8": localize("Ramp 2 to 4 to 8", locale),
        },
        "hidream_o1_seam_blend": {
            "average": localize("Average", locale),
            "window": localize("Window", locale),
            "median": localize("Median", locale),
        },
    }


def _hints(locale):
    return {
        "cfg_norm_auto": localize(
            "Use the strength the model's recipe recommends when the strength is blank.", locale
        ),
        "moss_image_slg_double_layers": localize(
            "Comma-separated block numbers; blank skips none.", locale
        ),
        "moss_image_slg_single_layers": localize(
            "Comma-separated block numbers; blank skips none.", locale
        ),
        "hidream_o1_noise_scale": localize("Blank uses the model's own value.", locale),
        "lcm_noise_clip": localize("0 turns clipping off.", locale),
        "hires_seed": localize("Blank reuses the image's seed; -1 picks a random one.", locale),
    }


def _keys_for(family, caps):
    """Guidance keys that ``resolve_guidance`` keeps for this family, by group."""
    keys = []
    if caps.get("cfg_patches") and caps.get("cfg_norm"):
        keys += ["cfg_norm_strength", "cfg_norm_pre_cfg"]
        if family == "Lens":
            keys.append("cfg_norm_auto")
    if family == "QwenImage21":
        keys.append("qwen_image21_schedule")
    if family == "MOSSImage":
        keys += [
            "moss_image_edit_format",
            "moss_image_edit_strength",
            "moss_image_slg",
            "moss_image_slg_double_layers",
            "moss_image_slg_single_layers",
            "moss_image_slg_start",
            "moss_image_slg_end",
        ]
    if family == "HiDreamO1":
        keys += [key for key in image_guidance.FIELD_SCHEMA if key.startswith("hidream_o1_")]
    keys += ["lcm_noise", "lcm_noise_end", "lcm_noise_clip"]
    if caps.get("vae_decoding", True):
        keys += ["vae_tile_size", "vae_overlap"]
    keys += ["hires_upscale_method", "hires_seed"]
    return keys


def _group(key):
    if key.startswith("lcm_"):
        return "lcm"
    if key.startswith("vae_"):
        return "vae"
    if key.startswith("hires_"):
        return "hires"
    return "model"


# A field shown only while another field has one of these values.
_SHOWN_WHEN = {
    "moss_image_edit_strength": ("moss_image_edit_format", "not", ["Disabled"]),
    "moss_image_slg_double_layers": ("moss_image_slg", "is", [True]),
    "moss_image_slg_single_layers": ("moss_image_slg", "is", [True]),
    "moss_image_slg_start": ("moss_image_slg", "is", [True]),
    "moss_image_slg_end": ("moss_image_slg", "is", [True]),
    **{
        "hidream_o1_seam_" + name: ("hidream_o1_seam_smoothing", "not", ["off"])
        for name in ("start", "end", "pattern", "passes", "blend", "strength")
    },
}


def fields_for(family, locale="en", caps=None):
    """Guidance fields the selected model uses, in display order."""
    family = ALIASES.get(family, family)
    if caps is None:
        caps = image_guidance.capabilities(family)
    labels, choice_labels, hints = _labels(locale), _choice_labels(locale), _hints(locale)
    blank = {"auto": localize("Auto", locale), "off": localize("Off", locale)}
    result = []
    for key in _keys_for(family, caps):
        spec = image_guidance.FIELD_SCHEMA[key]
        field = {"key": key, "label": labels[key], "group": _group(key)}
        default = spec["default"]
        if key == "hidream_o1_seam_smoothing":
            choices = ("auto", "on", "off")
            field.update(kind="choice", default="auto")
        elif "choices" in spec:
            choices = spec["choices"]
            field.update(kind="choice", default=default)
        elif isinstance(default, bool):
            choices = None
            field.update(kind="toggle", default=default)
        elif key.startswith("moss_image_slg_") and key.endswith("_layers"):
            choices = None
            field.update(kind="text", default=default)
        else:
            choices = None
            field.update(
                kind="number",
                minimum=spec["minimum"],
                maximum=spec["maximum"],
                step=spec["step"],
                default=default,
            )
            if default is None:
                # Blank means the model's own value, or off for CFG normalisation.
                field["placeholder"] = blank["off" if key == "cfg_norm_strength" else "auto"]
        if choices is not None:
            names = choice_labels.get(key, {})
            field["choices"] = [
                {"value": value, "label": names.get(value, value)} for value in choices
            ]
        if key in hints:
            field["hint"] = hints[key]
        if key in _SHOWN_WHEN:
            other, test, values = _SHOWN_WHEN[key]
            field["shown_when"] = {"key": other, test: values}
        result.append(field)
    return result
