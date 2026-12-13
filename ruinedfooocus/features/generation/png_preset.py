"""Saved settings (PNG): reuse a RuinedFooocus image's settings while writing new prompts.

A request names the PNG in ``preset_selection``. Which groups apply is the
``preset_mode`` setting, a bit mask: 0b100 model, LoRAs and components, 0b010
sampling, 0b001 size. The prompt always stays the request's own.
"""

import json

from PIL import Image

# Native options a PNG records; they only fit the model that wrote them.
NATIVE_SAMPLING_REPLAY = (
    "comfy_template",
    "comfy_template_options",
    "native_schedule_alpha",
    "native_schedule_beta",
    "native_schedule_mu",
    "native_schedule_std",
)
SAMPLING = {
    "steps": "custom_steps",
    "cfg": "cfg",
    "sampler_name": "sampler_name",
    "scheduler": "scheduler",
    "clip_skip": "clip_skip",
}


def presets(path_manager):
    """Saved-settings PNGs offered in the app: (name, path)."""
    return [(name, str(path)) for path, name in path_manager.get_presets()]


def saved_settings(path):
    """The RuinedFooocus settings stored in a PNG, or None for other images."""
    try:
        with Image.open(path) as image:
            raw = image.info.get("parameters", "")
    except OSError as error:  # Missing, unreadable or not an image at all.
        raise ValueError(
            "The selected preset image is missing or is not an image. Choose another preset."
        ) from error
    try:
        saved = json.loads(raw) if raw else {}
    except ValueError:
        return None
    return saved if isinstance(saved, dict) and saved.get("software") == "RuinedFooocus" else None


def apply(data, path, *, models, settings, preset_mode=7, family_for=None):
    """The request with the PNG's chosen setting groups applied."""
    saved = saved_settings(path)
    if saved is None:
        return data
    data = dict(data)
    if preset_mode & 0b100:
        from ruinedfooocus.features.image_editing.native_auxiliary_assets import (
            replay_values as replay_auxiliary,
        )
        from ruinedfooocus.features.models.component_profiles import apply_preset_choices

        data.update(
            base_model_name=saved["base_model_name"],
            base_model_hash=saved.get("base_model_hash"),
            loras=saved.get("loras") or [],
        )
        data = apply_preset_choices(data, saved, models, settings)
        data.update(replay_auxiliary(saved))
    if preset_mode & 0b010:
        from ruinedfooocus.features.image_editing.image_guidance import restore_guidance_metadata

        family = (
            family_for(data["base_model_name"])
            if family_for is not None
            else models.get_model_base(
                models.get_models_by_path("checkpoints", data["base_model_name"], fetch=False)
            )
        )
        # The saved values are what the workflow ran; a workflow fills in any it
        # did not have (saved empty).
        values = {key: saved.get(source) for source, key in SAMPLING.items()}
        values = {key: value for key, value in values.items() if value is not None}
        if values:
            data.update(values, performance_selection="Own settings")
        data.update(restore_guidance_metadata(saved, family=family))
        if data.get("base_model_name") == saved.get("base_model_name"):
            data.update({key: saved[key] for key in NATIVE_SAMPLING_REPLAY if key in saved})
    if preset_mode & 0b001 and saved.get("width") and saved.get("height"):
        from ruinedfooocus.features.generation.size_plan import replay_size

        width, height = replay_size(saved)
        data.update(width=width, height=height, custom_width=width, custom_height=height)
        data["aspect_ratios_selection"] = "Custom..."
        data["size_mode"] = "target" if "size_plan" in saved else "legacy_base"
        data["automatic_upscale"] = saved.get("automatic_upscale", "Off")
        data["automatic_upscale_target"] = "Generated image"
    return data
