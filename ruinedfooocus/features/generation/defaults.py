"""Save deliberate startup choices without storing uploads or generation state."""

from ruinedfooocus.features.image_processing.depth_utilities import EXTRA_UTILITY_DEFAULTS
from ruinedfooocus.features.image_editing import native_control_recipes
from ruinedfooocus.features.image_editing import lora_hooks
from ruinedfooocus.features.image_editing import krea_style
from ruinedfooocus.features.image_processing import wevisone
from ruinedfooocus.features.image_processing.still_image_utilities import ADJUSTMENT_DEFAULTS
from ruinedfooocus.backends.llama.moe_cache import DEFAULTS as MOE_CACHE_DEFAULTS

# Fresh profiles are neutral; saved style/LoRA choices remain untouched.
STARTUP_DEFAULTS = {
    **krea_style.DEFAULTS,
    **MOE_CACHE_DEFAULTS,
    "moss_image_slg": False,
    "moss_image_edit_format": "Disabled",
    "moss_image_edit_strength": 1.0,
    "image_number": 1,
    "seed_random": True,
    "seed": 0,
    "style": [],
    "prompt": "",
    "negative_prompt": "",
    "performance": "Model Defaults",
    "resolution": "1152x896 (4:3)",
    "resolution_auto": True,
    "base_model": "anima-base-v1.0.safetensors",
    "model_recipe_path": "",
    "clip_layer_source": "request",
    "reference_adapter": "none",
    "reference_adapter_model": "",
    "reference_adapter_vision": "",
    "reference_adapter_strength": 1.0,
    "gligen_model": None,
    "gligen_model_signature": None,
    "gligen_layout": "[]",
    "hypernetwork_model": None,
    "hypernetwork_model_signature": None,
    "hypernetwork_strength": 1.0,
    **native_control_recipes.DEFAULTS,
    **lora_hooks.DEFAULTS,
    **wevisone.DEFAULTS,
    **ADJUSTMENT_DEFAULTS,
    **EXTRA_UTILITY_DEFAULTS,
    "lora_1_model": "None",
    "lora_1_weight": 0.5,
    "lora_2_model": "None",
    "lora_2_weight": 0.5,
    "lora_3_model": "None",
    "lora_3_weight": 0.5,
    "lora_4_model": "None",
    "lora_4_weight": 0.5,
    "lora_5_model": "None",
    "lora_5_weight": 0.5,
    "auto_negative_prompt": False,
}


def startup_loras(settings):
    if "startup_loras" in settings:
        return [(entry["name"], entry["weight"]) for entry in settings["startup_loras"]]
    return [
        (settings[f"lora_{i}_model"], settings.get(f"lora_{i}_weight", 0.5))
        for i in range(1, 6)
        if settings.get(f"lora_{i}_model") not in (None, "", "None")
    ]
