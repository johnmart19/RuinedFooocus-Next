"""Pure validation shared by early startup and the Settings editor.

Unknown fields survive unchanged. Feature-specific validation remains with its
owner; this module never imports application state, Torch or device discovery.
"""

import math
import re
from decimal import Decimal, InvalidOperation
from ipaddress import ip_address

# Stable saved values per component; hardware filtering happens in hardware_inventory.
IMAGE_BACKENDS = ("auto", "cuda", "rocm", "xpu", "openvino", "cpu")
RAG_EMBEDDING_DEVICES = ("Auto", "CPU")
AUTO_EMBEDDING_MODEL = "Auto"
# Run by llama.cpp, the one Auto prefers first.
LLAMA_EMBEDDING_MODELS = (
    "ggml-org/embeddinggemma-2-GGUF",
    "gpustack/bge-m3-GGUF",
    "Qwen/Qwen3-Embedding-0.6B-GGUF",
    "mykor/granite-embedding-97m-multilingual-r2-GGUF",
    "Qwen/Qwen3-Embedding-4B-GGUF",
)
# Run by txtai; kept for profiles that chose one and PCs that have one.
TXTAI_EMBEDDING_MODELS = (
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-MiniLM-L12-v2",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
RAG_EMBEDDING_MODELS = (AUTO_EMBEDDING_MODEL, *LLAMA_EMBEDDING_MODELS, *TXTAI_EMBEDDING_MODELS)
# A GGUF of the user's: this and its full path.
OWN_EMBEDDING_PREFIX = "file:"

COMPUTE_CHOICES = {
    "image_device": ("Auto", "CPU"),
    "image_backend": IMAGE_BACKENDS,
    "rembg_backend": ("auto", "cpu"),
    "image_deterministic": ("Auto", "Enabled"),
    "image_smart_memory": ("Auto", "Disabled"),
    "image_pinned_memory": ("Auto", "Disabled"),
    "image_mmap": ("Auto", "Enabled", "Disabled"),
    "image_allocator": ("Auto", "Native", "Async"),
    "image_dynamic_vram": ("Auto", "Enabled", "Disabled"),
    "image_async_offload": ("Auto", "Disabled", "1", "2", "4"),
    "image_fast_disk": ("Auto", "Enabled", "Disabled"),
    "image_vae_device": ("Auto", "CPU"),
    "image_preview_method": ("auto", "none", "latent2rgb", "taesd"),
    "image_unet_precision": ("Auto", "FP32", "FP16", "BF16", "FP8_E4M3FN", "FP8_E5M2"),
    "image_text_precision": ("Auto", "FP32", "FP16", "BF16", "FP8_E4M3FN", "FP8_E5M2"),
    "image_vae_precision": ("Auto", "FP32", "FP16", "BF16"),
    "image_attention": ("Auto", "PyTorch", "Flash", "Sage", "CK", "Split", "Quad"),
    "image_attention_upcast": ("Auto", "Enabled", "Disabled"),
    "image_fast_mode": ("Auto", "FP16 accumulation", "FP8 matrix mult", "All"),
    "image_compiler": ("Auto", "Disabled"),
    "image_cuda_graphs": ("Auto", "Disabled"),
    "image_text_encoder_residency": ("Auto", "Keep on GPU", "Offload after encoding"),
}
COMPUTE_MEMORY_FIELDS = ("image_reserve_vram", "image_vram_headroom")


INTEGER_RANGES = {
    "qwen_layer_count": (1, 16),
    "shader_levels": (2, 32),
    "filter_radius": (1, 31),
    "face_max_count": (1, 16),
    "image_number": (0, None),
    "image_number_max": (1, None),
    "seed": (-1, None),
    "preset_mode": (1, 7),
    "llm_n_predict": (-1, None),
    # 0: Auto, the largest context that fits the free VRAM (context_fit.py).
    "llm_n_ctx": (0, None),
    # VRAM Auto context leaves free, in MiB (other programs, compute spikes).
    "llm_vram_margin_mb": (256, 16384),
    # Extra attempts Chat makes when its Review finds the image does not match.
    "llm_review_rounds": (0, 3),
    # Downloads running at once (core.preparation.download_limits); more wait.
    "download_parallel": (1, 8),
    "llm_n_gpu_layers": (-1, None),
    "llm_batch_size": (0, 16384),
    "llm_chat_history": (0, None),
    # Chat compacts older messages into a summary at this share of the context, in
    # percent; 0 keeps the old rule (only the last llm_chat_history messages).
    "llm_chat_compact_at": (0, 95),
    "llm_hp_max_tokens": (1, None),
    "startup_port": (1, 65535),
}
FLOAT_RANGES = {
    # All downloads together, in MB/s; 0 is uncapped.
    "download_speed_limit_mbps": (0, 100000),
    # Free RF's models after this many idle minutes; 0 keeps them (resource_monitor).
    "unload_idle_minutes": (0, 1440),
    "krea_style_strength": (-10, 10),
    "llama_moe_cache_cpu_share": (0, 1),
    "shader_amount": (-1, 1),
    "shader_black": (0, 1),
    "shader_white": (0, 1),
    "shader_gamma": (0.1, 10),
    "filter_sigma": (0.1, 10),
    "filter_strength": (0, 5),
    "filter_factor": (0, 2),
    "face_min_confidence": (0, 1),
    "reference_adapter_strength": (0, 10),
    "hypernetwork_strength": (-10, 10),
    "moss_image_edit_strength": (0, 100),
}
BOOLEAN_FIELDS = {
    "llama_moe_cache_cpu_share_enabled",
    "resolution_auto",
    "seed_random",
    "auto_negative_prompt",
    "local_model_metadata",
    "preload_image_model",
    "gguf_patch_on_device",
    "cpu_everywhere",
    "llm_use_model_defaults",
    "vae_tiled",
    "moss_image_slg",
    "cfg_norm_pre_cfg",
    "cfg_norm_auto",
    "startup_browser",
    "startup_offline",
    "startup_skip_dependency_install",
    "startup_source_updates",
    "startup_api",
    "startup_mcp",
    "models_auto_sort",
}
ENUM_FIELDS = {
    "curve_interpolation": ("linear", "monotone_cubic"),
    "shader_effect": (
        "invert",
        "bt709-grayscale",
        "posterize",
        "auto-contrast",
        "auto-color",
        "levels",
        "denoise",
        "rcas-sharpen",
        "saturation",
        "vibrance",
        "exposure",
        "midtones",
        "temperature",
        "tint",
        "hue",
        "sepia",
        "vignette",
    ),
    "face_detector_variant": ("short", "full", "both"),
    "reference_adapter": ("none", "style", "redux", "photomaker"),
    "clip_layer_source": ("request", "recipe"),
    "native_update_channel": ("pinned", "stable", "latest"),
    "llm_rewrite_reasoning": ("Low", "Medium", "High"),
    "llm_chat_reasoning_mode": ("Auto", "Off", "On"),
    "llm_chat_reasoning_effort": ("Auto", "Low", "Medium", "High"),
    "llm_rewrite_reasoning_mode": (None, "Auto", "Off", "On"),
    "llm_rewrite_reasoning_effort": ("Auto", "Low", "Medium", "High"),
    "llm_flash_attn": ("Auto", "On", "Off"),
    "llm_kv_cache_type": ("Auto", "f16", "q8_0", "q4_0"),
    "llm_speculation": ("Auto", "Off"),
    "llm_ngram_speculation": ("Off", "On"),
    "llm_mmap": ("Auto", "Enabled", "Disabled"),
    "rag_embedding_device": RAG_EMBEDDING_DEVICES,
    "image_resize_mode": ("preserve", "pad", "crop"),
}
STARTUP_CONTROLS = (
    (
        "startup_browser",
        "Open browser on startup",
        True,
        "Restart required. --nobrowser takes priority.",
    ),
    (
        "startup_offline",
        "Offline startup",
        False,
        "Skip startup updates and downloads. RF_OFFLINE and --offline take priority.",
    ),
    (
        "startup_skip_dependency_install",
        "Use installed packages",
        False,
        "Skip dependency installation at startup.",
    ),
    (
        "startup_source_updates",
        "Automatically update RuinedFooocus",
        False,
        "Download and apply application source updates at startup. Offline mode takes priority.",
    ),
)


def validate_known(values):
    result = dict(values)
    # Normalize removed legacy DirectML settings cleanly so existing profiles still load.
    if result.get("image_backend") == "directml":
        result["image_backend"] = "auto"
    from ruinedfooocus.features.image_processing.image_composition import FIELDS, settings

    if any(key in result for key in FIELDS):
        validated = settings(result)
        result.update((key, validated[key]) for key in FIELDS if key in result)
    if "llm_drafter_choice" in result:
        choices = result["llm_drafter_choice"]
        if not isinstance(choices, dict) or not all(
            isinstance(key, str) and isinstance(value, str) and len(key) < 512 and len(value) < 512
            for key, value in choices.items()
        ):
            raise ValueError("llm_drafter_choice: model file name -> drafter file, Auto or None.")
    if "llm_spec_profiles" in result:
        from ruinedfooocus.backends.llama.speculation import validate_profiles

        result["llm_spec_profiles"] = validate_profiles(result["llm_spec_profiles"])
    if "image_component_profiles" in result:
        from ruinedfooocus.features.models.component_profiles import validate_profiles

        result["image_component_profiles"] = validate_profiles(result["image_component_profiles"])
    for key, value in result.items():
        if key == "model_recipe_path" and (not isinstance(value, str) or len(value) > 4096):
            raise ValueError("model_recipe_path: choose a local recipe or leave blank.")
        if (
            key == "model_recipe_sha256"
            and value is not None
            and (not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value))
        ):
            raise ValueError("model_recipe_sha256: invalid saved recipe identity.")
        if key == "sdcpp_vulkan_device" and (
            not isinstance(value, str) or not re.fullmatch(r"Vulkan[0-9]+", value)
        ):
            raise ValueError("sdcpp_vulkan_device: choose an exact backend name such as Vulkan0.")
        if key in COMPUTE_CHOICES and value not in COMPUTE_CHOICES[key]:
            raise ValueError(f"{key}: choose a listed option.")
        if key in COMPUTE_MEMORY_FIELDS:
            if value in (None, ""):
                result[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key}: enter a number, not a boolean.")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise ValueError(f"{key}: enter a non-negative number or leave blank.") from None
            if not math.isfinite(number) or number < 0:
                raise ValueError(f"{key}: enter a finite non-negative number.")
            result[key] = number
        if key == "startup_listen":
            if value in (None, ""):
                result[key] = None
                continue
            if not isinstance(value, str):
                raise ValueError("startup_listen: enter an IP address, localhost, or leave blank.")
            value = value.strip()
            if value != "localhost":
                try:
                    ip_address(value)
                except ValueError:
                    raise ValueError(
                        "startup_listen: enter an IP address, localhost, or leave blank."
                    ) from None
            result[key] = value
        if (
            key == "rag_embedding_model"
            and value not in RAG_EMBEDDING_MODELS
            and not (
                isinstance(value, str)
                and len(value) < 4096
                and value.startswith(OWN_EMBEDDING_PREFIX)
                and value.lower().endswith(".gguf")
            )
        ):
            raise ValueError(f"{key}: choose a listed option.")
        if key in ENUM_FIELDS and value not in ENUM_FIELDS[key]:
            raise ValueError(f"{key}: choose a listed option.")
        if key in BOOLEAN_FIELDS and type(value) is not bool:
            raise ValueError(f"{key}: choose enabled or disabled (a boolean).")
        if key in INTEGER_RANGES or key in FLOAT_RANGES:
            if key == "startup_port" and (
                value is None or value == "" or (type(value) is int and value == 0)
            ):
                # The port field shows 0 for "automatic"; store it as unset.
                result[key] = None
                continue
            if isinstance(value, bool):
                raise ValueError(f"{key}: enter a number, not a boolean.")
            try:
                # Integer seeds and decimal text can exceed float's exact range.
                if key in INTEGER_RANGES and isinstance(value, (int, str)):
                    number = Decimal(value) if isinstance(value, str) else value
                else:
                    number = float(value)
            except (TypeError, ValueError, InvalidOperation):
                raise ValueError(f"{key}: enter a number.") from None
            finite = (
                number.is_finite() and math.isfinite(number)
                if isinstance(number, Decimal)
                else (isinstance(number, int) or math.isfinite(number))
            )
            if not finite:
                raise ValueError(f"{key}: enter a finite number.")
            low, high = (INTEGER_RANGES | FLOAT_RANGES)[key]
            if (low is not None and number < low) or (high is not None and number > high):
                raise ValueError(f"{key}: number is outside the supported range.")
            if key in INTEGER_RANGES and number != int(number):
                raise ValueError(f"{key}: enter a whole number.")
            result[key] = int(number) if key in INTEGER_RANGES else number
        if key == "language" and (not isinstance(value, str) or not value.strip()):
            raise ValueError("language: choose a supported language.")
    from ruinedfooocus.features.image_editing import native_control_recipes

    feature = native_control_recipes
    if any(key in result for key in feature.FIELDS):
        validated = feature.replay_values(result, clear_images=False)
        result.update((key, validated[key]) for key in feature.FIELDS if key in result)
    from ruinedfooocus.features.image_editing import krea_style, lora_hooks

    if any(key in result for key in krea_style.FIELDS):
        validated = krea_style.values(result)
        if "krea_style_lora" in result:
            result["krea_style_lora"] = validated.name
        if "krea_style_strength" in result:
            result["krea_style_strength"] = validated.strength

    if any(key in result for key in lora_hooks.FIELDS):
        validated = lora_hooks.replay_values(result)
        result.update((key, validated[key]) for key in lora_hooks.FIELDS if key in result)
    from ruinedfooocus.features.image_processing import wevisone

    if any(key in result for key in wevisone.DEFAULTS):
        validated = wevisone.parameters(dict(result, controlnet={}))
        result.update((key, validated[key]) for key in wevisone.DEFAULTS if key in result)
    from ruinedfooocus.features.image_processing.still_image_utilities import ADJUSTMENTS

    for feature in ADJUSTMENTS:
        if any(key in result for key in feature.DEFAULTS):
            validated = feature.parameters(result)
            result.update((key, validated[key]) for key in feature.DEFAULTS if key in result)
    from ruinedfooocus.features.image_processing.depth_utilities import FACE_OUTPUT_DEFAULTS
    from ruinedfooocus.features.image_processing import utility_face

    if any(key in result for key in FACE_OUTPUT_DEFAULTS):
        validated = utility_face.parameters(result)
        result.update((key, validated[key]) for key in FACE_OUTPUT_DEFAULTS if key in result)
    return result
