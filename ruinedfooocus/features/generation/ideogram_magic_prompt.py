"""Ideogram 4.6 magic prompt: the native node rewrites a prompt into the model's caption."""

import hashlib
from pathlib import Path
import re
import weakref

KEY = "ideogram_magic_prompt"
CAPTION = "ideogram_magic_prompt_caption"
CAPTION_SEED = "ideogram_magic_prompt_caption_seed"
CACHE = "_ideogram_magic_prompt_cache"
ROLE = "ideogram-magic-prompt-lora"
CATEGORY = "loras"
FILENAME = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
CATALOGUE_KEY = f"loras/{FILENAME}"


def user_lora(name):
    """False for the magic prompt LoRA: the option loads it on the text encoder only.

    Activated as an ordinary LoRA it would also patch the image model, with any model.
    """
    return Path(str(name)).name != FILENAME


FAMILY = "Ideogram46"
SNAPBACK = "ideogram_snapback"
# The official 4.6 edit template's Snapback settings.
SNAPBACK_DEFAULTS = {"change_threshold": 15.0, "blur": 8.0, "feather": 60.0, "shade_match": True}
SNAPBACK_ENABLED = "ideogram_snapback_enabled"
# Request key, native input, bounds (the node's own limits).
SNAPBACK_FIELDS = (
    ("ideogram_snapback_threshold", "change_threshold", 0.0, 255.0),
    ("ideogram_snapback_blur", "blur", 0.0, 64.0),
    ("ideogram_snapback_feather", "feather", 0.0, 512.0),
)
SNAPBACK_SHADE = "ideogram_snapback_shade_match"
# The 4.6 encoder's tokenizer (Qwen3-VL chat template) does not parse SD weights:
# "(open hand:1.5)" and "\\(" reach the language model as literal characters.
WEIGHTS_REMOVED = "ideogram_prompt_weights_removed"
_WEIGHT = re.compile(r"\(([^()]*?):\s*-?\d+(?:\.\d+)?\s*\)")
_ESCAPED = re.compile(r"\\([()\[\]])")


def plain_prompt(data, prompt):
    """Ideogram 4.6 only: unwrap "(text:1.5)" weights and "\\(" escapes.

    Plain parentheses stay, since 4.6 renders requested text literally. Ideogram 4's
    tokenizer parses weights itself, so other families are returned unchanged.
    """
    from ruinedfooocus.features.generation.native_sampling import KEY as PLAN

    plan = (data or {}).get(PLAN)
    if plan is None or plan.family != FAMILY or not isinstance(prompt, str):
        return prompt
    text, previous = prompt, None
    while text != previous:  # Nested weights unwrap from the inside out.
        previous, text = text, _WEIGHT.sub(r"\1", text)
    text = _ESCAPED.sub(r"\1", text)
    if text != prompt:
        data[WEIGHTS_REMOVED] = True
    return text


def snapback_settings(data):
    """The request's Snapback choice; omitted values use the official defaults."""
    data = data or {}
    enabled = data.get(SNAPBACK_ENABLED)
    if enabled is not None and not isinstance(enabled, bool):
        raise ValueError("Snapback must be on or off.")
    settings = dict(SNAPBACK_DEFAULTS)
    for key, native, low, high in SNAPBACK_FIELDS:
        value = data.get(key)
        if value is None:
            continue
        if type(value) not in (int, float) or not low <= value <= high:
            raise ValueError(
                f"Snapback {native.replace('_', ' ')} must be from {low:g} to {high:g}."
            )
        settings[native] = float(value)
    shade = data.get(SNAPBACK_SHADE)
    if shade is not None:
        if not isinstance(shade, bool):
            raise ValueError("Snapback shade matching must be on or off.")
        settings["shade_match"] = shade
    return enabled is not False, settings


def requested(data):
    value = (data or {}).get(KEY)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ValueError("The Ideogram 4.6 magic prompt setting must be on or off.")
    return value


def capture(data, plan, manager):
    """Return the LoRA to prepare with the request, or None when the option is off."""
    from ruinedfooocus.features.generation.image_preparation import _artifact

    if not requested(data):
        return None
    if plan is None or plan.family != FAMILY:
        raise ValueError("The magic prompt only works with an Ideogram 4.6 model.")
    return _artifact(manager, ROLE, CATEGORY, FILENAME, CATALOGUE_KEY)


def _pixels_digest(image):
    return hashlib.sha256(image.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def apply(owner, data, prompt, seed, manager, check_cancelled, *, references=()):
    """Return the caption to encode; the original prompt stays in the request metadata.

    With edit references the node writes an edit instruction from the images, the
    first being the image being edited, as in the official 4.6 edit template.
    """
    if not requested(data):
        return prompt
    from ruinedfooocus.features.generation.native_sampling import KEY as PLAN

    plan = data.get(PLAN)
    if plan is None or plan.family != FAMILY:
        raise ValueError("The magic prompt only works with an Ideogram 4.6 model.")
    if not str(prompt).strip():
        raise ValueError("Write a prompt for the Ideogram 4.6 magic prompt to expand.")
    import comfy.sd
    import comfy.utils
    from comfy_extras.nodes_ideogram4 import Ideogram46MagicPrompt
    from ruinedfooocus.features.generation.image_preparation import prepared_asset

    from ruinedfooocus.features.models.model_identity import file_signature

    check_cancelled()
    with prepared_asset(data, ROLE, FILENAME, manager, CATEGORY) as path:
        width, height = int(data["width"]), int(data["height"])
        # One caption per prompt, size, LoRA and loaded encoder: later images of a run
        # reuse it and its encoded conditioning, so only the sampling seed changes.
        encoder = owner.xl_base_patched.clip.cond_stage_model
        references = tuple(references or ())
        key = (
            str(prompt),
            width,
            height,
            tuple(file_signature(path)),
            tuple(_pixels_digest(image) for image in references),
        )
        cached = getattr(owner, CACHE, None)
        # A weak reference matches the live encoder without keeping an old one in memory.
        if cached is not None and cached[0] == key and cached[1]() is encoder:
            caption, caption_seed = cached[2], cached[3]
        else:
            import comfy.model_management as memory

            # Writing a caption runs the 8B encoder for up to 2,048 tokens, working
            # memory ComfyUI's load estimate does not count. With the diffusion model
            # still resident the Windows driver pages the overflow into system RAM
            # (measured: 5 tokens/s and 8.7 GiB spilled instead of about 18 tokens/s),
            # so move the other models off the GPU first; sampling loads them back.
            memory.unload_all_models()
            memory.soft_empty_cache()
            lora = comfy.utils.load_torch_file(str(path), safe_load=True)
            # As in the official template: strength_model 0, strength_clip 1.
            clip = comfy.sd.load_lora_for_models(None, owner.xl_base_patched.clip, lora, 0, 1)[1]
            del lora
            check_cancelled()
            caption_seed = int(seed or 0) % 2**64
            options = dict(width=width, height=height)
            if references:
                options["images"] = {
                    f"image{index}": image for index, image in enumerate(references, 1)
                }
            caption = Ideogram46MagicPrompt.execute(clip, str(prompt), caption_seed, **options)[0]
            del clip
            memory.soft_empty_cache()
            setattr(owner, CACHE, (key, weakref.ref(encoder), caption, caption_seed))
    check_cancelled()
    data[CAPTION] = caption
    data[CAPTION_SEED] = caption_seed
    return caption


def snapback(image, reference, data):
    """Restore pixels the edit did not change (official defaults unless the request sets them).

    The native node returns the edit unchanged when its size does not match the
    reference (other than the reference's own 32-pixel grid).
    """
    enabled, settings = snapback_settings(data)
    if not enabled:
        data[SNAPBACK] = dict(settings, applied=False, enabled=False)
        return image
    from comfy_extras.nodes_ideogram4 import Ideogram46Snapback

    result = Ideogram46Snapback.execute(image, reference, **settings)[0]
    data[SNAPBACK] = dict(
        settings,
        enabled=True,
        applied=tuple(result.shape) == tuple(image.shape) and result is not image,
        reference_size=[int(reference.shape[2]), int(reference.shape[1])],
    )
    return result
