"""Ideogram 4.6 magic prompt: the native node rewrites a prompt into the model's caption."""

import hashlib
import weakref

KEY = "ideogram_magic_prompt"
CAPTION = "ideogram_magic_prompt_caption"
CAPTION_SEED = "ideogram_magic_prompt_caption_seed"
CACHE = "_ideogram_magic_prompt_cache"
ROLE = "ideogram-magic-prompt-lora"
CATEGORY = "loras"
FILENAME = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
CATALOGUE_KEY = f"loras/{FILENAME}"
FAMILY = "Ideogram46"
SNAPBACK = "ideogram_snapback"
# The official 4.6 edit template's Snapback settings.
SNAPBACK_DEFAULTS = {"change_threshold": 15.0, "blur": 8.0, "feather": 60.0, "shade_match": True}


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
            setattr(owner, CACHE, (key, weakref.ref(encoder), caption, caption_seed))
    check_cancelled()
    data[CAPTION] = caption
    data[CAPTION_SEED] = caption_seed
    return caption


def snapback(image, reference, data):
    """Restore pixels the edit did not change, with the official 4.6 edit defaults.

    The native node returns the edit unchanged when its size does not match the
    reference (other than the reference's own 32-pixel grid).
    """
    from comfy_extras.nodes_ideogram4 import Ideogram46Snapback

    result = Ideogram46Snapback.execute(image, reference, **SNAPBACK_DEFAULTS)[0]
    data[SNAPBACK] = dict(
        SNAPBACK_DEFAULTS,
        applied=tuple(result.shape) == tuple(image.shape) and result is not image,
        reference_size=[int(reference.shape[2]), int(reference.shape[1])],
    )
    return result
