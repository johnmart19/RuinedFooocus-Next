"""Ideogram 4.6 magic prompt: the native node rewrites a prompt into the model's caption."""

KEY = "ideogram_magic_prompt"
CAPTION = "ideogram_magic_prompt_caption"
ROLE = "ideogram-magic-prompt-lora"
CATEGORY = "loras"
FILENAME = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
CATALOGUE_KEY = f"loras/{FILENAME}"
FAMILY = "Ideogram46"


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


def apply(owner, data, prompt, seed, manager, check_cancelled):
    """Return the caption to encode; the original prompt stays in the request metadata."""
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

    check_cancelled()
    with prepared_asset(data, ROLE, FILENAME, manager, CATEGORY) as path:
        lora = comfy.utils.load_torch_file(str(path), safe_load=True)
        # As in the official template: strength_model 0, strength_clip 1.
        clip = comfy.sd.load_lora_for_models(None, owner.xl_base_patched.clip, lora, 0, 1)[1]
        del lora
        check_cancelled()
        caption = Ideogram46MagicPrompt.execute(
            clip,
            str(prompt),
            int(seed) % 2**64,
            width=int(data["width"]),
            height=int(data["height"]),
        )[0]
        del clip
    check_cancelled()
    data[CAPTION] = caption
    return caption
