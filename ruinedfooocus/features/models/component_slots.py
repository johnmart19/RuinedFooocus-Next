"""Which text encoder or VAE a file name of a ComfyUI workflow stands for (no imports of torch).

A workflow names its parts by file ("qwen_3_8b_fp8mixed.safetensors"); a user's choice names
a slot ("clip_qwen3_8b"). Both the component list and the graph ask here which slot a file
fills, so a choice reaches exactly the loader it is meant for: a second text encoder that
only rewrites the prompt keeps its own file.
"""

from pathlib import Path
import re

from ruinedfooocus.features.models.component_candidates import (
    TEXT_TYPES,
    VAE_CHANNELS,
    VAE_LAYOUTS,
    category_of,
)

# File names ComfyUI's workflows and the usual downloads use, with ComfyUI's encoder type.
# The first match counts.
_ENCODERS = tuple(
    (re.compile(pattern), name)
    for pattern, name in (
        (r"umt5", "UMT5_XXL"),
        (r"old_?t5", "T5_XXL_OLD"),
        (r"t5_?xxl|t5_?v1_1_?xxl", "T5_XXL"),
        (r"byt5", "BYT5_SMALL_GLYPH"),
        (r"clip_?l(_|$)|vit_l", "CLIP_L"),
        (r"clip_?g(_|$)|bigg", "CLIP_G"),
        (r"llava", "LLAVA_LLAMA3"),
        (r"llama_?(3_1_8b|q\d)", "LLAMA3_8"),
        (r"gemma_?2_2b", "GEMMA_2_2B"),
        (r"gemma_?3_4b", "GEMMA_3_4B"),
        (r"jina_?clip", "JINA_CLIP_2"),
        (r"qwen_?3_?vl_32b", "QWEN3VL_32B"),
        (r"qwen_?3_?vl_8b", "QWEN3VL_8B"),
        (r"qwen_?3_?vl_4b", "QWEN3VL_4B"),
        (r"qwen_?2_5_vl_7b", "QWEN25_7B"),
        (r"qwen_?2_5_vl(_3b)?_", "QWEN25_3B"),
        (r"qwen_?3_5_9b", "QWEN35_9B"),
        (r"qwen_?3_0?_?6b", "QWEN3_06B"),
        (r"qwen_?3_4b", "QWEN3_4B"),
        (r"qwen_?3_8b", "QWEN3_8B"),
        (r"ministral_3_3b", "MINISTRAL_3_3B"),
        (r"mistral_?3_small", "MISTRAL3_24B_PRUNED_FLUX2"),
        (r"gpt_oss_20b", "GPT_OSS_20B"),
        (r"ming_image.*ling", "MING_IMAGE"),
    )
)
_VAES = tuple(
    (re.compile(pattern), key)
    for pattern, key in (
        (r"^ae(_|$)", "vae_flux"),
        (r"flux_?2_vae|full_encoder_small_decoder", "vae_flux2"),
        (r"qwen_image_(2_1|21)", "vae_qwen_image21"),
        (r"minimax_h3_image_vae", "vae_minimax_h3_image"),
        (r"ming_image", "vae_ming_image"),
        (r"mage_flow", "vae_mage_flow"),
        (r"qwen_image_layered", "vae_qwen_image_layered"),
        (r"qwen_image", "vae_qwen_image"),
        (r"wan_?2_1_vae", "vae_wan"),
        (r"lumina_?2", "vae_lumina2"),
        (r"sd_?3.*vae", "vae_sd3"),
        (r"sdxl", "vae_sdxl"),
        (r"vae_ft_mse|sd_?15", "vae_sd"),
        (r"hunyuan_image_2_1_vae", "vae_hunyuan_image21"),
        (r"hunyuan_image_refiner_vae", "vae_hunyuan_refiner"),
    )
)
# The slot an encoder fills in a model without slots of its own in the family table.
_ENCODER_SLOT = {
    "T5_XXL": "clip_t5",
    "CLIP_L": "clip_l",
    "CLIP_G": "clip_g",
    "LLAMA3_8": "clip_llama",
    "GEMMA_2_2B": "clip_gemma",
    "GEMMA_3_4B": "clip_gemma3",
    "JINA_CLIP_2": "clip_jina",
    "QWEN25_7B": "clip_qwen25",
    "QWEN25_3B": "clip_omnigen2_3b",
    "QWEN3_06B": "clip_qwen3_06b",
    "QWEN3_4B": "clip_qwen3_4b",
    "QWEN3_8B": "clip_qwen3_8b",
    "QWEN3VL_4B": "clip_qwen3vl_4b",
    "QWEN3VL_8B": "clip_qwen3vl_8b",
    "QWEN3VL_32B": "clip_minimax_h3_image",
    "QWEN35_9B": "clip_qwen35_9b",
    "MINISTRAL_3_3B": "clip_ministral3",
    "MISTRAL3_24B_PRUNED_FLUX2": "clip_mistral3",
    "GPT_OSS_20B": "clip_lens_gpt_oss",
    "MING_IMAGE": "clip_ming_image",
}
# Qwen Image Layered runs in Qwen Image's slots with a VAE that keeps transparency.
_SHARED_SLOT = {"vae_qwen_image_layered": "vae_qwen_image"}
_TEMPLATE_KEY = re.compile(r"template_(clip|vae)(_\d+)?")


def _stem(name):
    return re.sub(r"[^a-z0-9]+", "_", Path(str(name).replace("\\", "/")).stem.lower())


def encoder_type(name):
    """ComfyUI's encoder type of a published file name, else None."""
    stem = _stem(name)
    return next((kind for pattern, kind in _ENCODERS if pattern.search(stem)), None)


def _vae_slot(name):
    stem = _stem(name)
    return next((slot for pattern, slot in _VAES if pattern.search(stem)), None)


def vae_contract(name=None, key=None):
    """(latent channels, layout) of a VAE slot or of a published VAE file name, else None.
    With both, the name decides where its VAE is a special one in that slot."""
    named = _vae_slot(name) if name else None
    if key is None or _SHARED_SLOT.get(named) == key:
        key = named
    return (VAE_CHANNELS[key], VAE_LAYOUTS[key]) if key in VAE_CHANNELS else None


def is_slot_name(key):
    from ruinedfooocus.features.models.resource_defaults import RESOURCE_DEFAULTS

    return key in RESOURCE_DEFAULTS or bool(_TEMPLATE_KEY.fullmatch(str(key)))


def slot_for(category, name, preferred=()):
    """The slot a workflow's file fills: one of the family's own (``preferred``), else the
    general one for this encoder or VAE, else None."""
    from ruinedfooocus.features.models.resource_defaults import RESOURCE_DEFAULTS

    for key in preferred:
        if category_of(key) == category and fills(key, name):
            return key
    if category == "clip":
        return _ENCODER_SLOT.get(encoder_type(name))
    key = _vae_slot(name)
    key = _SHARED_SLOT.get(key, key)
    return key if key in RESOURCE_DEFAULTS else None


def fills(key, name, template_file=""):
    """Whether the workflow file ``name`` is what slot ``key`` stands for. ``template_file``:
    the file the slot was read from, for a slot named after its place in the workflow."""
    if template_file and _stem(name) == _stem(template_file):
        return True
    if category_of(key) == "clip":
        kind = encoder_type(name)
        return kind is not None and (
            kind in TEXT_TYPES.get(key, ()) or kind == encoder_type(template_file)
        )
    if _SHARED_SLOT.get(_vae_slot(name)) == key:
        return True
    wanted = vae_contract(key=key) or vae_contract(template_file)
    return wanted is not None and vae_contract(name) == wanted
