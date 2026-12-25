"""comfy-kitchen's INT8 attention for picture and video models on AMD graphics cards.

ComfyUI runs it only when asked (--use-ck-attention), and then for text encoders and
other helpers too. RF gives it to the diffusion models it was compared on (FAMILIES),
one by one, so everything else keeps PyTorch's attention.
"""

# One call on an RX 7900 XTX handles about 1.6e13 products a second, twice what PyTorch's
# attention does: a part of this size takes it about 12 ms (comfy_compat.ATTENTION_PART).
PART = 2.0e11
# ComfyUI's names of the model families whose pictures stayed as good with the same seeds
# (Flux2: Klein's edits). MageFlow's edits came out wrong and Omnigen2 lost a word of a
# sign, so they, and every family not compared, are left out. MOSS-Image gains nothing.
FAMILIES = frozenset({"SDXL", "Anima", "Krea2", "Ideogram46", "Flux2", "Boogu"})


def _in_parts(attention):
    """``attention`` with big calls run in parts, so that the desktop is drawn in between
    (RF does the same for PyTorch's attention, which this one goes around)."""
    from ruinedfooocus.backends.comfy.comfy_compat import FULL_UNITS, attention_in_parts

    def int8_attention(q, k, v, *, scale=None, attn_mask=None):
        # A mask can depend on the query row, so only unmasked calls are split.
        if attn_mask is None and q.ndim == 4 and q.is_cuda:
            import torch

            units = getattr(torch.cuda.get_device_properties(q.device), "multi_processor_count", 0)
            products = q.shape[0] * q.shape[1] * q.shape[2] * k.shape[2] * q.shape[3]
            share = PART * max(1, units or FULL_UNITS) / FULL_UNITS
            parts = max(1, min(q.shape[2], round(products / share)))
            if parts > 1:
                return attention_in_parts(attention, parts, q, k, v, scale=scale)
        return attention(q, k, v, scale=scale, attn_mask=attn_mask)

    int8_attention._rf_in_parts = True
    return int8_attention


# ComfyUI's flags for one attention everywhere (Settings, or the command line).
CHOSEN = (
    "use_split_cross_attention",
    "use_quad_cross_attention",
    "use_pytorch_cross_attention",
    "use_sage_attention",
    "use_flash_attention",
    "use_ck_attention",
)


def _wanted(patcher) -> bool:
    from comfy.cli_args import args

    if any(getattr(args, name, False) for name in CHOSEN):
        return False  # The user's own choice.
    return type(getattr(patcher.model, "model_config", None)).__name__ in FAMILIES


def install() -> bool:
    """Once ComfyUI is loaded: split INT8 attention's big calls wherever it is used, and
    choose it for the models that gain from it. False where it cannot run."""
    import torch

    if not torch.version.hip:
        return False
    import comfy.ldm.modules.attention as attention
    import comfy.sd
    import comfy_kitchen

    if not attention.COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE:
        return False
    if getattr(comfy_kitchen.int8_attention, "_rf_in_parts", False):
        return True
    comfy_kitchen.int8_attention = _in_parts(comfy_kitchen.int8_attention)
    int8 = attention.attention_comfy_kitchen_int8
    # Its second entry quantizes first and then runs as one piece: never split.
    int8.container_function = None

    def chosen(patcher):
        options = patcher.model_options.setdefault("transformer_options", {})
        if "optimized_attention_override" not in options and _wanted(patcher):
            patcher.set_model_optimized_attention(int8)
            print("Attention for this model: INT8 (faster)", flush=True)
        return patcher

    load_model = comfy.sd.load_diffusion_model_state_dict
    load_checkpoint = comfy.sd.load_state_dict_guess_config

    def load_diffusion_model_state_dict(*args, **kwargs):
        patcher = load_model(*args, **kwargs)
        return patcher if patcher is None else chosen(patcher)

    def load_state_dict_guess_config(*args, **kwargs):
        found = load_checkpoint(*args, **kwargs)
        if found and found[0] is not None:
            chosen(found[0])
        return found

    comfy.sd.load_diffusion_model_state_dict = load_diffusion_model_state_dict
    comfy.sd.load_state_dict_guess_config = load_state_dict_guess_config
    return True
