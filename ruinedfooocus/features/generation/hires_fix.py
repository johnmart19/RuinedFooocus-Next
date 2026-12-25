"""Native ComfyUI two-pass Hires Fix (Latent or pixel-upscaler + second KSampler pass)."""

HIRES_UPSCALER_LATENT = "Latent"
HIRES_UPSCALE_METHODS = ("nearest-exact", "bilinear", "area", "bicubic", "bislerp")
MAX_COMFY_SEED = (1 << 63) - 1


# What a Hires Fix image saves, so Reuse makes the same image again.
HIRES_FIELDS = (
    "hires_enabled",
    "hires_scale",
    "hires_upscaler",
    "hires_upscale_method",
    "hires_steps",
    "hires_denoise",
    "hires_seed",
)


def hires_upscaler_choices():
    """Return 'Latent' followed by all available pixel upscalers (neural models and AMD FSR)."""
    from ruinedfooocus.features.generation import automatic_upscale

    return [HIRES_UPSCALER_LATENT] + [
        choice
        for choice in automatic_upscale.choices()
        if choice != "Off" and not choice.startswith("4× AMD FSR ")
    ]


def takes_steps(model, workflow=""):
    """Whether the refining pass runs the Hires steps. A workflow that samples through
    SamplerCustom refines with the end of its own schedule, and the number changes nothing."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        template = workflow or comfy_templates.template_for(model)
        nodes = comfy_templates.workflow(template).prompt.values()
        return any(node["class_type"] == "KSampler" for node in nodes)
    except Exception:  # Without ComfyUI's data the control stays.
        return True


def resolve_hires_upscaler(selection):
    """Return (name, native_scale) for a pixel hires upscaler, or (None, 1) for Latent."""
    if selection in (None, "", HIRES_UPSCALER_LATENT, "Off"):
        return None, 1
    from ruinedfooocus.features.generation import automatic_upscale

    return automatic_upscale.resolve(selection)


def resolve_hires_seed(base_seed, hires_seed):
    """Return an explicit second-pass seed or derive a deterministic one from base_seed."""
    if hires_seed is not None and int(hires_seed) >= 0:
        return int(hires_seed)
    return (int(base_seed) + 1) & MAX_COMFY_SEED
