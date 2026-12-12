"""Operation-specific native image conditioning; no acquisition or model loading."""


def is_flux_inpaint(model):
    """Identify the native 96-channel Flux variant, independently of display names."""
    config = getattr(getattr(model, "model_config", None), "unet_config", {})
    return config.get("image_model") == "flux" and config.get("in_channels") == 96


def require_inpaint_input(model, inpainting):
    if is_flux_inpaint(model) and not inpainting:
        raise ValueError(
            "This Flux inpaint checkpoint requires Inpainting with a Main image and painted mask."
        )


def flux_inpaint_conditioning(positive, negative, vae, pixels, mask, grow_mask_by=20):
    """Preserve native source/mask concat conditioning and the original sampling latent."""
    from nodes import InpaintModelConditioning
    from comfy_extras.nodes_mask import GrowMask

    if not 0 <= grow_mask_by <= 128:
        raise ValueError("Mask expansion must be between 0 and 128 pixels.")
    if grow_mask_by:
        mask = GrowMask.execute(mask, expand=grow_mask_by, tapered_corners=False)[0]
    return InpaintModelConditioning().encode(
        positive=positive,
        negative=negative,
        vae=vae,
        pixels=pixels,
        mask=mask,
        noise_mask=True,
    )


def refiner_text_conditioning(clip, text, width, height, *, negative=False):
    """Use native SDXL refiner geometry and positive/negative aesthetic defaults."""
    from comfy_extras.nodes_clip_sdxl import CLIPTextEncodeSDXLRefiner

    return CLIPTextEncodeSDXLRefiner.execute(
        clip=clip, text=text, width=width, height=height, ascore=2.5 if negative else 6.0
    )[0]
