"""Native SD4x conditioning helpers; no loading, acquisition or routing."""


def require_sd4x_input(control_type, source, *, inpainting=False):
    if inpainting:
        raise ValueError("Masked inpainting is not available for this SD4x checkpoint.")
    if control_type != "edit" or source is None:
        raise ValueError("This SD4x checkpoint requires Diffusion 4× upscale with a source image.")


def sd4x_size(image):
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image)
    return image.width * 4, image.height * 4


def sd4x_conditioning(positive, negative, pixels, noise_augmentation=0.0):
    """Use native four-times geometry, normalized source and zero latent creation."""
    from comfy_extras.nodes_sdupscale import SD_4XUpscale_Conditioning

    if not 0.0 <= noise_augmentation <= 1.0:
        raise ValueError("SD4x noise augmentation must be between 0 and 1.")
    result = SD_4XUpscale_Conditioning.execute(
        images=pixels,
        positive=positive,
        negative=negative,
        scale_ratio=4.0,
        noise_augmentation=noise_augmentation,
    )
    return result[0], result[1], result[2]
