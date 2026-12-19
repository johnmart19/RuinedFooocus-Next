"""SD4x input checks and output size; no loading, acquisition or routing."""


def require_sd4x_input(control_type, source, *, inpainting=False):
    if inpainting:
        raise ValueError("Masked inpainting is not available for this SD4x checkpoint.")
    if control_type != "edit" or source is None:
        raise ValueError("This SD4x checkpoint requires Diffusion 4× upscale with a source image.")


def sd4x_size(image):
    from PIL import ImageOps

    image = ImageOps.exif_transpose(image)
    return image.width * 4, image.height * 4
