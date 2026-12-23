"""Image-only preparation shared by the inpaint editor and pipeline."""

from PIL import Image, ImageOps

# numpy is imported where pixels are handled: saved settings are validated through
# `outpaint_margins` during startup, before the installer may replace numpy.


OUTPAINT_MARGINS = ("outpaint_left", "outpaint_top", "outpaint_right", "outpaint_bottom")
OUTPAINT_MAX_MARGIN = 1024
OUTPAINT_MAX_SIDE = 4096
OUTPAINT_MAX_FEATHER = 128
OUTPAINT_DEFAULT_FEATHER = 32


def inpaint_supported(family, model=None):
    """Whether masked editing and canvas extension can run for this model.

    A model with an official ComfyUI inpaint template can; RF's own pipeline
    covers the listed families.
    """
    from ruinedfooocus.features.models.image_components import ALIASES

    if family in ("FluxInpaint", "QwenImage21") or ALIASES.get(family, family) == "SDXL":
        return True
    if model is None:
        return False
    from ruinedfooocus.features.generation import comfy_templates

    return bool(comfy_templates.inpaint_template_for(model))


def outpaint_margins(data):
    margins = tuple(data.get(key, 0) for key in OUTPAINT_MARGINS)
    if any(
        type(value) not in (int, float)
        or not 0 <= value <= OUTPAINT_MAX_MARGIN
        or int(value) != value
        for value in margins
    ):
        raise ValueError("Canvas extension margins must be whole pixels from 0 to 1024.")
    return tuple(map(int, margins))


def fit_outpaint(image, borders):
    """(picture, borders) made smaller together where the extended canvas would be too large:
    a 4096 px picture could get no space around it at all."""
    sides = ("left", "top", "right", "bottom")
    left, top, right, bottom = (int(borders.get(side) or 0) for side in sides)
    width, height = image.width + left + right, image.height + top + bottom
    part = min(1.0, OUTPAINT_MAX_SIDE / max(width, height))
    if part == 1:
        return image, borders
    size = (max(1, int(image.width * part)), max(1, int(image.height * part)))
    fitted = {side: int((borders.get(side) or 0) * part) for side in sides}
    return image.resize(size, 1), {**borders, **fitted}  # 1: Lanczos


def outpaint_size(source_size, margins):
    left, top, right, bottom = margins
    width, height = source_size[0] + left + right, source_size[1] + top + bottom
    if max(width, height) > OUTPAINT_MAX_SIDE:
        raise ValueError(
            f"The extended canvas must be at most {OUTPAINT_MAX_SIDE} pixels on each side."
        )
    return width, height


def blend_masked_image(decoded, pixels, mask, plan):
    """Keep the source pixels outside the edit mask after VAE decoding."""
    from ruinedfooocus.features.image_editing.image_geometry import restore_reference_frame

    decoded = decoded.float()
    original = restore_reference_frame(pixels, plan).to(decoded)
    blend = restore_reference_frame(mask.unsqueeze(-1), plan).to(decoded)
    return original.lerp(decoded, blend)


def load_source(value, *, preserve_alpha=False):
    if value is None:
        raise ValueError("Select a source image before enabling inpainting.")
    try:
        if isinstance(value, Image.Image):
            return ImageOps.exif_transpose(value).convert("RGBA" if preserve_alpha else "RGB")
        with Image.open(value) as source:
            return ImageOps.exif_transpose(source).convert("RGBA" if preserve_alpha else "RGB")
    except (OSError, TypeError, ValueError) as error:
        raise ValueError("Select a readable source image for inpainting.") from error


def source_and_mask(value, editor, *, preserve_alpha=False, allow_empty=False):
    import numpy as np

    source = load_source(value, preserve_alpha=preserve_alpha)
    layers = editor.get("layers") if isinstance(editor, dict) else None
    if not isinstance(layers, (list, tuple)) or not layers:
        if allow_empty:
            return source, None
        raise ValueError("Paint a mask before running inpainting.")
    layer = layers[0]
    if isinstance(layer, Image.Image):
        if layer.mode != "RGBA":
            raise ValueError("The inpaint mask must have an alpha channel.")
    else:
        pixels = np.asarray(layer)
        if pixels.ndim != 3 or pixels.shape[2] != 4 or pixels.dtype != np.uint8:
            raise ValueError("The inpaint mask must be an RGBA image.")
        layer = Image.fromarray(pixels)
    mask = layer.getchannel("A")
    if mask.getbbox() is None:
        if allow_empty:
            return source, None
        raise ValueError("Paint a mask before running inpainting.")
    resample = Image.Resampling.BILINEAR if preserve_alpha else Image.Resampling.LANCZOS
    return source, mask.resize(source.size, resample)
