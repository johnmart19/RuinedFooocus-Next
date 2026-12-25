"""Keep what an 8-bit canvas or an ordinary save would lose of a source picture: 16-bit and
EXR samples, embedded color profiles and the rotation of phone photos."""

from io import BytesIO
from pathlib import Path

# Modes with 8-bit samples Pillow converts to RGBA without loss.
PLAIN_MODES = ("1", "L", "LA", "P", "RGB", "RGBA")
PNG16 = {"output_format": "png", "output_bit_depth": "16-bit", "output_color_space": "sRGB"}


def foreign_profile(image):
    """The ICC profile of a PIL picture whose colors are not sRGB, or None."""
    profile = image.info.get("icc_profile")
    if not profile:
        return None
    from PIL import ImageCms

    try:
        name = ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(BytesIO(profile)))
    except (ImageCms.PyCMSError, OSError, TypeError, ValueError):
        return None  # Unreadable: the numbers are taken as sRGB.
    return None if "srgb" in name.lower() else profile


def to_srgb(image):
    """An 8-bit PIL picture as sRGB RGBA. Without a foreign profile only the mode changes."""
    profile = foreign_profile(image)
    if profile is None:
        return image.convert("RGBA")
    from PIL import ImageCms

    colors = image if image.mode in ("CMYK", "L") else image.convert("RGB")
    source = ImageCms.ImageCmsProfile(BytesIO(profile))
    if getattr(source.profile, "xcolor_space", "").strip() == "RGB":
        colors = colors.convert("RGB")
    try:
        colors = ImageCms.profileToProfile(
            colors, source, ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
    except ImageCms.PyCMSError as error:
        raise ValueError(
            "The image's embedded color profile could not be converted to sRGB."
        ) from error
    result = colors.convert("RGBA")
    if image.has_transparency_data:
        result.putalpha(image.convert("RGBA").getchannel("A"))
    result.info.pop("icc_profile", None)
    return result


def precise(path):
    """Whether a file has 16-bit or floating-point samples that the image tools can keep."""
    from PIL import Image

    from ruinedfooocus.features.image_processing.native_image_formats import needs_preview

    path = Path(path)
    if not needs_preview(path):
        return False
    if path.suffix.lower() == ".exr":
        return True
    with Image.open(path) as image:
        return foreign_profile(image) is None


def output_for(action, options, path, frame):
    """The output settings that keep the source's precision for an Editor adjustment.

    The page sends none, so they follow the picture; settings in ``options`` win."""
    if any(name in options for name in PNG16):
        return {}
    operation = options.get("color_operation", "blend") if action == "image-color" else None
    if operation == "sdr-to-hdr":
        return {
            "output_format": "exr",
            "output_bit_depth": "16-bit float",
            "output_color_space": "HDR",
        }
    if frame.dtype == "uint8" or not precise(path):
        return {}
    if action == "image-mask":
        return dict(PNG16) if options.get("mask_operation") == "channel" else {}
    if frame.color_space in ("sRGB", "embedded ICC") or operation not in (None, "morphology"):
        return dict(PNG16)
    return {
        "output_format": "exr",
        "output_bit_depth": "32-bit float",
        "output_color_space": frame.color_space,
    }


def srgb16(imported):
    """An EXR or HDR source as 16-bit sRGB, for the tools that work on encoded sRGB."""
    from dataclasses import replace

    import numpy as np

    from ruinedfooocus.features.image_processing.native_image_formats import convert_color

    pixels = convert_color(imported.pixels, imported.color_space, "sRGB").clamp(0, 1).numpy()
    return replace(
        imported,
        pixels=(pixels * 65535).round().astype(np.uint16),
        color_space="sRGB",
        bit_depth="16-bit",
    )


def painted_source(path, painted, cache):
    """(samples, output settings) of a precise source with an 8-bit painted canvas on it.

    Where the canvas still shows the source, the source's own samples stay; only what was
    painted takes the canvas's 8-bit colors. None when the canvas replaces the source."""
    import numpy as np
    from PIL import Image

    from ruinedfooocus.features.image_processing.native_image_formats import (
        convert_color,
        display_image,
        read_image,
    )

    if not precise(path):
        return None
    source = read_image(path)
    space, samples = source.color_space, np.asarray(source.pixels)
    if samples.dtype == np.uint8 or space not in ("sRGB", "HDR", "linear", "linear ACEScg"):
        return None
    with Image.open(display_image(path, cache)) as shown:
        before = np.asarray(shown.convert("RGBA")).astype(np.int16)
    canvas = np.asarray(painted.convert("RGBA"))
    if before.shape != canvas.shape:
        return None
    scale = 65535 if samples.dtype == np.uint16 else 1
    values = samples.astype(np.float32) / scale
    if values.ndim == 2 or values.shape[-1] == 1:
        values = np.repeat(values.reshape(*values.shape[:2], 1), 3, axis=-1)
    if values.shape[-1] == 3:
        values = np.concatenate((values, np.ones_like(values[..., :1])), axis=-1)
    # Browsers round 16-bit samples to 8 bits differently, by at most a level or two. The
    # color of a fully transparent pixel does not come back from a canvas.
    close = np.abs(before - canvas).max(axis=-1) <= 2
    close |= (before[..., 3] == 0) & (canvas[..., 3] == 0)
    result = np.where(close[..., None], values, convert_color(canvas, "sRGB", space).numpy())
    if (result[..., 3] == 1).all():
        result = result[..., :3]
    if scale == 65535 and space == "sRGB":
        return (np.clip(result, 0, 1) * 65535).round().astype(np.uint16), dict(PNG16)
    return result.astype(np.float32), {
        "output_format": "exr",
        "output_bit_depth": "32-bit float",
        "output_color_space": space,
    }
