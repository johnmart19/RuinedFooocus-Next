"""Which image-tool kinds run without the generation checkpoint.

API admission, asset capture, worker dispatch and size planning share these
decisions. Each caller keeps its own validation and captured request data.
"""

from ruinedfooocus.features.image_processing import still_image_utilities

# Native vision models and SeedVR2 restoration read the source image only.
NATIVE_VISION_KINDS = ("detect", "segment", "depth-map", "restore-seedvr2")
# Pixel tools that may still reuse an installed model of their own.
PIXEL_KINDS = ("rembg", "upscale")


def normalized(kind):
    return str(kind or "").lower()


def is_native_utility(kind):
    """A native vision operation or a still-image utility, never a generation."""
    kind = normalized(kind)
    return kind in NATIVE_VISION_KINDS or still_image_utilities.is_utility(kind)


def skips_generation(kind):
    """Utilities and pixel tools that bypass checkpoint conditioning and sampling."""
    return is_native_utility(kind) or normalized(kind) in PIXEL_KINDS
