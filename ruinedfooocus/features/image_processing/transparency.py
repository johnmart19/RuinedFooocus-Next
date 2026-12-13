"""Show describers a transparent image as it is: a subject without a background.

An RGBA image converted straight to RGB shows whatever colour is stored under its
transparent pixels, usually black, and a describer then reports a black
background. The image is placed on white instead, and the description names the
background as transparent.
"""

import re

# Share of clearly see-through pixels that makes the background transparent,
# rather than a soft edge or a few stray pixels.
BACKGROUND_SHARE = 0.02
VISION_NOTE = (
    "The image has a transparent background, shown here as plain white. "
    "Name the background only as 'transparent background'; do not describe a white background."
)
_PLAIN = r"(?:(?:plain|solid|pure|simple|clean|stark|blank|flat|empty)\s+)*"
_SHADE = r"(?:white|black|dark|light|gr[ae]y)"
_BACKGROUND = re.compile(rf"\b{_PLAIN}{_SHADE}\s+(?:background|backdrop)\b", re.IGNORECASE)
_REPEATED = re.compile(r"\btransparent background(?:\s*,\s*transparent background\b)+", re.I)
_NAMED = re.compile(r"\btransparent\s+background\b", re.IGNORECASE)


def alpha_channel(image):
    """The image's alpha as an L image, or None when it has none."""
    if not callable(getattr(image, "getbands", None)):
        return None
    if "A" in image.getbands():
        return image.getchannel("A")
    if "transparency" in image.info:
        return image.convert("RGBA").getchannel("A")
    return None


def has_transparent_background(image):
    alpha = alpha_channel(image)
    if alpha is None:
        return False
    histogram = alpha.histogram()
    return sum(histogram[:128]) >= BACKGROUND_SHARE * max(1, sum(histogram))


def flatten(image, color=(255, 255, 255)):
    """RGB pixels with any transparency placed on `color`, never on stored pixels."""
    from PIL import Image

    if alpha_channel(image) is None:
        return image.convert("RGB")
    layer = image.convert("RGBA")
    canvas = Image.new("RGBA", layer.size, (*color, 255))
    canvas.alpha_composite(layer)
    return canvas.convert("RGB")


def name_transparent_background(text, *, tags=False):
    """Replace the white the describer was shown with what the image has."""
    if not isinstance(text, str) or not text.strip():
        return text
    if tags:
        kept = [
            part.strip()
            for part in text.split(",")
            if part.strip() and not _BACKGROUND.fullmatch(part.strip())
        ]
        if not any(_NAMED.fullmatch(part) for part in kept):
            kept.append("transparent background")
        return ", ".join(kept)
    text = _REPEATED.sub("transparent background", _BACKGROUND.sub("transparent background", text))
    if _NAMED.search(text):
        return text
    return (
        text.rstrip()
        + (" " if text.rstrip().endswith((".", "!", "?")) else ". ")
        + ("Transparent background.")
    )
