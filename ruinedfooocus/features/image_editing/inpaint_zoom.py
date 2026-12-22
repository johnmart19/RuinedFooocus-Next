"""Repaint a small painted area on an enlarged crop, then put it back.

A model draws eyes or a hand from the few pixels they have in the whole picture. Cut out with
some of its surroundings and enlarged to the size the model works at, the same area gets many
times the detail, and the rest of the picture is never redrawn.
"""

from math import ceil, sqrt

from PIL import Image, ImageChops, ImageFilter

WORK_PIXELS = 1024 * 1024
STEP = 16
# The crop must leave out this much of the picture and enlarge the area noticeably.
MOST_OF_PICTURE = 0.6
LEAST_ZOOM = 1.15


def region(mask, grow=0, denoise=1.0):
    """(left, top, right, bottom) to repaint around the painted area, or None when the whole
    picture is as good. A strong repaint sees more of the picture, to fit new content in."""
    painted = mask.convert("L").point(lambda value: 255 if value > 127 else 0).getbbox()
    if painted is None:
        return None
    width, height = mask.size
    left, top, right, bottom = painted
    around = max(right - left, bottom - top) * (0.5 if denoise <= 0.6 else 1.0)
    around = ceil(max(around, 64)) + grow
    box = [left - around, top - around, right + around, bottom + around]
    # Long thin areas (two eyes) get height too: the model needs a picture-like shape.
    wide, high = box[2] - box[0], box[3] - box[1]
    if wide > 2 * high:
        box[1], box[3] = box[1] - (wide // 2 - high) // 2, box[3] + (wide // 2 - high) // 2
    elif high > 2 * wide:
        box[0], box[2] = box[0] - (high // 2 - wide) // 2, box[2] + (high // 2 - wide) // 2
    box = (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area > MOST_OF_PICTURE * width * height:
        return None
    if sqrt(WORK_PIXELS / area) < LEAST_ZOOM and width * height < 1.5 * WORK_PIXELS:
        return None
    return box


def work_size(box):
    """The size the crop is repainted at: about a megapixel in its own shape."""
    width, height = box[2] - box[0], box[3] - box[1]
    scale = sqrt(WORK_PIXELS / (width * height))
    return tuple(max(STEP, round(side * scale / STEP) * STEP) for side in (width, height))


def seam(mask, box, grow, blur):
    """The crop's mask for putting it back: grown like the repainted area, with a soft edge
    that ends before the crop does."""
    part = mask.convert("L").crop(box).point(lambda value: 255 if value > 127 else 0)
    # A large MaxFilter is slow: grow in steps.
    for _ in range(grow // 4):
        part = part.filter(ImageFilter.MaxFilter(9))
    part = part.filter(ImageFilter.GaussianBlur(blur))
    inside = Image.new("L", part.size, 0)
    edge = min(blur, min(part.size) // 8)
    # Where the crop ends inside the picture its border keeps the original pixels.
    sides = (
        edge if box[0] > 0 else 0,
        edge if box[1] > 0 else 0,
        part.width - (edge if box[2] < mask.width else 0),
        part.height - (edge if box[3] < mask.height else 0),
    )
    inside.paste(255, sides)
    return ImageChops.multiply(part, inside.filter(ImageFilter.GaussianBlur(max(1, edge // 3))))
