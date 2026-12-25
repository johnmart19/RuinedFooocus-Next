"""Repaint a small painted area on an enlarged crop, then put it back.

A model draws eyes or a hand from the few pixels they have in the whole picture. Cut out with
some of its surroundings and enlarged to the size the model works at, the same area gets many
times the detail, and the rest of the picture is never redrawn.
"""

from math import ceil, sqrt

import numpy
from PIL import Image, ImageChops, ImageFilter

WORK_PIXELS = 1024 * 1024
STEP = 16
# The crop must leave out this much of the picture and enlarge the area noticeably.
MOST_OF_PICTURE = 0.6
LEAST_ZOOM = 1.15
# An outpaint's new sides: how soft their first colours are, and how far they reach in.
FILL_BLUR = 24
MIRROR_BLUR = 3
EDGE_STRIP, MOSTLY = 48, 0.45
EDGE_FADE = 40  # pixels in which what ends at the old edge fades into its background
LEAST_OVERLAP = 32


def region(mask, grow=0, denoise=1.0, least=0):
    """(left, top, right, bottom) to repaint around the painted area, or None when the whole
    picture is as good. A strong repaint sees more of the picture, to fit new content in; one
    side of the crop has at least ``least`` pixels where the picture does."""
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
    for low, high, side in ((0, 2, width), (1, 3, height)):
        missing = min(least, side) - (box[high] - box[low])
        if missing > 0:
            box[low], box[high] = box[low] - missing // 2, box[high] + missing - missing // 2
        # At the picture's edge the other side gets what is missing.
        over = max(0, -box[low]) - max(0, box[high] - side)
        if least and over:
            box[low], box[high] = box[low] + over, box[high] + over
    box = (max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3]))
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area > MOST_OF_PICTURE * width * height:
        return None
    if sqrt(WORK_PIXELS / area) < LEAST_ZOOM and width * height < 1.5 * WORK_PIXELS:
        return None
    return box


def _painted(mask, grow):
    """The painted area in black and white, ``grow`` pixels larger (in steps of 4)."""
    import cv2

    area = mask.convert("L").point(lambda value: 255 if value > 127 else 0)
    reach = 4 * (grow // 4)
    if reach < 4:
        return area
    square = numpy.ones((2 * reach + 1, 2 * reach + 1), "uint8")
    # Nothing beyond the picture grows into it.
    return Image.fromarray(
        cv2.dilate(numpy.asarray(area), square, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    )


def blanked(image, mask, grow, color):
    """The picture with the painted area, grown like the repainted one, in one plain colour."""
    result = image.convert("RGB")
    result.paste(color, (0, 0), _painted(mask, max(4, grow)))
    return result


def without_strokes(image, mask):
    """The picture without the lettering in the painted area, or as it is when more than thin
    strokes are painted. Small letters a model was told to remove came back as other letters, as
    it copied what it saw. An object is left to the model: smoothed over, it leaves a smear."""
    import cv2

    pixels = numpy.asarray(image.convert("RGB"))
    painted = numpy.asarray(mask.convert("L")) > 127
    background = cv2.medianBlur(pixels, 41)
    # A large plain object is its own background there, and only its outline would look thin.
    small = cv2.resize(background, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    wide = cv2.resize(cv2.medianBlur(small, 101), background.shape[1::-1])
    objects = (numpy.abs(background.astype(int) - wide).max(axis=2) > 48) & painted
    if objects.sum() > 0.03 * painted.sum():
        return image
    differs = (numpy.abs(pixels.astype(int) - background).max(axis=2) > 14) & painted
    strokes = differs.astype("uint8")
    thick = cv2.morphologyEx(strokes, cv2.MORPH_OPEN, numpy.ones((13, 13), "uint8"))
    if (
        not strokes.any()
        or strokes.sum() > 0.35 * painted.sum()
        or thick.sum() > 0.1 * strokes.sum()
    ):
        return image
    strokes = cv2.dilate(strokes, numpy.ones((7, 7), "uint8"))
    return Image.fromarray(cv2.inpaint(pixels, strokes, 5, cv2.INPAINT_TELEA))


def work_size(box):
    """The size the crop is repainted at: about a megapixel in its own shape."""
    width, height = box[2] - box[0], box[3] - box[1]
    scale = sqrt(WORK_PIXELS / (width * height))
    return tuple(max(STEP, round(side * scale / STEP) * STEP) for side in (width, height))


def seam(mask, box, grow, blur):
    """The crop's mask for putting it back: grown like the repainted area, with a soft edge
    that ends before the crop does."""
    part = _painted(mask.convert("L").crop(box), grow)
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


def _background(line):
    """An edge line of a picture without what is small on it: a shoulder or a strand that
    ends there goes, a horizon stays (the median of each point's wide neighbourhood)."""
    points = numpy.linspace(0, len(line) - 1, min(len(line), 64)).round().astype(int)
    reach = max(1, round(len(points) * 0.35))
    middle = numpy.stack(
        [
            numpy.median(line[points[max(0, i - reach) : i + reach + 1]], axis=0)
            for i in range(len(points))
        ]
    )
    every = numpy.arange(len(line))
    return numpy.stack([numpy.interp(every, points, middle[:, c]) for c in range(3)], axis=1)


def detailed(image, margins):
    """Whether the sides that grow show a scene, not a plain background: most of their
    edge differs from its own background."""
    pixels = numpy.asarray(image.convert("RGB")).astype(numpy.float32)
    turned = pixels.swapaxes(0, 1)
    left, top, right, bottom = margins
    shares = [
        (numpy.abs(strip - _background(numpy.median(strip, axis=0))).max(axis=2) > 16).mean()
        for grows, strip in (
            (left, turned[:EDGE_STRIP]),
            (right, turned[-EDGE_STRIP:]),
            (top, pixels[:EDGE_STRIP]),
            (bottom, pixels[-EDGE_STRIP:]),
        )
        if grows
    ]
    return max(shares) > MOSTLY


def _grown(pixels, before, after):
    """``pixels`` with rows added above and below: the edge row, fading to its background."""
    parts = [pixels]
    for count, line, first in ((before, pixels[0], True), (after, pixels[-1], False)):
        if not count:
            continue
        near = numpy.exp(-numpy.arange(count) / EDGE_FADE)[:, None, None]
        rows = near * line + (1 - near) * _background(line)
        parts.insert(0, rows[::-1]) if first else parts.append(rows)
    return numpy.concatenate(parts)


def extend(image, margins, feather=0):
    """(canvas, mask, seam) of an outpaint with ``margins`` (left, top, right, bottom).

    The new sides continue a plain background in its own colours and mirror a detailed
    scene, for the model to draw over; the mask covers them and an
    overlap of the picture; ``seam`` fades from the new sides to the picture over it."""
    left, top, right, bottom = margins
    pixels = numpy.asarray(image.convert("RGB"))
    sides = ((top, bottom), (left, right))
    if detailed(image, margins):
        filled = Image.fromarray(numpy.pad(pixels, (*sides, (0, 0)), mode="symmetric"))
        canvas = filled.filter(ImageFilter.GaussianBlur(MIRROR_BLUR))
    else:
        grown = _grown(pixels.astype(numpy.float32), top, bottom)
        grown = _grown(grown.swapaxes(0, 1), left, right).swapaxes(0, 1)
        filled = Image.fromarray(grown.round().astype(numpy.uint8))
        canvas = filled.filter(ImageFilter.GaussianBlur(FILL_BLUR))
    canvas.paste(image.convert("RGB"), (left, top))
    overlap = max(int(feather), LEAST_OVERLAP)
    height, width = pixels.shape[:2]
    # Distance of each pixel of the picture to the nearest side that grows.
    far = numpy.full((height, width), overlap, dtype=numpy.float32)
    across, down = numpy.arange(width), numpy.arange(height)[:, None]
    for grows, distance in (
        (left, across),
        (right, width - 1 - across),
        (top, down),
        (bottom, height - 1 - down),
    ):
        if grows:
            far = numpy.minimum(far, distance)
    far = numpy.pad(far, sides, constant_values=-1)
    mask = numpy.where(far < overlap, 255, 0).astype(numpy.uint8)
    seam = numpy.clip(255 * (1 - (far + 1) / overlap), 0, 255).astype(numpy.uint8)
    return canvas, Image.fromarray(mask), Image.fromarray(seam)
