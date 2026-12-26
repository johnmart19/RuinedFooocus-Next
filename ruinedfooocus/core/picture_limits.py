"""The largest picture RF writes: above it the Gallery, the Editor and Chat cannot open it."""

import math

MAX_SIDE = 32768
MAX_PIXELS = 64 * 1024 * 1024


def fitted(width, height):
    """The size itself, or the largest allowed one of the same proportions."""
    scale = min(1.0, MAX_SIDE / max(width, height), math.sqrt(MAX_PIXELS / (width * height)))
    if scale == 1.0:
        return width, height
    return max(1, int(width * scale)), max(1, int(height * scale))


def limited(images):
    """Pictures as ComfyUI holds them ([number, height, width, channels]), not above the limit."""
    height, width = images.shape[1:3]
    size = fitted(width, height)
    if size == (width, height):
        return images
    import torch
    from torch.nn import functional

    print(
        f"[Picture] {width} x {height} is above 64 megapixels: saved at {size[0]} x {size[1]}.",
        flush=True,
    )
    # One at a time: a picture of 133 megapixels takes 1.6 GB.
    return torch.cat(
        [
            functional.interpolate(
                image[None].movedim(-1, 1).float().cpu(),
                size=size[::-1],
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )
            .clamp(0, 1)
            .movedim(1, -1)
            for image in images
        ]
    )
