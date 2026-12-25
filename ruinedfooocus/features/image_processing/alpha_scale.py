"""Resampling pictures with transparency: alpha beside RGB-only tools, and no dark edges from
the color stored under transparent pixels."""


def scaled_alpha(alpha, decoded):
    """The source alpha ([1, H, W, 1], 0-1) at the upscaled image's size."""
    import torch.nn.functional as F

    resized = F.interpolate(
        alpha.movedim(-1, 1).float(),
        size=(int(decoded.shape[1]), int(decoded.shape[2])),
        mode="bicubic",
        align_corners=False,
    )
    return resized.clamp(0.0, 1.0).movedim(1, -1).to(decoded.dtype).to(decoded.device)


def has_transparency(pixels):
    """Whether [1, H, W, C] pixels have an alpha channel that is not fully opaque."""
    return pixels.shape[-1] == 4 and bool((pixels[..., 3] < 1).any())


def resample(pixels, function):
    """``function`` (a linear resampling) on RGBA, where a pixel counts as much as it is seen."""
    import torch

    color, alpha = pixels[..., :3], pixels[..., 3:]
    weighted = function(torch.cat((color * alpha, alpha), dim=-1))
    alpha = weighted[..., 3:]
    # Fully transparent results keep the plain resampled color: nothing is seen there.
    plain = function(color)
    seen = alpha > 1 / 512
    result = torch.where(seen, weighted[..., :3] / torch.where(seen, alpha, 1), plain)
    # A division by a small alpha enlarges the overshoot of a bicubic edge.
    return torch.cat((result.clamp(color.min(), color.max()), alpha), dim=-1)


def filled(color, alpha, reach):
    """``color`` with the fully transparent pixels in the average color of what is seen
    within ``reach`` pixels, for tools that mix neighbors in their own way."""
    import torch
    from torch.nn.functional import avg_pool2d

    def average(values):
        values = values.movedim(-1, 1)
        for size, padding in (((1, 2 * reach + 1), (0, reach)), ((2 * reach + 1, 1), (reach, 0))):
            values = avg_pool2d(values, size, stride=1, padding=padding)
        return values.movedim(1, -1)

    weight = average(alpha)
    near = (alpha <= 0) & (weight > 1e-6)
    return torch.where(near, average(color * alpha) / torch.where(near, weight, 1), color)
