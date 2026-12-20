"""Alpha that follows an RGB-only operation's change of size."""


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
