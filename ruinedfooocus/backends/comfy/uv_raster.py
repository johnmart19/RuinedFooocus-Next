"""A fast drop-in for ComfyUI's UV rasterizer (nodes_mesh_postprocess).

ComfyUI tests every triangle against each 64-pixel tile: 16,384 passes over 3 million
triangles for an 8K texture. Most triangles there cover a dozen texels, so this walks each
triangle's own bounding box instead, in batches. The result is the same: the texel's first
covering triangle, its barycentric coordinates and the coverage.
"""

import numpy as np

EPS = 1e-6
BATCH = 24_000_000  # Texels tested at once: about 1 GB.


def rasterize(faces_np, uvs_np, texture_size, device=None):
    import torch

    if device is None:
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
    size = int(texture_size)
    none = faces_np.shape[0]
    first = torch.full((size * size,), none, dtype=torch.long, device=device)
    bary = torch.zeros((size, size, 3), device=device)
    if none == 0:
        zero = first.view(size, size)
        return zero, bary, torch.zeros_like(zero, dtype=torch.bool)
    uvs = torch.from_numpy(np.ascontiguousarray(uvs_np, dtype=np.float32)).to(device)
    faces = torch.from_numpy(np.ascontiguousarray(faces_np).astype(np.int64)).to(device)
    corners = (uvs * float(size))[faces]  # [F,3,2]
    x, y = corners.unbind(-1)
    denom = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    left = x.amin(1).floor().clamp_(0, size - 1).long()
    top = y.amin(1).floor().clamp_(0, size - 1).long()
    width = x.amax(1).ceil().clamp_(0, size - 1).long() - left + 1
    height = y.amax(1).ceil().clamp_(0, size - 1).long() - top + 1
    area = width * height
    area[denom.abs() <= 1e-20] = 0

    def weights(triangle, column, row):
        cx, cy, den = x[triangle], y[triangle], denom[triangle]
        px, py = column + 0.5 - cx[:, 2], row + 0.5 - cy[:, 2]
        b0 = ((cy[:, 1] - cy[:, 2]) * px + (cx[:, 2] - cx[:, 1]) * py) / den
        b1 = ((cy[:, 2] - cy[:, 0]) * px + (cx[:, 0] - cx[:, 2]) * py) / den
        return b0, b1, 1.0 - b0 - b1

    ends = area.cumsum(0)
    total, begin, start = int(ends[-1]), 0, 0
    while start < total:
        # Whole triangles up to the batch size; a huge one goes alone.
        stop = int(torch.searchsorted(ends, start + BATCH, right=True))
        stop = max(stop, begin + 1)
        counts = area[begin:stop]
        end = int(ends[stop - 1])
        if end > start:
            triangle = torch.repeat_interleave(
                torch.arange(begin, stop, device=device), counts, output_size=end - start
            )
            offset = torch.arange(start, end, device=device) - (ends - area)[triangle]
            column = left[triangle] + offset % width[triangle]
            row = top[triangle] + offset // width[triangle]
            b0, b1, b2 = weights(triangle, column, row)
            inside = (b0 >= -EPS) & (b1 >= -EPS) & (b2 >= -EPS)
            first.scatter_reduce_(0, (row * size + column)[inside], triangle[inside], reduce="amin")
        begin, start = stop, end
    covered = first < none
    texel = torch.nonzero(covered).squeeze(1)
    for part in texel.split(BATCH):
        values = weights(first[part], part % size, part // size)
        bary.view(-1, 3)[part] = torch.stack(values, dim=-1)
    first[~covered] = 0
    return first.view(size, size), bary, covered.view(size, size)


def install():
    """Use it in every loaded copy of ComfyUI's module (the node loader and an import by
    name each make one). A ComfyUI version without the function keeps its own code."""
    import sys

    name = "_rasterize_uv_barycentric"
    for module in list(sys.modules.values()):
        original = getattr(module, "__dict__", {}).get(name)
        if original is not None and original is not rasterize:
            module.__dict__.setdefault("_rf_original" + name, original)
            setattr(module, name, rasterize)
