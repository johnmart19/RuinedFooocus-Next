"""The still picture of a 3D model for its Gallery card, drawn on the processor.

The page used to open every model in its 3D viewer for this: a 137 MB file stops the page
for seconds and takes graphics memory. This reads the file and draws its triangles into a
small picture instead, in the colours the viewer shows ("As painted").
"""

import io
from pathlib import Path

import numpy as np

SIZE = 512
FINE = 2  # Drawn at this many times the size, then averaged.
FROM = (0.35, 0.18, 0.9)  # Where the viewer first looks from (model3dScene.ts).
FIELD_OF_VIEW = 45.0
MARGIN = 1.12
FILL = 0.92  # Of the picture's height or width.
TEXTURE = 2048  # More is not seen in a picture of this size.
BATCH = 3_000_000  # Pixels tested at once.
PLAIN = np.array([208, 138, 80], np.float32) / 255  # The viewer's colour for bare shapes.
SUFFIXES = (".glb", ".gltf", ".stl")


def _camera(low, high):
    """(position, right, up, towards the camera), framing the box like lib/fitView.ts."""
    size, centre = np.maximum(high - low, 1e-9), (low + high) / 2
    back = np.array(FROM) / np.linalg.norm(FROM)
    right = np.cross([0.0, 1.0, 0.0], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    half = np.tan(np.radians(FIELD_OF_VIEW) / 2)
    corners = np.array(np.meshgrid(*[(-0.5, 0.5)] * 3)).reshape(3, -1).T * size
    reach = np.maximum(np.abs(corners @ right), np.abs(corners @ up))
    distance = (corners @ back + reach * MARGIN / half).max()
    return centre + back * distance, right, up, back


def _nearest(corners, depth, size):
    """For every pixel the nearest triangle, or -1, and its weights there. ``corners``
    (N, 3, 2) are in pixels, ``depth`` (N, 3) the distance of each corner."""
    import torch

    corners, depth = torch.from_numpy(corners), torch.from_numpy(depth)
    x, y = corners.unbind(-1)
    area = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    left, top = x.amin(1).sub(0.5).ceil().clamp_min(0), y.amin(1).sub(0.5).ceil().clamp_min(0)
    wide = (x.amax(1).sub(0.5).floor().clamp_max(size - 1) - left + 1).clamp_min(0)
    tall = (y.amax(1).sub(0.5).floor().clamp_max(size - 1) - top + 1).clamp_min(0)
    boxes = (wide * tall).long()
    boxes[area.abs() < 1e-12] = 0
    left, top, wide = left.long(), top.long(), wide.long()
    ends = boxes.cumsum(0)
    # Depth and triangle in one number, so that the smallest is the nearest triangle.
    far = torch.iinfo(torch.int64).max
    best = torch.full((size * size,), far, dtype=torch.int64)
    near, reach = depth.min(), (depth.max() - depth.min()).clamp_min(1e-12)

    def weights(triangle, column, row):
        px, py = column + 0.5 - x[triangle, 2], row + 0.5 - y[triangle, 2]
        a = (
            (y[triangle, 1] - y[triangle, 2]) * px + (x[triangle, 2] - x[triangle, 1]) * py
        ) / area[triangle]
        b = (
            (y[triangle, 2] - y[triangle, 0]) * px + (x[triangle, 0] - x[triangle, 2]) * py
        ) / area[triangle]
        return torch.stack([a, b, 1 - a - b], -1)

    total, start, begin = int(ends[-1]), 0, 0
    while start < total:
        stop = max(int(torch.searchsorted(ends, start + BATCH, right=True)), begin + 1)
        end = int(ends[stop - 1])
        if end > start:
            triangle = torch.repeat_interleave(torch.arange(begin, stop), boxes[begin:stop])
            offset = torch.arange(start, end) - (ends - boxes)[triangle]
            column = left[triangle] + offset % wide[triangle]
            row = top[triangle] + offset // wide[triangle]
            share = weights(triangle, column, row)
            inside = (share > -1e-5).all(1)
            triangle, share = triangle[inside], share[inside]
            away = 1 / (share / depth[triangle]).sum(1)
            code = ((away - near) / reach * 0x3FFFFFFF).long().clamp_(0, 0x3FFFFFFF) << 32
            pixel = row[inside] * size + column[inside]
            best.scatter_reduce_(0, pixel, code | triangle, reduce="amin")
        begin, start = stop, end
    shown = torch.nonzero(best != far).squeeze(1)
    triangle = best[shown] & 0xFFFFFFFF
    share = weights(triangle, shown % size, shown // size) / depth[triangle]
    share /= share.sum(1, keepdim=True)
    return shown.numpy(), triangle.numpy(), share.numpy()


def _stl(path):
    """The corners of a binary STL's triangles (N, 3, 3), turned upright (its Z is up)."""
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little")
    if len(data) != 84 + count * 50 or not count:
        raise ValueError("Only binary STL files have a picture.")
    raw = np.frombuffer(data, np.dtype([("v", "<f4", (4, 3)), ("a", "<u2")]), count, 84)
    return raw["v"][:, 1:].astype(np.float64)


def _parts(path):
    """[(corners (N, 3, 3), colour of (triangle, weights))] of a model file."""
    from PIL import Image

    from ruinedfooocus.core import mesh_export

    if Path(path).suffix.lower() == ".stl":
        return [(_stl(path), lambda triangle, share: None)]
    document = mesh_export.read(path)
    parts = []
    pictures = {}
    for part in document.primitives:
        material = document.materials[part.material] if part.material is not None else None
        factor = np.array(material.base_color[:3] if material else (1, 1, 1), np.float32)
        picture = None
        if material and material.base_image is not None and part.uvs is not None:
            if material.base_image not in pictures:
                image = Image.open(io.BytesIO(document.images[material.base_image][0]))
                step = max(1, max(image.size) // TEXTURE)
                image = image.convert("RGB")
                small = np.asarray(image.reduce(step) if step > 1 else image, np.float32) / 255
                pictures[material.base_image] = small
            picture = pictures[material.base_image]
            if np.ptp(picture[::16, ::16].reshape(-1, 3), axis=0).max() < 14 / 255:
                factor, picture = factor * picture.mean((0, 1)), None

        def colour(
            triangle, share, part=part, factor=factor, picture=picture, bare=material is None
        ):
            corners = part.faces[triangle]
            if picture is None and part.colors is None:
                return None if bare else ("shade", factor)
            shown = np.ones((len(triangle), 3), np.float32)
            if picture is not None:
                uv = np.einsum("nij,ni->nj", part.uvs[corners], share)
                tall, wide = picture.shape[:2]
                shown = picture[
                    (uv[:, 1] % 1 * tall).astype(int) % tall,
                    (uv[:, 0] % 1 * wide).astype(int) % wide,
                ]
            if part.colors is not None:
                shown = shown * np.einsum("nij,ni->nj", part.colors[corners][..., :3], share)
            return shown * factor

        parts.append((part.positions[part.faces], colour))
    return parts


def draw(path):
    """The model as an RGBA picture, or a ValueError for a file this cannot read."""
    from PIL import Image

    parts = _parts(path)
    corners = np.concatenate([part[0] for part in parts])
    low, high = corners.reshape(-1, 3).min(0), corners.reshape(-1, 3).max(0)
    eye, right, up, back = _camera(low, high)
    size = SIZE * FINE
    away = (eye - corners) @ back
    if not np.isfinite(away).all() or away.min() <= 0:
        raise ValueError("This model has no size to show.")
    scale = size / 2 / np.tan(np.radians(FIELD_OF_VIEW) / 2) / away
    seen = np.stack(
        [size / 2 + (corners - eye) @ right * scale, size / 2 - (corners - eye) @ up * scale], -1
    )
    # The box is larger than what it holds: the card shows the model as large as it can.
    least, most = seen.reshape(-1, 2).min(0), seen.reshape(-1, 2).max(0)
    zoom = size * FILL / max(float((most - least).max()), 1e-9)
    seen = (seen - (least + most) / 2) * zoom + size / 2
    pixel, triangle, share = _nearest(seen.astype(np.float32), away.astype(np.float32), size)
    if not len(pixel):
        raise ValueError("This model has nothing to show.")
    shown, first = np.zeros((len(pixel), 3), np.float32), 0
    for own, colour in parts:
        here = np.flatnonzero((triangle >= first) & (triangle < first + len(own)))
        found = colour(triangle[here] - first, share[here]) if len(here) else None
        if found is None or isinstance(found, tuple):
            # Without paint its shape is shown by light, as in the viewer.
            a, b, c = np.moveaxis(own[triangle[here] - first], 1, 0)
            normal = np.cross(b - a, c - a)
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
            normal *= np.sign(normal @ back)[:, None]
            light = 0.35 + 0.65 * np.clip(normal @ _LIGHT, 0, 1)
            found = (found[1] if found else PLAIN) * light[:, None]
        shown[here] = found
        first += len(own)
    canvas = np.zeros((size * size, 4), np.float32)
    canvas[pixel] = np.concatenate([shown.clip(0, 1), np.ones((len(pixel), 1), np.float32)], 1)
    canvas = canvas.reshape(SIZE, FINE, SIZE, FINE, 4).mean((1, 3))
    canvas[..., :3] /= np.maximum(canvas[..., 3:], 1e-6)
    return Image.fromarray((canvas * 255 + 0.5).astype(np.uint8), "RGBA")


_LIGHT = np.array([0.45, 0.7, 0.55]) / np.linalg.norm([0.45, 0.7, 0.55])
