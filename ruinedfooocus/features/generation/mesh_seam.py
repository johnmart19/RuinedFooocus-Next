"""The seam between two 3D models that show the same thing: long hair behind a joined head.

Both models guess what the picture does not show, so strands, depth and colour differ there. Just
above the cut the upper model takes on the lower one's surface, colour and shading, seen from an
upright axis; where they meet they are the same. The cut goes through the triangles, not
around them.
"""

import numpy as np

ANGLES = 360  # Of the full circle; 0 looks away from the camera.
STEP = 0.01  # Between two heights, in head sizes.
BAND = 0.35  # Above the cut the upper model changes over this height.
SIDE, SOFT = 60, 45  # Fully up to this angle from the back, then fading over so many degrees.
# Surfaces further apart than this share of the radius are not the same thing (hair, a neck).
APART = 0.45
# Further apart in colour than this it is something else (skin beside hair): the shape is taken
# on, not the paint.
OTHER = 70


def split(part, values):
    """The part with each triangle cut where ``values`` (one per point, linear in space) pass
    zero, and the new values: afterwards no triangle has both signs."""
    from dataclasses import replace

    signs = values[part.faces] > 0
    crossing = signs.any(1) & ~signs.all(1)
    if not crossing.any():
        return part, values
    faces, signs = part.faces[crossing], signs[crossing]
    # Turned so that the corner alone on its side comes first.
    alone = np.where(signs.sum(1) == 1, signs.argmax(1), (~signs).argmax(1))
    turn = (alone[:, None] + np.arange(3)) % 3
    first, second, third = np.take_along_axis(faces, turn, 1).astype(np.int64).T
    edges = np.sort(np.vstack([np.stack([first, second], 1), np.stack([first, third], 1)]), 1)
    edges, index = np.unique(edges, axis=0, return_inverse=True)
    index = index.reshape(-1) + len(part.points)
    one, other = edges.T
    share = (values[one] / (values[one] - values[other]))[:, None]

    def between(array):
        return np.vstack([array, array[one] * (1 - share) + array[other] * share]).astype(
            array.dtype
        )

    near, far = index[: len(first)], index[len(first) :]
    added = np.vstack(
        [
            np.stack([first, near, far], 1),
            np.stack([near, second, third], 1),
            np.stack([near, third, far], 1),
        ]
    )
    return (
        replace(
            part,
            points=between(part.points),
            normals=between(part.normals),
            places=between(part.places),
            faces=np.vstack([part.faces[~crossing], added.astype(part.faces.dtype)]),
        ),
        np.r_[values, np.zeros(len(edges), values.dtype)],
    )


class Around:
    """Points as (angle, row, reach) around an upright axis; angle 0 is behind."""

    def __init__(self, x, z, low, high):
        self.x, self.z, self.low, self.high = x, z, low, high
        self.shape = (int(np.ceil((high - low) / STEP)), ANGLES)

    def place(self, points):
        x, z = points[:, 0] - self.x, points[:, 2] - self.z
        return np.arctan2(x, -z), np.hypot(x, z)

    def outer(self, part, rows, texture, limit):
        """{"reach", "colour", "normal", "known"} of the outermost surface at each cell."""
        inside = ((rows[part.faces] > self.low) & (rows[part.faces] < self.high)).any(1)
        faces = part.faces[inside]
        shares = np.random.default_rng(0).dirichlet(np.ones(3), 12).astype(np.float32)
        shares = np.vstack([shares, np.full((1, 3), 1 / 3, np.float32)])

        def spread(values):
            return np.einsum("sc,fc...->fs...", shares, values[faces]).reshape(
                -1, *values.shape[1:]
            )

        points, row = spread(part.points), spread(rows)
        angle, reach = self.place(points)
        kept = (row > self.low) & (row < self.high) & (reach < limit)
        line = ((row[kept] - self.low) / STEP).astype(int).clip(0, self.shape[0] - 1)
        column = ((angle[kept] / (2 * np.pi) + 0.5) * ANGLES).astype(int) % ANGLES
        cell, reach = line * ANGLES + column, reach[kept]
        order = np.lexsort((-reach, cell))
        first = order[np.r_[True, np.diff(cell[order]) > 0]] if len(order) else order
        known = np.zeros(self.shape, bool).reshape(-1)
        known[cell[first]] = True
        height, width = texture.shape[:2]
        places = spread(part.places)[kept][first]
        column = (places[:, 0] * width).astype(int).clip(0, width - 1)
        row = (places[:, 1] * height).astype(int).clip(0, height - 1)
        found = {"known": known.reshape(self.shape)}
        for name, values in (
            ("reach", reach[first]),
            ("colour", texture[row, column].astype(np.float32)),
            ("normal", spread(part.normals)[kept][first]),
        ):
            full = np.zeros((known.size, *values.shape[1:]), np.float32)
            full[cell[first]] = values
            found[name] = full.reshape(*self.shape, *values.shape[1:])
        return found

    def at(self, field, angle, rows):
        """The field's values at these angles and rows, between its cells."""
        from scipy.ndimage import map_coordinates

        line = (rows - self.low) / STEP - 0.5
        column = (angle / (2 * np.pi) + 0.5) * ANGLES - 0.5
        padded = np.concatenate([field[:, -2:], field, field[:, :2]], 1)
        layers = padded.reshape(*padded.shape[:2], -1)
        values = [
            map_coordinates(layers[..., k], (line, column + 2), order=1, mode="nearest")
            for k in range(layers.shape[2])
        ]
        return np.stack(values, 1).reshape(len(angle), *field.shape[2:])


def _even(field, known, sigma):
    """Blurred over the known cells, which also fills the others from their neighbours."""
    from scipy.ndimage import gaussian_filter

    layers = field.reshape(*field.shape[:2], -1)

    def blur(values, by):
        return gaussian_filter(values, by, mode=("nearest", "wrap"))

    weight = known.astype(np.float32)
    result, filled = np.zeros_like(layers), np.zeros(known.shape, np.float32)
    for by in (sigma, 4 * sigma + 1, 12 * sigma + 4):  # Wider where nothing is near.
        near = blur(weight, by)
        take = (filled == 0) & (near > 0.02)
        for k in range(layers.shape[2]):
            result[..., k][take] = (blur(layers[..., k] * weight, by) / np.maximum(near, 1e-6))[
                take
            ]
        filled[take] = 1
    return result.reshape(field.shape), filled > 0


def take_on(top, trunk, rows, textures, axis, size):
    """``top`` changed towards ``trunk`` above the cut: (its points, normals and texture), or
    None when there is nothing alike to meet. ``rows``: how far below the cut each point of
    (top, trunk) lies, in head sizes; ``textures``: their colours; ``axis``: (x, z)."""
    from ruinedfooocus.backends.comfy import uv_raster

    ring = Around(axis[0], axis[1], -BAND - 0.05, 0.12)
    mine = ring.outer(top, rows[0], textures[0], 0.75 * size)
    furthest = mine["reach"][mine["known"]].max(initial=0) * 1.3
    other = ring.outer(trunk, rows[1], textures[1], furthest)
    both = mine["known"] & other["known"]
    both &= np.abs(other["reach"] - mine["reach"]) < APART * mine["reach"]
    if both.mean() < 0.05:
        return None
    change = np.where(both, other["reach"] / np.maximum(mine["reach"], 1e-6) - 1, 0)
    change, near = _even(change, both, 2.0)
    # Against the hair around it, not one strand: a light one beside a dark one is still hair.
    hair, _ = _even(mine["colour"], mine["known"], 8.0)
    alike = both & (np.linalg.norm(other["colour"] - hair, axis=2) < OTHER)
    colour, _ = _even(other["colour"], alike, 0.4)
    normal, _ = _even(other["normal"], both, 1.0)
    trust, _ = _even(both.astype(np.float32), np.ones_like(both), 2.0)
    trust = np.clip(trust * 2, 0, 1) * near
    outermost, _ = _even(mine["reach"], mine["known"], 0.7)

    def weight(angle, row):
        down = np.clip(1 + row / BAND, 0, 1)
        side = np.clip((SIDE + SOFT - np.abs(np.degrees(angle))) / SOFT, 0, 1)
        share = down * down * (3 - 2 * down) * side * side * (3 - 2 * side)
        return share * ring.at(trust, angle, row)

    angle, reach = ring.place(top.points)
    moved = np.flatnonzero((rows[0] > -BAND) & (rows[0] < ring.high))
    angle, reach, row = angle[moved], reach[moved], rows[0][moved]
    share = weight(angle, row)
    points, normals = top.points.copy(), top.normals.copy()
    grown = 1 + share * ring.at(change, angle, row)
    middle = np.array(axis, np.float32)
    points[moved[:, None], [0, 2]] = (
        middle + (points[moved][:, [0, 2]] - middle) * grown[:, None]
    ).astype(np.float32)
    outside = np.clip((reach / np.maximum(ring.at(outermost, angle, row), 1e-6) - 0.8) / 0.1, 0, 1)
    turned = share * outside
    mixed = normals[moved] * (1 - turned[:, None]) + ring.at(normal, angle, row) * turned[:, None]
    normals[moved] = mixed / np.maximum(np.linalg.norm(mixed, axis=1, keepdims=True), 1e-6)

    texture = textures[0]
    if texture.shape[0] != texture.shape[1]:
        return points, normals, texture
    whole = np.zeros(len(top.points), np.float32)
    whole[moved] = turned
    faces = top.faces[(whole[top.faces] > 0).any(1)]
    if not len(faces):
        return points, normals, texture
    face, shares, covered = (
        values.numpy()
        for values in uv_raster.rasterize(faces, top.places, len(texture), device="cpu")
    )
    corners, shares = faces[face[covered]], shares[covered]
    where = (top.points[corners] * shares[..., None]).sum(1)  # Before they moved.
    row = (rows[0][corners] * shares).sum(1)
    share = (whole[corners] * shares).sum(1)[:, None]
    angle, _reach = ring.place(where)
    result = texture.copy()
    mixed = texture[covered] * (1 - share) + ring.at(colour, angle, row) * share
    result[covered] = np.clip(mixed, 0, 255).round().astype(np.uint8)
    return points, normals, past_edges(result, covered)


def past_edges(texture, covered):
    """A few pixels past each island as well: its edge is read when seen from afar."""
    import cv2

    known = covered.astype(np.float32)
    around = cv2.blur(known, (7, 7))
    spread = cv2.blur(texture.astype(np.float32) * known[..., None], (7, 7))
    beside = ~covered & (around > 0)
    texture[beside] = (spread[beside] / around[beside][:, None]).round().astype(np.uint8)
    return texture
