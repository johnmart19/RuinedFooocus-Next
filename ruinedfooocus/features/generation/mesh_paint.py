"""Paint a 3D model with the colours of the picture it was made from.

A 3D model guesses its colours: white hair comes out grey, gold brown, and small patterns
are lost. The picture is still there, so it is laid over the model's front view, projected
onto the texture, and what that shows about the guess corrects the sides and the back.
Pictures of the other sides, when there are any, are laid on in the same way.
"""

from pathlib import Path

import numpy as np

VIEW = 2048
MARGIN = 1.1  # The 3D templates crop the picture to its figure and a tenth around it.
BINS = 24  # Of the colour table, per channel.
SAMPLES = 400_000
USED = (0.35, 0.85)  # How much of the picture a spot must show: below not used, above fully.
LEAST_MATCH = 0.8  # Of the two outlines: the picture a model was made from gives 0.95 and more.
LEAST_SIDE = 0.86  # Another side is only laid on when it fits: there is always the guess.
# How far (in Lab) a picture may be from the model's own corrected colour. More is another
# thing: skin on what the model has as hair. The front holds the face and may differ more.
SAME_THING = {"front": 30}
SAME_SIDE = 7
LONELY = 800  # Pixels: a patch the picture agrees with must be larger to be laid on.
SAME_GRAZED = 4  # For every side, where it sees the surface at a flat angle.
SPREAD = 3_000_000  # Points on the whole surface: several for each pixel of a view.
LOOK = 768  # Size of the views in which the two are compared.
BESIDE = 2  # Pixels from an edge of the shape, in views of LOOK: the outlines differ by less.
TURNED = 0.25  # How far a surface may turn from the picture the model was made from: 75 degrees.
DETAIL = 900  # Pixels: a mark or a badge is not larger, in views of LOOK.
STEP = 0.02  # In depth, of the model's height: an edge between two parts of the model.
ROOM = 30  # Pixels from an edge where a difference does no harm: a pattern on the clothes.
SHIFT = 5  # Pixels a line or a stripe of the picture may lie beside the model's.
# Where the camera stands for each side, in degrees around the model. From its left it faces
# the picture's left edge, as in turnaround.VIEWS.
SIDES = {"front": 0, "left": 90, "back": 180, "right": 270}
STRIP = 1024  # Rows of the texture at once: 8K in one piece needs many GB.


def bounds(mask):
    """(left, top, right, bottom) of the figure in a mask."""
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if not len(rows):
        raise ValueError("No figure found in the picture.")
    return int(columns[0]), int(rows[0]), int(columns[-1] + 1), int(rows[-1] + 1)


def framed(picture, figure, size=VIEW, margin=MARGIN):
    """The picture as the 3D model saw it, a square around the figure: (colours with the
    figure's edge continued outwards, the figure's mask)."""
    import cv2

    left, top, right, bottom = bounds(figure)
    side = max(right - left, bottom - top) * margin
    scale = size / side
    place = np.array(
        [
            [scale, 0, size / 2 - (left + right) / 2 * scale],
            [0, scale, size / 2 - (top + bottom) / 2 * scale],
        ],
        dtype=np.float32,
    )
    colours = cv2.warpAffine(
        beyond_edge(picture, figure),
        place,
        (size, size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    inside = cv2.warpAffine(figure.astype(np.float32), place, (size, size))
    return colours, inside > 0.5


def _seen_from(points, angle, size, margin=MARGIN):
    """A camera in front of the model whose view it fills like the picture's figure does:
    (distance, x, y, the model's outline). The target is the middle of its depth."""
    from scipy import ndimage

    half = np.tan(np.radians(angle) / 2)
    low, high = points.min(0), points.max(0)
    x, y, z = (low + high) / 2
    distance = (high - low)[:2].max() / 2 / half + (high - low)[2] / 2
    for _ in range(12):
        width = 2 * half * (distance + z - points[:, 2])
        across, down = (points[:, 0] - x) / width, (points[:, 1] - y) / width
        spans = np.ptp(across), np.ptp(down)
        x += (across.max() + across.min()) / 2 * 2 * half * distance
        y += (down.max() + down.min()) / 2 * 2 * half * distance
        distance *= max(spans) * margin
    width = 2 * half * (distance + z - points[:, 2])
    column = ((points[:, 0] - x) / width + 0.5) * size
    row = (0.5 - (points[:, 1] - y) / width) * size
    outline = np.zeros((size, size), bool)
    outline[np.clip(row.astype(int), 0, size - 1), np.clip(column.astype(int), 0, size - 1)] = True
    return distance, x, y, ndimage.binary_closing(outline, iterations=1)


def find_camera(points, figure, size=384):
    """The camera the picture was seen with: the angle whose outline of the model covers the
    picture's figure best. {"position", "target", "fov", "match" (0 to 1)}"""
    import cv2

    wanted = cv2.resize(figure.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.5

    def match(angle):
        *_, outline = _seen_from(points, angle, size)
        return (outline & wanted).sum() / max(1, (outline | wanted).sum())

    angle = max(range(6, 75, 6), key=match)
    angle = max((angle + step for step in (-4, -2, 0, 2, 4)), key=match)
    distance, x, y, _outline = _seen_from(points, angle, size)
    z = (points[:, 2].min() + points[:, 2].max()) / 2
    return {
        "position": (float(x), float(y), float(z + distance)),
        "target": (float(x), float(y), float(z)),
        "fov": float(angle),
        "match": float(match(angle)),
    }


def camera_of(points, figure, side="front"):
    """``find_camera`` for the picture of any side."""
    turn = np.radians(SIDES[side])
    right = np.array([np.cos(turn), 0, -np.sin(turn)])
    towards = np.array([np.sin(turn), 0, np.cos(turn)])
    axes = np.stack([right, (0, 1, 0), towards])
    camera = find_camera(points @ axes.T, figure)
    for name in ("position", "target"):
        camera[name] = tuple(float(value) for value in np.array(camera[name]) @ axes)
    return camera


def points_of(source):
    """The corner points of a GLB's mesh, as its nodes place them."""
    from ruinedfooocus.core import mesh_export

    return np.concatenate([part.positions for part in mesh_export.read(source).primitives])


def beyond_edge(picture, figure, inset=3):
    """The picture with the figure's edge colours continued over the background."""
    from scipy import ndimage

    solid = ndimage.binary_erosion(figure, iterations=inset)
    if not solid.any():
        solid = figure
    nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return np.ascontiguousarray(picture[nearest[0], nearest[1]])


def colour_table(guessed, real):
    """What to add to each guessed colour, learnt from pairs (0 to 1): a (4, B, B, B) table,
    the last of them 1 where pairs were seen. A colour they lack takes the change of the
    colours near it. The middle change
    counts, not the mean: a few pixels of bright green eyes made black hair greenish."""
    index = np.clip((guessed * BINS).astype(int), 0, BINS - 1)
    flat = index[:, 0] * BINS * BINS + index[:, 1] * BINS + index[:, 2]
    count = np.bincount(flat, minlength=BINS**3)
    change = real - guessed
    used = np.flatnonzero(count > 8)
    middle = (np.cumsum(count) - count + count // 2)[used]
    middles = np.stack(
        [change[np.lexsort((change[:, c], flat)), c][middle] for c in range(3)], axis=1
    )
    weight = np.sqrt(count[used])
    centres = (np.stack(np.unravel_index(np.arange(BINS**3), (BINS,) * 3), 1) + 0.5) / BINS
    table = np.zeros((BINS**3, 4))
    table[used, 3] = 1
    for start in range(0, BINS**3, 2048):
        far = ((centres[start : start + 2048, None] - centres[used][None]) ** 2).sum(-1)
        # Near colours decide; where there are none, the nearest of all.
        reach = np.maximum(far.min(1, keepdims=True), 0.05**2)
        pull = weight * np.exp(-far / (2 * reach))
        table[start : start + 2048, :3] = pull @ middles / pull.sum(1, keepdims=True)
    # A colour seen often keeps its own change, whatever the colours beside it do.
    often = (count[used] / (count[used] + 100))[:, None]
    table[used, :3] += (middles - table[used, :3]) * often
    return table.T.reshape(4, BINS, BINS, BINS).astype(np.float32)


def marker(inside):
    """A picture to bake like the real one, that tells how much of it arrives: red and blue
    are full and green is empty in the figure. Around it are stripes, because a plain
    ground would count as background that a view left inside the figure."""
    stripes = np.where(np.arange(inside.shape[0]) // 8 % 2, 255, 0).astype(np.uint8)
    return np.where(inside[..., None], np.uint8([255, 0, 255]), stripes[:, None, None]).astype(
        np.uint8
    )


def _spread(positions, uvs, faces, count):
    """Points all over a surface, evenly by area: (positions, places in its texture). Seen
    through the corners alone a model has gaps, and what lies behind shows in them."""
    corners = positions[faces]
    area = np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    total = float(area.sum())
    if not total > 0:
        return positions, uvs
    pick = np.random.default_rng(0)
    chosen = pick.choice(len(faces), count, p=area / total)
    far, along = np.sqrt(pick.random(count)), pick.random(count)
    share = np.stack([1 - far, far * (1 - along), far * along], 1)[..., None].astype(np.float32)
    return (corners[chosen] * share).sum(1), (uvs[faces[chosen]] * share).sum(1)


def own_colours(source):
    """(points on the surface, the colour each has in the model's texture), or None without
    a texture."""
    from io import BytesIO

    from PIL import Image

    from ruinedfooocus.core import mesh_export

    read, points, colours = mesh_export.read(source), [], []
    for part in read.primitives:
        material = read.materials[part.material] if part.material is not None else None
        if part.uvs is None or material is None or material.base_image is None:
            return None
        with Image.open(BytesIO(read.images[material.base_image][0])) as image:
            texture = np.asarray(image.convert("RGB").reduce(max(1, image.width // 4096)))
        height, width = texture.shape[:2]
        faces = np.asarray(part.faces).reshape(-1, 3)
        places, uvs = _spread(part.positions, part.uvs, faces, SPREAD // len(read.primitives))
        column, row = (uvs * (width, height)).astype(int).T
        points.append(places)
        colours.append(texture[np.clip(row, 0, height - 1), np.clip(column, 0, width - 1)])
    return (np.concatenate(points), np.concatenate(colours)) if points else None


def scale_of(camera, size):
    """Pixels for one unit of the model at the distance of one, in a view of this size."""
    return size / 2 / np.tan(np.radians(camera["fov"]) / 2)


def _look(points, colours, camera, size=LOOK):
    """The model's own colours from a camera: (picture, where it shows the model, how many
    pixels it is from there to the next edge of a strand, an ear or the outline, how
    squarely the surface faces the camera, 0 to 1)."""
    import cv2

    eye, target = np.array(camera["position"]), np.array(camera["target"])
    ahead = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(ahead, (0, 1, 0))
    away = points - eye
    depth = away @ ahead
    scale = scale_of(camera, size) / depth
    column = np.clip(away @ right * scale + size / 2, 0, size - 1).astype(int)
    row = np.clip(size / 2 - away @ np.cross(right, ahead) * scale, 0, size - 1).astype(int)
    nearest = np.full((size, size), np.inf, np.float32)
    np.minimum.at(nearest, (row, column), depth)
    # Points behind the surface show through between the ones on it.
    nearest = cv2.erode(nearest, np.ones((5, 5)))
    front = depth <= nearest[row, column] + np.ptp(points, axis=0).max() * 0.01
    total, count = np.zeros((size, size, 3)), np.zeros((size, size))
    np.add.at(total, (row[front], column[front]), colours[front])
    np.add.at(count, (row[front], column[front]), 1)
    total, count = (cv2.GaussianBlur(a, (0, 0), 1.2) for a in (total, count))
    known = count > 0.03
    surface = np.where(np.isfinite(nearest), nearest, depth.max() * 2)
    step = cv2.morphologyEx(surface, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge = (step > np.ptp(points, axis=0).max() * STEP) | ~known
    room = cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 3)
    smooth = cv2.GaussianBlur(np.where(known, surface, surface[known].max()), (0, 0), 2)
    slope = np.hypot(*np.gradient(smooth)) / (np.median(depth) / scale_of(camera, size))
    facing = 1 / np.sqrt(1 + slope**2)
    return (total / np.maximum(count, 1e-6)[..., None]).astype(np.uint8), known, room, facing


def _painted_details(other, known, room):
    """Small differing spots in the middle of an agreeing, even surface: a mark on the
    forehead, a badge. The model did not guess them, but the picture is right about them.
    At an edge of the model such a spot is another part of it, such as an ear on hair."""
    import cv2

    count, spots, about, _middle = cv2.connectedComponentsWithStats(other & known, connectivity=8)
    agreed = known.astype(bool) & (other == 0)
    found = np.zeros(other.shape, bool)
    for number in range(1, count):
        left, top, width, height, area = about[number]
        if area > DETAIL:
            continue
        box = np.s_[max(0, top - 4) : top + height + 4, max(0, left - 4) : left + width + 4]
        spot = spots[box] == number
        ring = cv2.dilate(spot.astype(np.uint8), np.ones((7, 7))).astype(bool) & ~spot
        if agreed[box][ring].mean() > 0.9 and (room[box][spot] > 1.5).mean() > 0.8:
            found[box] |= spot
    return found


def agreeing(own, camera, picture, inside, limit, truth=False):
    """Where the picture shows the same thing as the model has there (0 to 1, as large as
    ``inside``). A drawn side fits the outline and still has the ear or a strand of hair a
    little elsewhere: laid on whole, it put skin on hair and tore the strands. On a wide
    surface the picture is right: there the model only guessed the pattern. Also returned:
    (the model's colours, the picture's there), to learn from. ``truth``: the picture the
    model was made from. What it shows is right on every surface that faces it, whatever the
    model guessed; only beside an edge of the shape it may show the part next to it."""
    import cv2

    size = (LOOK, LOOK)
    points, colours = own
    guess, known, room, facing = _look(points, colours, camera)
    drawn = cv2.resize(picture, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    known &= cv2.resize(inside.astype(np.uint8), size) > 0
    if known.sum() < 1000:
        return inside.astype(np.float32), None
    guess = guess.astype(np.float32) / 255
    table = colour_table(guess[known], drawn[known])
    index = np.clip((guess * BINS).astype(int), 0, BINS - 1)
    change = table[:3, index[..., 0], index[..., 1], index[..., 2]].transpose(1, 2, 0)

    def lab(colours):
        return cv2.cvtColor(cv2.GaussianBlur(colours, (0, 0), 1.5), cv2.COLOR_RGB2LAB)

    # Light and shade of the picture are welcome: brightness counts half.
    mine, theirs = (
        lab(colours) * np.float32([0.5, 1, 1]) for colours in (np.clip(guess + change, 0, 1), drawn)
    )
    apart = np.full(size, np.inf, np.float32)
    for down in range(-SHIFT, SHIFT + 1, SHIFT):
        for across in range(-SHIFT, SHIFT + 1, SHIFT):
            moved = np.roll(mine, (down, across), (0, 1))
            apart = np.minimum(apart, np.linalg.norm(moved - theirs, axis=-1))
    # Strict where the view only grazes the surface: there it often shows what lies behind,
    # as the front does with the ear on the outer side of a strand.
    square = np.clip((facing - 0.5) / 0.3, 0, 1)
    limit = SAME_GRAZED + (limit - SAME_GRAZED) * square
    limit *= 1 + 5 * np.clip(room / ROOM, 0, 1) ** 2
    other = cv2.dilate(((apart > limit) & known).astype(np.uint8), np.ones((5, 5)))
    other[_painted_details(other, known.astype(np.uint8), room)] = 0
    if truth:
        other[(room > BESIDE) & (facing > TURNED)] = 0
    # No lonely patches: a scrap of the picture on a plain side looks like a stain.
    narrow = 3 if truth else 7
    kept = cv2.morphologyEx(
        (1 - other) * known, cv2.MORPH_OPEN, np.ones((narrow, narrow), np.uint8)
    )
    _count, patch, about, _middle = cv2.connectedComponentsWithStats(kept, connectivity=4)
    large = (np.asarray(about)[:, cv2.CC_STAT_AREA] > (LONELY // 20 if truth else LONELY)).astype(
        np.uint8
    )
    kept = large[np.asarray(patch, np.int64)] * kept
    kept = np.where(known, kept, 1)
    same = cv2.GaussianBlur(kept.astype(np.float32), (0, 0), 1.5)
    whole = cv2.resize(same, inside.shape[::-1], interpolation=cv2.INTER_LINEAR) * inside
    return whole, (guess[known], drawn[known])


def pairs_picture(pairs):
    """Learnt pairs as a picture for the graph: the model's colours in its upper half, the
    pictures' below them."""
    chosen = np.random.default_rng(0).permutation(sum(len(guess) for guess, _real in pairs))
    chosen = chosen[: len(chosen) // 1024 * 1024][: SAMPLES // 1024 * 1024]
    halves = [np.concatenate(side)[chosen] for side in zip(*pairs, strict=True)]
    return (np.concatenate(halves).reshape(-1, 1024, 3) * 255 + 0.5).astype(np.uint8)


def _device():
    """ComfyUI's graphics card, else the processor."""
    from ruinedfooocus.features.generation.mesh_tools_pipeline import gpu_device

    return gpu_device() or "cpu"


def arrived(texture, marked):
    """How much of the picture each spot of the texture shows (0 to 1), from the texture
    before and after its marker was baked onto it. Where the view only grazes the surface,
    the bake mixes in the old texture: comparing that with the picture itself would leave
    holes wherever the two happen to look alike."""
    import torch

    device = _device()
    full = torch.tensor([1.0, 0, 1], device=device)
    result = np.empty(texture.shape[:2], np.float32)
    for top in range(0, len(texture), STRIP):
        old, new = (
            torch.from_numpy(a[top : top + STRIP]).to(device).float() / 255
            for a in (texture, marked)
        )
        room = full - old
        share = ((new - old) * room).sum(-1) / (room * room).sum(-1).clamp_min(0.01)
        result[top : top + STRIP] = share.clamp(0, 1).cpu().numpy()
    return result


def _smooth(share):
    """The part of the picture to use: none where it only grazes the surface, all where it
    shows it well. Never blurred: in the texture, spots of quite another part of the model
    lie two pixels away, and dots appeared along every seam."""
    share = np.clip((share - USED[0]) / (USED[1] - USED[0]), 0, 1)
    return share * share * (3 - 2 * share)


def recoloured(texture, views, learnt=None):
    """The whole texture (H, W, 3, 8 bit): the pictures' colours wherever a view painted it,
    the corrected guess elsewhere. ``views``: (the texture with the picture baked onto it,
    how much of the picture arrived, how surely the view saw it) for each side, the front
    first. The last fades early beside every edge, where the picture may lie a little
    beside the shape, so it chooses what to learn from. ``learnt`` (``pairs_picture``) is
    better: all the views show, not only what was laid on, or black ears take the colour of
    the eyes."""
    import torch
    import torch.nn.functional as functional

    device = _device()

    def on(array, part, scale=1.0):
        return torch.from_numpy(np.ascontiguousarray(array[part])).to(device).float() / scale

    def own(painted, share, part):
        # What the bake mixed in of the old texture is taken out again.
        some = on(share, part)[..., None]
        old, new = on(texture, part, 255), on(painted, part, 255)
        return ((new - old * (1 - some)) / some.clamp_min(0.2)).clamp(0, 1)

    pick, pairs = np.random.default_rng(0), []
    if learnt is not None:
        pairs.append(np.split(learnt.reshape(-1, 3).astype(np.float32) / 255, 2))
    for painted, share, seen in views if learnt is None else ():
        sure = np.flatnonzero((seen.ravel() > 153) & (share.ravel() > 0.95))
        chosen = pick.choice(sure, min(SAMPLES // len(views), len(sure)), replace=False)
        spots = np.unravel_index(chosen, share.shape)
        pairs.append(
            (texture[spots].astype(np.float32) / 255, own(painted, share, spots).cpu().numpy())
        )
    if sum(len(guess) for guess, _real in pairs) < 1000:
        raise ValueError("The picture does not lie on the model's front.")
    table = torch.from_numpy(
        colour_table(*(np.concatenate(side) for side in zip(*pairs, strict=True)))
    ).to(device)[None]
    used = [_smooth(share) for _painted, share, _seen in views]
    result = np.empty_like(texture)
    for top in range(0, len(texture), STRIP):
        strip = np.s_[top : top + STRIP]
        part = on(texture, strip, 255)
        # grid_sample takes the last axis first; cell centres lie on the table's entries.
        at = (part.flip(-1) * BINS - 0.5) / (BINS - 1) * 2 - 1
        change, seen = (
            functional.grid_sample(
                values, at[None, None], align_corners=True, padding_mode="border"
            )[0, :, 0].permute(1, 2, 0)
            for values in (table[:, :3], torch.cat([table[:, :3] * table[:, 3:], table[:, 3:]], 1))
        )
        # Between two entries only what was seen counts: black hair lay between its own
        # and one filled in from other dark things.
        known = seen[..., 3:]
        change = torch.where(known > 0.02, seen[..., :3] / known.clamp_min(0.02), change)
        fixed = (part + change).clamp(0, 1)
        colours, weights = torch.zeros_like(fixed), torch.zeros_like(fixed[..., :1])
        most = torch.zeros_like(weights)
        for index, ((painted, share, _seen), use) in enumerate(zip(views, used, strict=True)):
            # Between two sides the one that looks straighter at the surface wins, and the
            # front, which holds the face, wins sooner.
            some = on(use, strip)[..., None]
            weight = (some * on(share, strip)[..., None]) ** 4 * (4 if index == 0 else 1)
            colours += own(painted, share, strip) * weight
            weights += weight
            most = torch.maximum(most, some)
        colours /= weights.clamp_min(1e-12)
        most = torch.where(weights > 1e-12, most, 0)
        done = (fixed + (colours - fixed) * most) * 255 + 0.5
        result[strip] = done.to(torch.uint8).cpu().numpy()
    return result


def _camera(prompt, camera, name):
    (px, py, pz), (tx, ty, tz) = camera["position"], camera["target"]
    prompt[name] = {
        "class_type": "CreateCameraInfo",
        "inputs": {
            "mode": "look_at",
            "mode.position_x": px,
            "mode.position_y": py,
            "mode.position_z": pz,
            "target_x": tx,
            "target_y": ty,
            "target_z": tz,
            "roll": 0.0,
            "fov": camera["fov"],
            "zoom": 1.0,
            "camera_type": "perspective",
        },
    }
    return [name, 0]


def paint_graph(model_file, views, size=0, learnt=None):
    """Bakes every side's picture and its marker onto the texture and saves what
    ``recoloured`` makes of them. ``views``: (camera, picture file, marker file, mask
    file). ``size`` of the texture, 0 for its own. ``learnt``: the file of the pairs."""
    from ruinedfooocus.features.generation import mesh_face

    prompt = {}
    mesh = mesh_face._mesh(prompt, model_file)
    prompt["paint:old"] = {"class_type": "MeshTextureToImage", "inputs": {"mesh": mesh}}
    painted = {"texture": ["paint:old", 0]}
    if learnt:
        prompt["paint:learnt"] = {"class_type": "LoadImage", "inputs": {"image": learnt}}
        painted["learnt"] = ["paint:learnt", 0]
    for index, (camera, *files) in enumerate(views):
        name = f"paint:{index}"
        seen_by = _camera(prompt, camera, f"{name}:camera")
        for kind, file in zip(("picture", "marker", "mask_file"), files, strict=True):
            prompt[f"{name}:{kind}"] = {"class_type": "LoadImage", "inputs": {"image": file}}
        prompt[f"{name}:mask"] = {
            "class_type": "ImageToMask",
            "inputs": {"image": [f"{name}:mask_file", 0], "channel": "red"},
        }
        for kind in ("picture", "marker"):
            prompt[f"{name}:bake_{kind}"] = {
                "class_type": "BakeTextureFromViews",
                "inputs": {
                    "mesh": mesh,
                    "images": [f"{name}:{kind}", 0],
                    "camera_info": seen_by,
                    "resolution": size,
                    "blend_exponent": 1.0,
                    "fill_unseen": False,
                    "mask": [f"{name}:mask", 0],
                },
            }
            painted[f"{kind}_{index}"] = [f"{name}:bake_{kind}", 0]
        painted[f"seen_{index}"] = [f"{name}:bake_picture", 1]
    prompt["paint:all"] = {"class_type": "RFPaintedTexture", "inputs": painted}
    prompt["paint:save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["paint:all", 0], "filename_prefix": "rf-paint"},
    }
    return prompt, ["paint:save"]


def figure_of(picture):
    """The mask of the picture's figure: its transparency, or what is not background."""
    from ruinedfooocus.features.image_processing import turnaround

    if "A" in picture.getbands():
        alpha = np.asarray(picture.getchannel("A"))
        if alpha.min() < 128:
            return alpha > 127
    return turnaround.figure_mask(picture.convert("RGB"))


LESS = 4096  # The texture on a card that cannot bake its own size: 8K takes about 12 GB.


def _baked(bake):
    """The files of the bake. Without enough graphics memory once more after the models are
    freed, then with a smaller texture."""
    from ruinedfooocus.backends.comfy import workflow_runner
    from ruinedfooocus.features.generation.mesh_tools_pipeline import out_of_memory

    for size in (0, 0, LESS):
        try:
            return bake(size)
        except Exception as error:
            if not out_of_memory(error) or size:
                raise
            print("[3D] Too little graphics memory to paint: freeing it, then again", flush=True)
            workflow_runner.release()


def run(source, picture, run_graph, figure=None, sides=None):
    """The GLB ``source`` with the colours of the picture (an image or its path) it was
    made from; ``figure`` is the mask of its figure. ``sides``: pictures of the other sides
    by name, cut out. ``run_graph(prompt, outputs)`` returns the files a graph wrote."""
    import uuid

    import folder_paths
    from PIL import Image

    from ruinedfooocus.features.generation import comfy_templates, mesh_face

    if not picture:
        raise ValueError("Choose the picture the model was made from.")
    if not isinstance(picture, Image.Image):
        picture = Image.open(picture)
    if figure is None:
        figure = figure_of(picture)
    if not mesh_face.has_texture(source):
        raise ValueError("This tool needs a GLB with one colour texture, as RF's 3D models have.")
    points, own = points_of(source), own_colours(source)
    views, pairs = [], []
    for side, image in {"front": picture, **(sides or {})}.items():
        shape = figure if side == "front" else figure_of(image)
        colours, inside = framed(np.asarray(image.convert("RGB")), shape)
        camera = camera_of(points, inside, side)
        if side == "front" and camera["match"] < LEAST_MATCH:
            raise ValueError(
                "The picture does not show this model from the front, so its colours cannot be "
                "laid on it. Choose the picture the model was made from."
            )
        print(f"[3D] The picture from the {side} fits by {camera['match']:.0%}", flush=True)
        if side == "front" or camera["match"] >= LEAST_SIDE:
            limit = SAME_THING.get(side, SAME_SIDE)
            same, pair = (
                agreeing(own, camera, colours, inside, limit, truth=side == "front")
                if own
                else (inside, None)
            )
            pairs += [pair] if pair else []
            views.append((camera, colours, inside, same))
    folder = Path(folder_paths.get_input_directory())
    folder.mkdir(parents=True, exist_ok=True)
    written, staged_views = [], []
    try:
        for camera, colours, inside, same in views:
            files = []
            for pixels in (colours, marker(inside), (same * 255).astype(np.uint8)):
                files.append(folder / f"rf-paint-{uuid.uuid4().hex}.png")
                written.append(files[-1])
                Image.fromarray(pixels).save(files[-1])
            staged_views.append((camera, *(file.name for file in files)))
        learnt = None
        if sum(len(guess) for guess, _real in pairs) > 10_000:
            written.append(folder / f"rf-paint-{uuid.uuid4().hex}.png")
            Image.fromarray(pairs_picture(pairs)).save(written[-1])
            learnt = written[-1].name
        with comfy_templates.staged_sources({"media_model_path": str(source)}) as staged:
            model_file = staged[comfy_templates.MEDIA_MODEL_KEY]
            texture = _baked(
                lambda size: run_graph(*paint_graph(model_file, staged_views, size, learnt))
            )
        texture = Path(texture[0])
        written.append(texture)
        target = texture.with_name(f"rf-paint-{uuid.uuid4().hex}.glb")
        mesh_face.with_texture(source, texture, target)
        return target
    finally:
        for path in written:
            Path(path).unlink(missing_ok=True)
