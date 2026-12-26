"""One picture with a character from several sides -> the sheet multi-view 3D models read.

Image models draw the same person from the front, a side and the back in one wide picture.
3D models want four equal cells: front, left, back, right, the figures at one scale.
"""

from dataclasses import dataclass

import numpy as np

CELL = 1024
FILLED = 1 / 1.1  # Of a cell: the margin multi-view 3D models were trained with.
VIEWS = ("front", "left", "back", "right")


@dataclass(frozen=True)
class Figure:
    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self):
        return self.right - self.left

    @property
    def height(self):
        return self.bottom - self.top


def figure_mask(image, tolerance=26):
    """Where a picture with a plain background is not background (its border's color)."""
    pixels = np.asarray(image.convert("RGB"), np.float32)
    border = np.concatenate([pixels[:6].reshape(-1, 3), pixels[:, :6].reshape(-1, 3)])
    # A soft gradient from top to bottom is still background: compare with each row's edges.
    edges = np.concatenate([pixels[:, :6], pixels[:, -6:]], axis=1)
    rows = np.median(edges, axis=1)[:, None]
    far = np.abs(pixels - rows).max(axis=2) > tolerance
    return far & (np.abs(pixels - np.median(border, axis=0)).max(axis=2) > tolerance / 2)


def _filter_figures(found):
    """Drop tiny fragments (detached hands, sleeves, shadows) that are too short or thin
    to be a full standing figure."""
    if not found:
        return []
    tallest = max(figure.height for figure in found)
    return [
        figure
        for figure in found
        if figure.height >= tallest * 0.78 and figure.width >= figure.height * 0.10
    ]


def find_figures(mask):
    """The standing figures in a mask, left to right: empty columns separate them. Only the
    upper part counts for that, where no shadow on the floor joins two of them."""
    from scipy import ndimage

    height, width = mask.shape
    # Fill white clothing inside dark outlines so white-on-white sleeves are not sliced.
    solid = ndimage.binary_fill_holes(ndimage.binary_dilation(mask, iterations=1))
    filled = solid[: round(height * 0.55)].sum(axis=0) > height * 0.01
    edges = np.flatnonzero(np.diff(np.concatenate([[0], filled.astype(np.int8), [0]])))
    found = []
    for left, right in edges.reshape(-1, 2):
        rows = np.flatnonzero(solid[:, left:right].sum(axis=1) > 1)
        if len(rows) and rows[-1] - rows[0] > height * 0.4 and right - left > width * 0.02:
            found.append(Figure(int(left), int(rows[0]), int(right), int(rows[-1] + 1)))
    return _whole(_filter_figures(found), solid)


def _whole(figures, solid):
    """The figures with what reaches out below: a long ponytail or a coat swings past the
    upper body, which alone told the figures apart. Never into a neighbour, and without the
    floor, where a shadow may join two of them."""
    from scipy import ndimage

    above = solid[: round(len(solid) * 0.9)]
    labels, _count = ndimage.label(above)
    boxes, whole = ndimage.find_objects(labels), []
    for index, figure in enumerate(figures):
        own = np.unique(labels[:, figure.left : figure.right])
        # A part that touches a neighbour as well belongs to neither alone.
        others = [figures[k] for k in (index - 1, index + 1) if 0 <= k < len(figures)]
        shared = {n for other in others for n in np.unique(labels[:, other.left : other.right])}
        reach = [boxes[n - 1][1] for n in own if n and n not in shared]
        whole.append(
            Figure(
                min([figure.left, *(columns.start for columns in reach)]),
                figure.top,
                max([figure.right, *(columns.stop for columns in reach)]),
                figure.bottom,
            )
        )
    return whole


def find_shapes(mask):
    """(figures, labels): the figures as connected shapes, for arms stretched out over a
    neighbour's column, where no empty column is left between them."""
    from scipy import ndimage

    height, width = mask.shape
    # Close the thin gaps a light line or highlight leaves inside a figure, and fill
    # white clothing interiors so outstretched arms stay connected to the torso.
    solid = ndimage.binary_fill_holes(ndimage.binary_dilation(mask, iterations=2))
    labels, _count = ndimage.label(solid)
    found, kept = [], np.zeros_like(labels)
    for index, box in enumerate(ndimage.find_objects(labels), 1):
        rows, columns = box
        if rows.stop - rows.start > height * 0.4 and columns.stop - columns.start > width * 0.02:
            found.append(Figure(columns.start, rows.start, columns.stop, rows.stop))
            kept[labels == index] = len(found)
    kept_set = set(_filter_figures(found))
    valid_indices = [i for i, f in enumerate(found) if f in kept_set]
    order = sorted(valid_indices, key=lambda i: found[i].left + found[i].right)
    ranks = np.zeros(len(found) + 1, labels.dtype)
    for rank, index in enumerate(order, 1):
        ranks[index + 1] = rank
    return [found[i] for i in order], ranks[kept]


def _alone(image, labels, own):
    """The picture with everything but one figure in the background's color."""
    from PIL import Image
    from scipy import ndimage

    pixels = np.asarray(image).copy()
    background = np.median(pixels[:6].reshape(-1, 3), axis=0)
    # A margin, and light parts inside the outline that the mask took for background.
    outline = ndimage.binary_dilation(labels == own, iterations=max(image.height // 90, 4))
    outline = ndimage.binary_fill_holes(outline) & ((labels == 0) | (labels == own))
    pixels[~outline] = background
    return Image.fromarray(pixels)


def faces_left(mask, figure):
    """Whether a figure seen from the side looks to the picture's left: shoes point ahead
    of the ankles."""
    part = mask[figure.top : figure.bottom, figure.left : figure.right]
    height = len(part)
    columns = np.arange(part.shape[1])

    def middle(first, last):
        weights = part[int(height * first) : int(height * last)].sum(axis=0)
        return float((columns * weights).sum() / max(weights.sum(), 1))

    return middle(0.965, 1.0) < middle(0.86, 0.92)


def _head(image, figure):
    """The upper seventh of a figure, small, to compare faces with hair."""
    box = (figure.left, figure.top, figure.right, figure.top + max(figure.height // 7, 1))
    return np.asarray(image.crop(box).resize((24, 24)), np.float32)


def _shows_face(image, figure):
    """Whether the face finder sees a face on the figure; None when it cannot run."""
    from ruinedfooocus.features.image_processing.face_finder import find_faces

    part = image.crop((figure.left, figure.top, figure.right, figure.top + figure.height // 3))
    try:
        return bool(find_faces(part))
    except Exception:  # Offline before its first download, or no onnxruntime.
        return None


def split_views(image, shows_face=_shows_face):
    """{"front", "left", "back", "right"}: pictures of one character with its background.

    The first figure is the front. Of the others the narrowest is the side, whatever the
    order. The back is as wide as the front but shows hair instead of a face, which tells
    it from a front that was drawn twice. A second side that looks the other way is the other
    side; without one, the side seen is mirrored."""
    from PIL import ImageOps

    image = image.convert("RGB")
    mask = figure_mask(image)
    figures, labels = find_figures(mask), None
    shapes, shape_labels = find_shapes(mask)
    if len(figures) < 3 or len(shapes) < len(figures):
        # Connected shapes win when column slicing either merged overlapping arms or
        # chopped a single character (e.g. white T-pose sleeves) into fragments.
        figures, labels = shapes, shape_labels
    if len(figures) < 3:
        raise ValueError(
            f"Found {len(figures)} figure(s). The picture needs the character from the front, "
            "a side and the back, next to each other on a plain background."
        )
    front, *others = figures

    def slim(figure):
        """How wide its upper body is: hair or a coat may swing out below."""
        part = mask[figure.top : figure.top + round(figure.height * 0.55)]
        filled = np.flatnonzero(part[:, figure.left : figure.right].sum(axis=0) > 0.01 * len(part))
        return int(np.ptp(filled)) + 1 if len(filled) else figure.width

    side = min(others, key=slim)
    if slim(side) > 0.85 * slim(front):
        raise ValueError(
            "The character is seen from the same side every time. Ask for the front, the side "
            "in profile and the back, or try another seed."
        )
    wide = [f for f in others if slim(f) >= 0.7 * max(map(slim, others)) and f is not side]
    behind = [figure for figure in wide if shows_face(image, figure) is False]
    face = _head(image, front)
    back = max(behind or wide, key=lambda figure: float(np.abs(_head(image, figure) - face).mean()))

    def view(figure):
        # A little air, but nothing of the neighbours: shoes reach past the shoulders.
        index = figures.index(figure)
        air = round(figure.height * 0.06)
        if labels is not None:
            alone = _alone(image, labels, index + 1)
            box = (figure.left - air, figure.top, figure.right + air, figure.bottom)
            return alone.crop((max(box[0], 0), max(box[1], 0), min(box[2], image.width), box[3]))
        before = figures[index - 1].right if index else 0
        after = figures[index + 1].left if index + 1 < len(figures) else image.width
        return image.crop(
            (
                max(figure.left - min(air, (figure.left - before) // 2), 0),
                max(figure.top - air // 2, 0),
                min(figure.right + min(air, (after - figure.right) // 2), image.width),
                min(figure.bottom + air // 2, image.height),
            )
        )

    def looks(figure):
        own = mask if labels is None else labels == figures.index(figure) + 1
        return "left" if faces_left(own, figure) else "right"

    seen = looks(side)
    other = "right" if seen == "left" else "left"
    # As narrow as the side and facing the other way: a sheet with both sides.
    second = [
        figure
        for figure in others
        if figure is not side
        and figure is not back
        and slim(figure) <= min(1.3 * slim(side), 0.85 * slim(front))
        and looks(figure) == other
    ]
    return {
        "front": view(front),
        seen: view(side),
        "back": view(back),
        other: view(second[0]) if second else ImageOps.mirror(view(side)),
    }


def front_and_back(image, shows_face=_shows_face):
    """{"front", "back"} of a picture with one character from the front and from behind,
    None for any other. Two people both show their faces."""
    image = image.convert("RGB")
    figures, labels = find_shapes(figure_mask(image))
    if len(figures) != 2:
        return None
    front, back = figures
    alike = 0.8 < front.width / back.width < 1.25 and 0.85 < front.height / back.height < 1.18
    if not alike or not shows_face(image, front) or shows_face(image, back) is not False:
        return None

    def view(index, figure):
        air = round(figure.height * 0.06)
        box = (figure.left - air, figure.top - air, figure.right + air, figure.bottom + air)
        alone = _alone(image, labels, index)
        return alone.crop((max(box[0], 0), max(box[1], 0), *np.minimum(box[2:], image.size)))

    return {"front": view(1, front), "back": view(2, back)}


def compose_sheet(views, cell=CELL):
    """The four views in equal square cells, figures of one height with their feet on one
    line, each on its own background color for the background remover."""
    from PIL import Image

    tall = round(cell * FILLED)
    # One height for every side: arms stretched out are wider than the figure is tall.
    tall = round(tall * min(1.0, *(view.height / view.width for view in views.values())))
    sheet = Image.new("RGB", (cell * len(VIEWS), cell))
    for index, name in enumerate(VIEWS):
        view = views[name]
        factor = tall / view.height
        size = (max(1, round(view.width * factor)), max(1, round(view.height * factor)))
        part = view.resize(size, Image.Resampling.LANCZOS)
        edge = np.asarray(part)[:4].reshape(-1, 3)
        color = tuple(int(value) for value in np.median(edge, axis=0))
        sheet.paste(color, (cell * index, 0, cell * (index + 1), cell))
        left = cell * index + (cell - size[0]) // 2
        sheet.paste(part, (left, (cell + tall) // 2 - size[1]))
    return sheet
