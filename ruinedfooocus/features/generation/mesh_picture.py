"""What a 3D model needs around its generation: a picture it can read, and its colours back.

A 3D model takes every line of a drawing for shape: ink outlines became a ridge along the
nose and wrinkles in the face. So a drawing is first turned into a picture of a figurine, the
same character in the same pose without lines, with the drawing's own colours. Afterwards the
picture is laid onto the finished model (``mesh_paint``).
"""

from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path

import numpy as np

from ruinedfooocus.features.generation import mesh_head

PREPARE = "rf.mesh_prepare"
DRAWS = "rf.mesh_edit_model"
AUTOMATIC = "Automatic"
SIDES = "rf.mesh_sides"
COLOURS = "rf.mesh_colours"
OPTIONS = (
    {
        "name": mesh_head.HEAD,
        "label": "Model the head separately",
        "kind": "BOOLEAN",
        "default": True,
        "choices": [],
        "info": (
            "A character's head is made as a model of its own and joined to the body: in a full "
            "figure the face is too small to get eyes and a mouth. Takes about twice as long."
        ),
        "advanced": False,
    },
    {
        "name": PREPARE,
        "label": "Prepare drawings",
        "kind": "BOOLEAN",
        "default": True,
        "choices": [],
        "info": (
            "A drawing with outlines first becomes a picture of a figurine, in the same pose "
            "and colours: a 3D model takes the lines for wrinkles. Needs a model that "
            "edits pictures and about a minute. Photos and renders are used as they are."
        ),
        "advanced": False,
    },
    {
        "name": DRAWS,
        "label": "Model that redraws",
        "kind": "COMBO",
        "default": AUTOMATIC,
        "choices": [AUTOMATIC],  # The installed ones are added when the page asks.
        "info": (
            "Turns a drawing into a figurine and draws the other sides. Automatic takes one "
            "that keeps the character best. A smaller one needs less graphics memory."
        ),
        "advanced": False,
    },
    {
        "name": SIDES,
        "label": "Draw the other sides first",
        "kind": "BOOLEAN",
        # One picture gives a cleaner shape than one with sides that only nearly match it:
        # as close to the real model as four real views, with whole arms and clothes.
        "default": False,
        "choices": [],
        "info": (
            "For a character: an edit model draws the back and the side to match your picture, "
            "and the multi-view model builds from all of them. Otherwise the 3D model guesses "
            "what the picture does not show. Needs Pixal3D multi-view and about a minute."
        ),
        "advanced": False,
    },
    {
        "name": COLOURS,
        "label": "Match the picture's colours",
        "kind": "BOOLEAN",
        "default": True,
        "choices": [],
        "info": (
            "Paints the finished model with the picture's own colours: the front exactly, "
            "the sides and back to match. About a minute."
        ),
        "advanced": False,
    },
)
# Edit models that keep the character, best first. Automatic takes no other: Mage-Flow changed
# its colours and jewellery. By hand any model that edits by words can be chosen.
EDITORS = ("Flux2", "QwenImage")
_CHOSEN = ContextVar("rf_mesh_edit_model", default=AUTOMATIC)
PROMPT = (
    "Turn this drawing into a high-quality 3D render of the same character as an anime PVC "
    "figurine. Keep the same face, eyes, hairstyle, clothes, accessories, colours, pose, "
    "proportions and framing. Keep the exact outline of the face, cheeks and chin, the exact "
    "shape, size and place of the eyes, eyelids and brows, and every strand of hair: do not "
    "make the face rounder, younger or cuter. Smooth clean surfaces with soft shading and real depth, no black "
    "outlines, no ink lines, no drawn wrinkles. Full figure, plain light grey background, soft "
    "even studio light."
)
GROUND = 200  # The even light grey behind a prepared figure.
TEMPLATE = "3d_pixal3d_trellis2_image_to_model"
# An edit model drew a face on the back of the head when nobody said where it looks from.
SEEN_FROM = {
    "front": "",
    "left": " The character is seen exactly from the side, in profile. Keep that view.",
    "back": " The character is seen from behind. Keep that view: no face is visible.",
}
VIEWS = "_rf_prepared_views"  # The sides of a turnaround, prepared one by one.
MULTI_VIEW = "3d_pixal3d_multi_views"
SAME = (
    " Same standing pose, clothes, hairstyle, accessories, colours, proportions and lighting. "
    "Full figure from head to feet, camera at chest height, plain light grey background."
)
OTHER_SIDES = {
    "back": "Rotate the camera 180 degrees around this figurine: show the same character exactly "
    "from behind. Only the back of the head and the hair are visible, no face." + SAME,
    "left": "Rotate the camera 90 degrees around this figurine: show the same character exactly "
    "from the side, in full profile, the face and the shoes point to the left edge of the "
    "picture. The first picture shows it from the front, the second from behind." + SAME,
}
# The left side in a mirror, made into the right one: drawn from nothing, the two had other
# outlines, and the model built from them was smeared.
OTHER_SIDE = (
    "The first picture shows this figurine in profile, facing right. Keep its pose, outline, "
    "size and position exactly. Only correct the colours and the details of the clothes: this is "
    "the other side of the character, the one at the left edge of the second picture. Take the "
    "sleeve, the glove and the front of the clothes of that side from the second picture. Plain "
    "light grey background."
)
PIXELS, LONGEST = 1_600_000, 2048
# Share of the light edge with a dark contour: ink drawings from 0.93, renders to 0.73,
# painted pictures to 0.8 (measured on 11 pictures and 37 renders).
INK = 0.85
# For a model that takes the picture for paint: a drawing with 0.72 gave black edges and a flat
# head, renders have 0.18 to 0.39.
INK_AS_PAINT = 0.55
LINE_SIZES = (1024, 640, 400)  # Longest side: a close-up has thicker lines.


def ink_lines(image):
    """Where a picture has thin dark lines, as a mask with 1024 pixels on its longest side."""
    import cv2

    scale = 1024 / max(image.size)
    small = image.convert("RGB").resize([max(1, round(side * scale)) for side in image.size])
    light = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB)[..., 0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel).astype(int) - light > 35


def ink_share(image, figure):
    """How much of the figure's light edge has a dark contour (0 to 1). Lines inside say
    little: straps and seams of a render count as many as the ink of a drawing."""
    import cv2

    from ruinedfooocus.features.generation.mesh_paint import bounds

    # Only within the picture: where its border cuts the figure off, there is no contour.
    left, top, right, bottom = bounds(figure)
    space = round(max(right - left, bottom - top) * 0.1)
    box = (
        max(0, left - space),
        max(0, top - space),
        min(image.width, right + space),
        min(image.height, bottom + space),
    )
    picture, inside = image.convert("RGB").crop(box), figure[box[1] : box[3], box[0] : box[2]]
    return max(_contour(cv2, picture, inside, longest) for longest in LINE_SIZES)


def _contour(cv2, picture, inside, longest):
    """The share at one size: a line has to be thinner than the rim that is looked at."""
    scale = longest / max(picture.size)
    size = [max(1, round(side * scale)) for side in picture.size]
    light = cv2.cvtColor(np.asarray(picture.resize(size)), cv2.COLOR_RGB2LAB)[..., 0]
    depth = cv2.distanceTransform(
        cv2.resize(inside.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST), cv2.DIST_L2, 5
    )
    near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    rim = np.where((depth > 0) & (depth <= 4.5), light, 255).astype(np.uint8)
    darkest = cv2.erode(rim, near).astype(float)
    # The figure's own brightness, just inside the contour.
    skin = ((depth > 5) & (depth <= 10)).astype(np.float32)
    level = cv2.blur(skin * light, (13, 13)) / np.maximum(cv2.blur(skin, (13, 13)), 1e-3)
    edge = (depth > 0) & (depth <= 1.5) & (level > 90)  # On dark clothes ink does not show.
    return float((level - darkest > 45)[edge].mean()) if edge.sum() > 60 else 0.0


def cropped(image, figure, margin=0.1):
    """The figure with a little of its background: the larger it is, the finer its face."""
    from PIL import Image

    from ruinedfooocus.features.generation.mesh_paint import bounds

    left, top, right, bottom = bounds(figure)
    space = round(max(right - left, bottom - top) * margin)
    box = (left - space, top - space, right + space, bottom + space)
    edge = np.asarray(image.convert("RGB"))
    ground = np.median(np.concatenate([edge[:4].reshape(-1, 3), edge[-4:].reshape(-1, 3)]), axis=0)
    canvas = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), tuple(int(c) for c in ground))
    canvas.paste(image.convert("RGB"), (-box[0], -box[1]))
    mask = Image.new("L", canvas.size)
    mask.paste(Image.fromarray(figure.astype(np.uint8) * 255), (-box[0], -box[1]))
    scale = min((PIXELS / (canvas.width * canvas.height)) ** 0.5, LONGEST / max(canvas.size))
    size = [max(16, round(side * scale / 16) * 16) for side in canvas.size]
    return (
        canvas.resize(size, Image.Resampling.LANCZOS),
        np.asarray(mask.resize(size, Image.Resampling.BILINEAR)) > 127,
    )


def _guided(guide, values, radius, softness):
    """``values`` smoothed along the edges of the picture ``guide`` (He's guided filter)."""
    from scipy import ndimage

    def mean(array):
        size = (2 * radius + 1, 2 * radius + 1) + (1,) * (array.ndim - 2)
        return ndimage.uniform_filter(array, size, mode="nearest")

    middle, value = mean(guide), mean(values)
    spread = mean(guide[..., :, None] * guide[..., None, :])
    spread -= middle[..., :, None] * middle[..., None, :]
    shared = mean(guide[..., :, None] * values[..., None, :])
    shared -= middle[..., :, None] * value[..., None, :]
    slope = np.linalg.solve(spread + softness * np.eye(3, dtype=guide.dtype), shared)
    rest = value - np.einsum("hwi,hwij->hwj", middle, slope)
    return np.einsum("hwi,hwij->hwj", guide, mean(slope)) + mean(rest)


def _lines(image):
    """Where edges are, soft enough for two pictures of one figure to meet."""
    import cv2

    grey = cv2.GaussianBlur(np.asarray(image.convert("L"), np.float32) / 255, (0, 0), 1.5)
    edges = np.hypot(cv2.Sobel(grey, cv2.CV_32F, 1, 0), cv2.Sobel(grey, cv2.CV_32F, 0, 1))
    return cv2.GaussianBlur(edges, (0, 0), 2)


def aligned(render, drawing):
    """``render`` moved, sized and turned onto the drawing: an edit model redraws a figure a
    few pixels off, and the drawing's colours then lay beside its edges."""
    import cv2
    from PIL import Image

    scale = 640 / max(drawing.size)
    small = [max(1, round(side * scale)) for side in drawing.size]
    wanted, own = _lines(drawing.resize(small)), _lines(render.resize(small))
    fit = np.eye(2, 3, dtype=np.float32)
    try:
        _match, fit = cv2.findTransformECC(
            wanted,
            own,
            fit,
            cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6),
        )
    except cv2.error:  # Nothing to hold on to.
        return render
    if np.abs(fit[:, :2] - np.eye(2)).max() > 0.08 or np.abs(fit[:, 2]).max() > 0.08 * 640:
        return render  # Another pose, not a few pixels.
    fit[:, 2] /= scale
    moved = cv2.warpAffine(
        np.asarray(render.convert("RGB")),
        fit,
        drawing.size,
        flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return Image.fromarray(moved)


def _marks(wanted, own, figure):
    """How much of the drawing's own pixel to keep (0 to 1): small, strongly coloured marks,
    such as a painted forehead. They are no ink lines, and an edit model leaves them out."""
    import cv2
    from scipy import ndimage

    around = [
        cv2.medianBlur((wanted[..., channel] + 128).clip(0, 255).astype(np.uint8), 25) - 128.0
        for channel in (1, 2)
    ]
    stands_out = np.hypot(wanted[..., 1] - around[0], wanted[..., 2] - around[1])
    missing = np.hypot(wanted[..., 1] - own[..., 1], wanted[..., 2] - own[..., 2])
    strong = np.hypot(wanted[..., 1], wanted[..., 2])
    found = (stands_out > 25) & (missing > 25) & (strong > 40) & figure
    found = ndimage.binary_opening(found)
    # To its own soft edge: the middle alone is a smaller mark.
    whole = (stands_out > 10) & (missing > 10) & (strong > 20) & figure
    found = ndimage.binary_propagation(found, mask=whole | found)
    groups, count = ndimage.label(ndimage.binary_dilation(found, iterations=2))
    groups = np.asarray(groups)
    if not count:
        return np.zeros(figure.shape, np.float32)
    large = np.flatnonzero(np.bincount(groups.ravel()) >= 40)
    found = np.isin(groups, large[large > 0])
    return cv2.GaussianBlur(found.astype(np.float32), (0, 0), 1)


def in_colours_of(drawing, render, figure):
    """``render`` with the drawing's colours, its own shading kept, on an even square
    ground (transparent, for who asks). Both show the same pose, pixel on pixel."""
    import cv2
    from scipy import ndimage

    from ruinedfooocus.features.generation.mesh_paint import beyond_edge

    def lab(image):
        colours = beyond_edge(np.asarray(image.convert("RGB")), figure, inset=4)
        return cv2.cvtColor(colours.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)

    def without_lines(values):
        # Each dark line takes the colour beside it.
        light = ndimage.percentile_filter(values[..., 0], 65, 9)
        rest = [ndimage.median_filter(values[..., channel], 9) for channel in (1, 2)]
        return np.stack([light, *rest], -1)

    drawing = drawing.resize(render.size)
    render = aligned(render, drawing)
    wanted, own = lab(drawing), lab(render)
    flat, plain = without_lines(wanted), without_lines(own)
    change = flat - plain
    change[..., 0] *= 0.75  # The drawing's flat light would take the shading away.
    result = own + _guided(own / 100, change, 14, 0.002)
    # Where the render has an edge in another place (a stocking that ends lower), there is
    # nothing to guide the colours: the drawing's own, with the render's shading.
    apart = np.linalg.norm(without_lines(result) - flat, axis=-1)
    core = ndimage.binary_opening((apart > 22) & figure, iterations=6)
    groups, _count = ndimage.label(core)
    # A whole part of the clothes only: small spots on wings and ears looked torn.
    large = np.bincount(groups.ravel()) >= 0.002 * figure.sum()
    large[0] = False
    near = ndimage.binary_dilation(large[groups], iterations=14)  # Its edge, not the next part.
    other = ndimage.binary_propagation(large[groups], mask=((apart > 10) & figure & near) | core)
    other = ndimage.binary_fill_holes(ndimage.binary_closing(other, iterations=4))
    other = cv2.GaussianBlur(other.astype(np.float32), (0, 0), 1.5)[..., None]
    result = result * (1 - other) + (flat + (own - plain) * 0.5) * other
    kept = _marks(wanted, result, figure)[..., None]
    result = cv2.cvtColor(result * (1 - kept) + wanted * kept, cv2.COLOR_LAB2RGB)
    # Anything else around the figure becomes floating blocks, and Pixal3D reads the
    # camera's angle from the picture's width: a narrow one gave a wrong angle.
    return _on_ground(result, figure)


def _on_ground(colours, figure):
    """A figure's colours (0 to 1) on the even square ground, transparent around it."""
    import cv2
    from PIL import Image

    soft = cv2.GaussianBlur(figure.astype(np.float32), (0, 0), 1)[..., None]
    result = colours.clip(0, 1) * soft + GROUND / 255 * (1 - soft)
    side = max(figure.shape)
    square = Image.new("RGBA", (side, side), (GROUND, GROUND, GROUND, 0))
    picture = Image.fromarray((result * 255 + 0.5).astype(np.uint8))
    picture.putalpha(Image.fromarray(figure.astype(np.uint8) * 255))
    square.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    return square


def as_drawn(drawing, figure):
    """The drawing itself, placed like its figurine: the paint for the finished model. The
    figurine gives the shape; painted on, its soft face and shiny hair were someone else's."""
    from ruinedfooocus.features.generation.mesh_paint import beyond_edge

    drawing, figure = cropped(drawing, figure)
    # The sky behind white hair shines through its rim: the colours from further inside.
    inset = max(4, round(max(figure.shape) / 250))
    colours = beyond_edge(np.asarray(drawing.convert("RGB")), figure, inset=inset)
    return _on_ground(colours.astype(np.float32) / 255, figure)


def editors():
    """[(model name, path, template, native class)] of the installed models that edit by words,
    those that keep a character first."""
    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.image_editing.edit_tasks import is_base
    import ruinedfooocus.app.state as shared

    found = []
    for name in shared.models.get_names("checkpoints"):
        path = shared.models.get_file("checkpoints", name)
        template = path and comfy_templates.instruction_edit_template_for(name)
        if template:
            found.append((name, path, template, comfy_templates.native_class(path)))

    def rank(row):
        return (EDITORS.index(row[3]) if row[3] in EDITORS else len(EDITORS), is_base(row[0]))

    return sorted(found, key=rank)


def editor():
    """(model name, path, template) of the model that prepares a drawing: the chosen one, else
    the best installed one that keeps the character. None without either."""
    from ruinedfooocus.features.generation.comfy_templates import companion_files

    installed, chosen = editors(), _CHOSEN.get()
    row = next((row for row in installed if row[0] == chosen), None)
    if row is None:
        fitting = [row for row in installed if row[3] in EDITORS]
        # One that lacks its text encoder cannot run: a complete one goes first.
        row = next((row for row in fitting if not companion_files(row[1])), None)
        row = row or next(iter(fitting), None)
    return row and row[:3]


def _staged(image):
    import folder_paths

    from ruinedfooocus.features.generation.comfy_templates import stage_image

    folder = Path(folder_paths.get_input_directory())
    folder.mkdir(parents=True, exist_ok=True)
    return stage_image(image, folder, "rf-3d")


def _picture(run_graph, prompt, outputs):
    from PIL import Image

    path = Path(run_graph(prompt, outputs)[0])
    try:
        with Image.open(path) as image:
            return image.convert("RGB")
    finally:
        path.unlink(missing_ok=True)


def figure_in(image, template, run_graph):
    """The figure's mask: transparency, else what the 3D template's own background removal
    keeps, so both see the same figure."""
    from ruinedfooocus.features.generation import comfy_templates, mesh_paint

    nodes = comfy_templates.workflow(template).prompt
    cut = next((n for n in nodes.values() if n["class_type"] == "RemoveBackground"), None)
    if ("A" in image.getbands() and image.getchannel("A").getextrema()[0] < 128) or cut is None:
        return mesh_paint.figure_of(image)
    loader = next(v[0] for v in cut["inputs"].values() if _loads_remover(nodes, v))
    staged = _staged(image.convert("RGB"))
    own = {
        name: ["picture", 0] if isinstance(value, list) and str(value[0]) != str(loader) else value
        for name, value in cut["inputs"].items()
    }
    prompt = {
        "picture": {"class_type": "LoadImage", "inputs": {"image": staged.name}},
        str(loader): nodes[str(loader)],
        "cut": {"class_type": "RemoveBackground", "inputs": own},
        "mask": {"class_type": "MaskToImage", "inputs": {"mask": ["cut", 0]}},
        "save": {
            "class_type": "SaveImage",
            "inputs": {"images": ["mask", 0], "filename_prefix": "rf-3d"},
        },
    }
    try:
        return np.asarray(_picture(run_graph, prompt, ["save"]).convert("L")) > 127
    finally:
        staged.unlink(missing_ok=True)


def figure_of_file(path, run_graph):
    """The figure in a picture file, cut out like for a new model; without the background
    remover installed, by its plain background."""
    from PIL import Image

    from ruinedfooocus.features.generation import mesh_paint

    with Image.open(path) as picture:
        picture.load()
    try:
        return figure_in(picture, TEMPLATE, run_graph)
    except Exception as error:
        print(f"[3D] The background remover did not run: {error}", flush=True)
        return mesh_paint.figure_of(picture)


def _loads_remover(nodes, value):
    source = nodes.get(str(value[0])) if isinstance(value, list) and value else None
    return bool(source) and source["class_type"] == "LoadBackgroundRemovalModel"


def _edited(pictures, words, run_graph):
    """What an edit model draws from these pictures, or None without one."""
    from ruinedfooocus.features.generation import comfy_templates

    found = editor()
    if found is None:
        return None
    _name, path, template = found
    staged = []
    try:
        for picture in pictures:
            staged.append(_staged(picture))
        prompt, outputs = comfy_templates.build(
            template,
            path,
            {
                "positive_prompt": words,
                "negative_prompt": "",
                "seed": 7,
                "performance_selection": "Model Defaults",
                "width": pictures[0].width,
                "height": pictures[0].height,
                "hires_enabled": False,
                comfy_templates.EDIT_KEY: [file.name for file in staged],
            },
        )
        return _picture(run_graph, prompt, outputs)
    finally:
        for file in staged:
            file.unlink(missing_ok=True)


def as_figurine(drawing, figure, run_graph, view="front", outline=None):
    """The drawing as a picture of a figurine in the drawing's colours, or None when no
    model that can do it is installed. With ``outline`` (picture -> its figure) it keeps its
    own even light: firelight or shadows of a drawing would be painted onto the model."""
    drawing, figure = cropped(drawing, figure)
    render = _edited([drawing], PROMPT + SEEN_FROM[view], run_graph)
    if render is None:
        return None
    if render.size != drawing.size:
        render = render.resize(drawing.size)
    if outline is not None:
        from ruinedfooocus.features.generation.mesh_paint import beyond_edge

        own = outline(render)  # Its edge is a few pixels off the drawing's.
        if np.sum(own & figure) < 0.8 * np.sum(own | figure):
            raise RuntimeError("the figurine has another outline than the drawing")
        return _on_ground(beyond_edge(np.asarray(render), own, inset=2) / 255, own)
    return in_colours_of(drawing, render, figure)


def multi_view_model():
    """(name, path) of the installed model that builds from every side, or None."""
    from ruinedfooocus.features.generation import comfy_templates
    import ruinedfooocus.app.state as shared

    for name in shared.models.get_names("checkpoints"):
        if "multiview" in name.lower().replace("_", "").replace("-", ""):
            path = shared.models.get_file("checkpoints", name)
            if path is not None and comfy_templates.template_for(name) == MULTI_VIEW:
                return name, path
    return None


def _colour_name(pixels):
    """A plain word for the colour most of these RGB pixels have."""
    import cv2

    row = np.asarray(pixels, np.float32).reshape(1, -1, 3) / 255
    light, a, b = np.median(cv2.cvtColor(row, cv2.COLOR_RGB2LAB)[0], axis=0)
    strength, hue = np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360
    if light < 28 and strength < 25:
        return "black"
    if strength < 14:
        return "white" if light > 70 else "grey" if light > 40 else "dark grey"
    if light > 50 and strength < 45 and 15 < hue < 80:
        return "skin-coloured"
    names = ((20, "pink"), (50, "red"), (75, "orange"), (105, "yellow"), (165, "green"))
    names += ((225, "teal"), (295, "blue"), (335, "purple"), (361, "pink"))
    return next(name for end, name in names if hue < end)


def hands(front, figure):
    """The colours at the figure's two ends in the front view, (left edge, right edge), when
    those are its hands: arms held away from the body. None otherwise."""
    from scipy import ndimage

    left, top, right, bottom = bounds_of(figure)
    wide, tall = right - left, bottom - top
    if wide < 0.4 * tall:
        return None
    inside = ndimage.binary_erosion(figure, iterations=max(1, tall // 400))  # Not its soft edge.
    colours, found = np.asarray(front.convert("RGB")), []
    # The fingers alone: a wide sleeve ends right beside them.
    for first, last in ((left, left + wide // 32), (right - wide // 32, right)):
        rows, columns = np.nonzero(inside[top:bottom, first:last])
        if not len(rows) or not 0.25 < np.median(rows) / tall < 0.75:
            return None
        found.append(_colour_name(colours[top + rows, first + columns]))
    return tuple(found)


def words_for(name, seen):
    """What a side must show, for the edit model: it painted both gloves in one colour and
    left patterns out where the first picture does not show them. ``seen``: see ``hands``."""
    if name == "right":
        words = OTHER_SIDE
    else:
        words = OTHER_SIDES[name] + (
            " Every part keeps the colour its outside has in the first picture; the inside of a coat "
            "stays inside. Add no pattern, picture or ornament that the first picture does not show; "
            "a collar with a pattern has it all around."
        )
    if seen is None or seen[0] == seen[1]:
        return words
    if name == "back":  # From behind the hands change places.
        return words + (
            f" The two sides of the character are different: the hand at the left edge of this "
            f"picture is {seen[1]}, the hand at the right edge is {seen[0]}."
        )
    near = seen[1] if name == "left" else seen[0]
    return words + f" The arm nearest to the camera has a {near} hand."


def is_lopsided(front, figure):
    """Whether the character's two sides differ: one black and one white glove, a coat on one
    shoulder. Then its left side in a mirror is a wrong right side."""
    import cv2
    from PIL import Image

    left, top, right, bottom = bounds_of(figure)
    box, size = (left, top, right, bottom), (96, 192)
    colours = np.asarray(front.convert("RGB").crop(box).resize(size), np.float32) / 255
    shape = Image.fromarray(figure[top:bottom, left:right].astype(np.uint8) * 255).resize(size)
    colours = cv2.cvtColor(cv2.GaussianBlur(colours, (0, 0), 2), cv2.COLOR_RGB2LAB)
    both = (np.asarray(shape) > 127) & (np.asarray(shape) > 127)[:, ::-1]
    apart = np.linalg.norm(colours - colours[:, ::-1], axis=-1)
    return bool(both.any()) and float((apart[both] > 25).mean()) > 0.15


def _shoes_left(figure):
    from ruinedfooocus.features.image_processing import turnaround

    return turnaround.faces_left(figure, turnaround.Figure(*bounds_of(figure)))


def bounds_of(figure):
    from ruinedfooocus.features.generation.mesh_paint import bounds

    return bounds(figure)


def _at_size_of(picture, figure, size, model):
    """A side on a ground of this size, its figure as tall and as low as ``model``'s."""
    from PIL import Image

    left, top, right, bottom = bounds_of(figure)
    first, high, last, low = bounds_of(model)
    scale = (low - high) / (bottom - top)
    place = (round((first + last) / 2 - (left + right) / 2 * scale), round(high - top * scale))
    whole = [max(1, round(side * scale)) for side in picture.size]
    ground = picture.convert("RGB").getpixel((0, 0))
    canvas, mask = Image.new("RGB", size, ground), Image.new("L", size)
    canvas.paste(picture.convert("RGB").resize(whole, Image.Resampling.LANCZOS), place)
    mask.paste(Image.fromarray(figure.astype(np.uint8) * 255).resize(whole), place)
    return canvas, np.asarray(mask) > 127


def other_sides(front, figure, run_graph, stage, back=None):
    """The four sides of the character in ``front`` for a multi-view model, and the side
    and back as painted onto the model: like ``prepared_views``, but the other sides are
    drawn. ``back``: its picture and figure when there is one. None when a drawn side does
    not show what it should: a wrong one makes a worse model than none."""
    from PIL import ImageOps

    close, shape = cropped(front.convert("RGB"), figure, 0.05)
    drawn, shapes = {"front": close}, {"front": shape}
    if back is not None:
        picture, outline = back
        drawn["back"], shapes["back"] = _at_size_of(picture, outline, close.size, shape)
    seen = hands(close, shape)
    for name in OTHER_SIDES:
        if name in drawn:
            continue
        stage("Drawing the other sides")
        side = _edited(list(drawn.values()), words_for(name, seen), run_graph)
        if side is None:
            return None
        side = side.resize(close.size)
        shapes[name] = figure_in(side, TEMPLATE, run_graph)
        drawn[name] = side
    problem = _wrong_sides(drawn, shapes)
    if problem:
        print(f"[3D] The drawn sides are not used: {problem}", flush=True)
        return None
    if not _shoes_left(shapes["left"]):
        drawn["left"], shapes["left"] = ImageOps.mirror(drawn["left"]), shapes["left"][:, ::-1]
    if is_lopsided(close, shape):
        stage("Drawing the other sides")
        side, outline = ImageOps.mirror(drawn["left"]), shapes["left"][:, ::-1]
        changed = _edited([side, drawn["front"]], words_for("right", seen), run_graph)
        changed = changed.resize(close.size)
        there = figure_in(changed, TEMPLATE, run_graph)
        if (there & outline).sum() / max(1, (there | outline).sum()) > 0.9:
            drawn["right"], shapes["right"] = changed, there
            print("[3D] The two sides differ: the right one is drawn from the left", flush=True)
    cut = {}
    for name, picture in drawn.items():
        cut[name] = _cut_out(picture, shapes[name])
    if "right" not in cut:
        cut["right"] = ImageOps.mirror(cut["left"])
    ready = {name: _close(picture) for name, picture in cut.items()}
    return ready, {name: cut[name] for name in ("left", "back", "right")}


def _wrong_sides(drawn, shapes):
    """What is wrong with the drawn sides, or None."""
    left, top, right, bottom = bounds_of(shapes["front"])
    wide, tall = right - left, bottom - top
    if faces_viewer(drawn["back"]):
        return "the back shows a face"
    for name in ("back", "left"):
        left, top, right, bottom = bounds_of(shapes[name])
        if not 0.85 < (bottom - top) / tall < 1.18:
            return f"the {name} has another height"
        across = (right - left) / wide
        if name == "back" and not 0.75 < across < 1.33:
            return "the back has another width"
        if name == "left" and across > 1.05 and wide > 0.3 * tall:
            return "the side is not seen in profile"

    # Seen from behind, the outline is the front's in a mirror.
    def outline(shape):
        from PIL import Image

        left, top, right, bottom = bounds_of(shape)
        part = Image.fromarray(shape[top:bottom, left:right].astype(np.uint8) * 255)
        return np.asarray(part.resize((128, 256))) > 127

    front, back = outline(shapes["front"]), outline(shapes["back"])[:, ::-1]
    if (front & back).sum() / max(1, (front | back).sum()) < 0.7:
        return "the back has another pose"
    return None


def _close(picture):
    """A prepared picture without the space around the figure, for a sheet of all sides."""
    from ruinedfooocus.features.generation.mesh_paint import bounds

    left, top, right, bottom = bounds(np.asarray(picture.getchannel("A")) > 127)
    air = round((bottom - top) * 0.03)
    return picture.convert("RGB").crop((left - air, top - air, right + air, bottom + air))


def prepared_views(source, template, run_graph, stage):
    """The sides of a turnaround drawing as figurine pictures: ({view: picture}, the front
    and the other sides as painted onto the model). None when it is no drawing or no model can prepare it."""
    from PIL import ImageOps

    from ruinedfooocus.features.image_processing import turnaround

    views = turnaround.split_views(source)
    figures = {name: figure_in(views[name], template, run_graph) for name in SEEN_FROM}
    lines = ink_share(views["front"], figures["front"])
    print(f"[3D] Ink contour: {lines:.2f} (a drawing: from {INK})", flush=True)
    if lines < INK or editor() is None:
        return None
    pictures = {}
    for name in SEEN_FROM:
        stage("Turning the drawing into a figurine")
        pictures[name] = as_figurine(views[name], figures[name], run_graph, name)
    ready = {name: _close(picture) for name, picture in pictures.items()}
    ready["right"] = ImageOps.mirror(ready["left"])
    sides = {name: pictures[name] for name in ("left", "back")}
    sides["right"] = ImageOps.mirror(sides["left"])
    return ready, pictures["front"], sides


def faces_viewer(picture):
    """Whether a character looks out of the picture: only then a leaning shape is a figure
    that should stand."""
    from ruinedfooocus.features.image_processing.face_finder import find_faces

    return bool(find_faces(picture.convert("RGB")))


def _cut_out(picture, figure):
    """The picture with everything but its figure transparent."""
    from PIL import Image

    cut = picture.convert("RGBA")
    cut.putalpha(Image.fromarray(figure.astype(np.uint8) * 255))
    return cut


def applies(template):
    """Whether this template makes a textured model from one picture (of one side or all)."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        detailed = comfy_templates._shape(template)["detailed"]
    except Exception:
        return False
    return detailed and len(comfy_templates.image_loaders(template)) == 1


def _may_switch(template, chosen):
    """Whether the multi-view workflow may run instead: for a picture given to Pixal3D, when
    no value of its own workflow was set by hand."""
    return template == TEMPLATE and all(name.startswith("rf.") for name in chosen)


def with_installed(found):
    """``found`` (a template's options) with the installed edit models to choose from."""
    from ruinedfooocus.features.models.selection import checkpoint_records

    for option in found:
        if option["name"] == DRAWS:
            names = [row[0] for row in editors()]
            option["choices"] = [AUTOMATIC, *names]
            option["choice_labels"] = {
                record["name"]: record["label"] for record in checkpoint_records(names)
            }
    return found


def options(many, own_paint=False):
    """The switches of a 3D template; ``many``: one that is made for several sides;
    ``own_paint``: one that takes the picture for paint itself, and can do the head alone."""
    left_out = (SIDES, COLOURS) if own_paint else (mesh_head.HEAD,)
    return tuple(
        {**option, "default": True} if many and option["kind"] == "BOOLEAN" else option
        for option in OPTIONS
        if option["name"] not in left_out
    )


def wanted(chosen, name, many=False):
    """The switch ``name`` as set, else its default."""
    shown = (*options(many), *options(many, True))
    default = next(option["default"] for option in shown if option["name"] == name)
    return bool(chosen.get(name, default))


def _with_head(picture, figure, gen_data, make, stage, separately):
    """The results of a model that takes the picture for paint; a character's head is made
    once more on its own and joined. Without that step the whole model stays."""
    import uuid

    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.backends.comfy import mesh_nodes
    from ruinedfooocus.features.image_processing.face_finder import find_faces

    def run(shape, frame, camera):
        gen_data[mesh_head.CAMERA] = camera
        try:
            return make(mesh_head.cut(picture, shape, frame))
        finally:
            gen_data.pop(mesh_head.CAMERA, None)

    body, name = mesh_head.frame_of(figure), uuid.uuid4().hex
    results = run(figure, body, {"keep": name})
    fov = mesh_nodes.KEPT_NUMBERS.pop(name, None)
    models = [one for one in results if str(getattr(one, "path", "")).lower().endswith(".glb")]
    if not separately or fov is None or len(models) != 1:
        return results
    made = []
    try:
        found = mesh_head.find_head(figure, find_faces(picture.convert("RGB")))
        if found is None:
            return results
        area, cut_at = found
        body = replace(body, fov=fov)
        head = mesh_head.head_frame(area, body)
        print("[3D] The head is made on its own", flush=True)
        stage("Making the head")
        made = [Path(one.path) for one in run(area, head, {"fov": head.fov})]
        stage("Joining head and body")
        whole = Path(models[0].path)
        joined = whole.with_name(f"{whole.stem}-whole.glb")
        rest = mesh_head.join(whole, made[0], body, head, area, cut_at, joined)
        print(f"[3D] Head joined, {rest * 100:.1f} % of the figure left over", flush=True)
        joined.replace(whole)
    except Exception as error:
        worker.check_interrupt(gen_data)  # Stop ends the job, not only this step.
        print(f"[3D] The head stays the body's own: {error}", flush=True)
    finally:
        for path in made:
            path.unlink(missing_ok=True)
    return results


def around(template, gen_data, callback, make):
    """A 3D job with its picture prepared and its colours put back. ``make(picture, views, other)``
    runs the template and returns its results; ``picture`` replaces the source, None keeps
    it, and ``views`` are the prepared sides for a template that takes them. ``other``: the
    (name, path) of the multi-view model that runs instead, with its own template.
    Neither step may cost the model: when one fails, the job goes on without it."""
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.backends.comfy import workflow_runner
    from ruinedfooocus.features.generation import (
        comfy_templates,
        mesh_paint,
        mesh_tools_pipeline,
        mesh_upright,
    )

    source = comfy_templates.media_image(gen_data)
    chosen = (gen_data.get(comfy_templates.OPTIONS_KEY) or {}).get(template) or {}
    prepare, colours = wanted(chosen, PREPARE), wanted(chosen, COLOURS)
    own_paint = mesh_head.applies(template)
    colours = colours and not own_paint
    many = comfy_templates.takes_views(template)
    # A back that the picture itself shows is used either way, unless switched off by hand.
    several = many or _may_switch(template, chosen)
    draw = several and wanted(chosen, SIDES, many)
    own_back = several and wanted(chosen, SIDES, True)
    if source is None or not applies(template) or not (prepare or colours or draw or own_paint):
        return make(None)
    _CHOSEN.set(str(chosen.get(DRAWS) or AUTOMATIC))
    name_stage = getattr(callback, "stage", None)

    def stage(text):
        if name_stage is not None:
            name_stage(text, 0, 0)

    stopped = mesh_tools_pipeline._stop_check(gen_data)

    def progress(value, total, preview=None, text=False):
        if callback is not None and not text:
            try:
                callback(value, 0, 0, total or 1, None)
            except Exception:  # RF's callback raises to stop; ``stopped`` sees it.
                pass

    def run_graph(prompt, outputs):
        files = workflow_runner.run(prompt, outputs, progress=progress, check_cancelled=stopped)
        if not files:
            raise RuntimeError("ComfyUI wrote no result.")
        return files

    def attempt(what, step):
        try:
            return step()
        except Exception as error:
            worker.check_interrupt(gen_data)  # Stop ends the job, not only this step.
            print(f"[3D] {what} was left out: {error}", flush=True)
            return None

    views, sides, back = None, {}, None
    drawn = None  # The user's drawing, when a figurine stands in for it.

    def ready(picture, view="front"):
        """(the picture as a figurine when it is a drawing, its figure, whether it changed)"""
        nonlocal drawn
        figure = figure_in(picture, template, run_graph)
        lines = ink_share(picture, figure)
        limit = INK_AS_PAINT if own_paint else INK
        print(f"[3D] Ink contour: {lines:.2f} (a drawing: from {limit})", flush=True)
        if not prepare or lines < limit:
            return picture, figure, False
        stage("Turning the drawing into a figurine")
        # Without the figurine the figure in the picture still counts, for the head as well.
        outline = (lambda image: figure_in(image, template, run_graph)) if own_paint else None
        figurine = attempt(
            "The figurine", lambda: as_figurine(picture, figure, run_graph, view, outline)
        )
        if figurine is None:
            print(
                "[3D] The picture has ink lines; a model that edits by words would prepare it.",
                flush=True,
            )
            return picture, figure, False
        if view == "front":
            drawn = as_drawn(picture, figure)
        return figurine, np.asarray(figurine.getchannel("A")) > 127, True

    def prepared():
        nonlocal views, sides, back, draw
        stage("Looking at the picture")
        from ruinedfooocus.features.image_processing import turnaround

        pair = turnaround.front_and_back(source) if own_back and editor() else None
        if pair:
            draw = True
            # Built as one figure, two of them became one flat board.
            print("[3D] The picture shows the front and the back", flush=True)
            front, figure, _changed = ready(pair["front"])
            back = ready(pair["back"], "back")[:2]
            return front, figure, front
        if many:
            found = prepared_views(source, template, run_graph, stage) if prepare else None
            if found is None:
                seen = turnaround.split_views(source)
                figures = {name: figure_in(seen[name], template, run_graph) for name in seen}
                sides = {n: _cut_out(seen[n], figures[n]) for n in seen if n != "front"}
                return seen["front"], figures["front"], None
            views, front, sides = found
            return front, np.asarray(front.getchannel("A")) > 127, front
        picture, figure, changed = ready(source)
        return picture, figure, picture if changed else None

    picture, figure, replaced = attempt("Preparing the picture", prepared) or (source, None, None)
    other = None
    if draw and views is None and figure is not None and (back or not many):

        def every_side():
            nonlocal views, sides
            model = None if many else multi_view_model()
            if not (model or many) or editor() is None or not faces_viewer(picture):
                return None
            found = other_sides(picture, figure, run_graph, stage, back)
            if found is None:
                return None
            views, sides = found
            print("[3D] Building from the picture and its drawn sides", flush=True)
            return model

        other = attempt("Drawing the other sides", every_side)
    if many and back and not views:
        replaced = None  # The workflow says itself which sides it misses.

    if own_paint and figure is not None and np.any(figure):
        stage("Making the 3D model")
        results = _with_head(picture, figure, gen_data, make, stage, wanted(chosen, mesh_head.HEAD))
    else:
        results = make(replaced or (picture if other else None), views, other)
    if figure is None:
        return results

    def paint(result):
        if not colours:
            return result
        stage("Matching the picture's colours")
        front = drawn if drawn is not None and not sides else picture
        path = mesh_paint.run(result.path, front, run_graph, figure, sides)
        Path(result.path).unlink(missing_ok=True)
        return type(result)(path, result.kind, result.info)

    def upright(result):
        # Last: the picture lies on the model as it was built.
        if faces_viewer(picture) and (angle := mesh_upright.stand(result.path)):
            print(f"[3D] The figure leaned {angle:.0f} degrees and stands now", flush=True)
        return result

    finished = []
    for one in results:
        if getattr(one, "kind", None) == "3d" and str(one.path).lower().endswith(".glb"):
            one = attempt("Matching the colours", lambda one=one: paint(one)) or one
            attempt("Standing the figure up", lambda one=one: upright(one))
        finished.append(one)
    return finished
