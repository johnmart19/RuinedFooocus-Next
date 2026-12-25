"""What a 3D model needs around its generation: a picture it can read, and its colours back.

A 3D model takes every line of a drawing for shape: ink outlines became a ridge along the
nose and wrinkles in the face. So a drawing is first turned into a picture of a figurine, the
same character in the same pose without lines, with the drawing's own colours. Afterwards the
picture is laid onto the finished model (``mesh_paint``).
"""

from pathlib import Path

import numpy as np

PREPARE = "rf.mesh_prepare"
SIDES = "rf.mesh_sides"
COLOURS = "rf.mesh_colours"
OPTIONS = (
    {
        "name": PREPARE,
        "label": "Prepare drawings",
        "kind": "BOOLEAN",
        "default": True,
        "choices": [],
        "info": (
            "A drawing with outlines first becomes a picture of a figurine, in the same pose "
            "and colours: a 3D model takes the lines for wrinkles. Needs FLUX.2 Klein and "
            "about a minute. Photos and renders are used as they are."
        ),
        "advanced": False,
    },
    {
        "name": SIDES,
        "label": "Draw the other sides first",
        "kind": "BOOLEAN",
        "default": True,
        "choices": [],
        "info": (
            "For a character: FLUX.2 Klein draws the back and the side to match your picture, "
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
# Edit models that keep the character: Mage-Flow changed its colours and jewellery.
EDITORS = ("Flux2",)
PROMPT = (
    "Turn this drawing into a high-quality 3D render of the same character as an anime PVC "
    "figurine. Keep the same face, eyes, hairstyle, clothes, accessories, colours, pose, "
    "proportions and framing. Smooth clean surfaces with soft shading and real depth, no black "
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
PIXELS, LONGEST = 1_600_000, 2048
INK = 0.06  # Share of thin dark lines inside the figure: drawings from 0.09, renders and photos to 0.04.


def ink_lines(image):
    """Where a picture has thin dark lines, as a mask with 1024 pixels on its longest side."""
    import cv2

    scale = 1024 / max(image.size)
    small = image.convert("RGB").resize([max(1, round(side * scale)) for side in image.size])
    light = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB)[..., 0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    return cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel).astype(int) - light > 35


def ink_share(image, figure):
    """How much of the figure is thin dark lines."""
    import cv2

    lines = ink_lines(image)
    size = lines.shape[::-1]
    inner = cv2.resize(figure.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    inner = cv2.erode(inner, np.ones((3, 3), np.uint8)) > 0
    return float(lines[inner].mean()) if inner.any() else 0.0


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


def in_colours_of(drawing, render, figure):
    """``render`` with the drawing's colours, its own shading kept, on an even square
    ground (transparent, for who asks). Both show the same pose, pixel on pixel."""
    import cv2
    from PIL import Image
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

    wanted, own = lab(drawing.resize(render.size)), lab(render)
    change = without_lines(wanted) - without_lines(own)
    change[..., 0] *= 0.75  # The drawing's flat light would take the shading away.
    result = cv2.cvtColor(own + _guided(own / 100, change, 14, 0.002), cv2.COLOR_LAB2RGB)
    # Anything else around the figure becomes floating blocks, and Pixal3D reads the
    # camera's angle from the picture's width: a narrow one gave a wrong angle.
    soft = cv2.GaussianBlur(figure.astype(np.float32), (0, 0), 1)[..., None]
    result = result.clip(0, 1) * soft + GROUND / 255 * (1 - soft)
    side = max(render.size)
    square = Image.new("RGBA", (side, side), (GROUND, GROUND, GROUND, 0))
    picture = Image.fromarray((result * 255 + 0.5).astype(np.uint8))
    picture.putalpha(Image.fromarray(figure.astype(np.uint8) * 255))
    square.paste(picture, ((side - picture.width) // 2, (side - picture.height) // 2))
    return square


def editor():
    """(model name, path, template) of an installed model that can prepare a drawing."""
    from ruinedfooocus.features.generation import comfy_templates
    import ruinedfooocus.app.state as shared

    for name in shared.models.get_names("checkpoints"):
        path = shared.models.get_file("checkpoints", name)
        if path is None or comfy_templates.native_class(path) not in EDITORS:
            continue
        if template := comfy_templates.instruction_edit_template_for(name):
            return name, path, template
    return None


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


def as_figurine(drawing, figure, run_graph, view="front"):
    """The drawing as a picture of a figurine in the drawing's colours, or None when no
    model that can do it is installed."""
    drawing, figure = cropped(drawing, figure)
    render = _edited([drawing], PROMPT + SEEN_FROM[view], run_graph)
    if render is None:
        return None
    if render.size != drawing.size:
        render = render.resize(drawing.size)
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
    for name, words in OTHER_SIDES.items():
        if name in drawn:
            continue
        stage("Drawing the other sides")
        side = _edited(list(drawn.values()), words, run_graph)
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
    cut = {}
    for name, picture in drawn.items():
        cut[name] = _cut_out(picture, shapes[name])
    ready = {name: _close(picture) for name, picture in cut.items()}
    ready["right"] = ImageOps.mirror(ready["left"])
    sides = {"left": cut["left"], "back": cut["back"], "right": ImageOps.mirror(cut["left"])}
    return ready, sides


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
    print(f"[3D] Lines in the picture: {lines:.3f} (a drawing: from {INK})", flush=True)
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


def wanted(chosen, name):
    """The switch ``name`` as set, else its default."""
    default = next(option["default"] for option in OPTIONS if option["name"] == name)
    return bool(chosen.get(name, default))


def around(template, gen_data, callback, make):
    """A 3D job with its picture prepared and its colours put back. ``make(picture, views, other)``
    runs the template and returns its results; ``picture`` replaces the source, None keeps
    it, and ``views`` are the prepared sides for a template that takes them. ``other``: the
    (name, path) of the multi-view model that runs instead, with its own template.
    Neither step may cost the model: when one fails, the job goes on without it."""
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.backends.comfy import workflow_runner
    from ruinedfooocus.features.generation import comfy_templates, mesh_paint, mesh_upright

    source = comfy_templates.media_image(gen_data)
    chosen = (gen_data.get(comfy_templates.OPTIONS_KEY) or {}).get(template) or {}
    prepare, colours = wanted(chosen, PREPARE), wanted(chosen, COLOURS)
    many = comfy_templates.takes_views(template)
    draw = wanted(chosen, SIDES) and (many or _may_switch(template, chosen))
    if source is None or not applies(template) or not (prepare or colours or draw):
        return make(None)
    name_stage = getattr(callback, "stage", None)

    def stage(text):
        if name_stage is not None:
            name_stage(text, 0, 0)

    def stopped():
        try:
            worker.check_interrupt(gen_data)
        except BaseException:  # ComfyUI's interrupt is no Exception.
            return True
        return False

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

    def ready(picture, view="front"):
        """(the picture as a figurine when it is a drawing, its figure, whether it changed)"""
        figure = figure_in(picture, template, run_graph)
        lines = ink_share(picture, figure)
        print(f"[3D] Lines in the picture: {lines:.3f} (a drawing: from {INK})", flush=True)
        if not prepare or lines < INK:
            return picture, figure, False
        stage("Turning the drawing into a figurine")
        figurine = as_figurine(picture, figure, run_graph, view)
        if figurine is None:
            print("[3D] The picture has ink lines; FLUX.2 Klein would prepare it.", flush=True)
            return picture, figure, False
        return figurine, np.asarray(figurine.getchannel("A")) > 127, True

    def prepared():
        nonlocal views, sides, back
        stage("Looking at the picture")
        from ruinedfooocus.features.image_processing import turnaround

        pair = turnaround.front_and_back(source) if draw and editor() else None
        if pair:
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
    results = make(replaced or (picture if other else None), views, other)
    if figure is None:
        return results

    def paint(result):
        if not colours:
            return result
        stage("Matching the picture's colours")
        path = mesh_paint.run(result.path, picture, run_graph, figure, sides)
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
