"""What a 3D model needs around its generation: a picture it can read, and its colours back.

A 3D model takes every line of a drawing for shape: ink outlines became a ridge along the
nose and wrinkles in the face. So a drawing is first turned into a picture of a figurine, the
same character in the same pose without lines, with the drawing's own colours. Afterwards the
picture is laid onto the finished model (``mesh_paint``).
"""

from pathlib import Path

import numpy as np

PREPARE = "rf.mesh_prepare"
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
PIXELS, LONGEST = 1_600_000, 2048
INK = 0.06  # Share of thin dark lines inside the figure: drawings from 0.09, renders and photos to 0.04.


def ink_share(image, figure):
    """How much of the figure is thin dark lines."""
    import cv2

    scale = 1024 / max(image.size)
    small = image.convert("RGB").resize([max(1, round(side * scale)) for side in image.size])
    light = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB)[..., 0]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    lines = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel).astype(int) - light > 35
    inner = cv2.resize(figure.astype(np.uint8), small.size, interpolation=cv2.INTER_NEAREST)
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


def as_figurine(drawing, figure, run_graph, view="front"):
    """The drawing as a picture of a figurine in the drawing's colours, or None when no
    model that can do it is installed."""
    from ruinedfooocus.features.generation import comfy_templates

    found = editor()
    if found is None:
        return None
    _name, path, template = found
    drawing, figure = cropped(drawing, figure)
    staged = _staged(drawing)
    try:
        prompt, outputs = comfy_templates.build(
            template,
            path,
            {
                "positive_prompt": PROMPT + SEEN_FROM[view],
                "negative_prompt": "",
                "seed": 7,
                "performance_selection": "Model Defaults",
                "width": drawing.width,
                "height": drawing.height,
                "hires_enabled": False,
                comfy_templates.EDIT_KEY: [staged.name],
            },
        )
        render = _picture(run_graph, prompt, outputs)
    finally:
        staged.unlink(missing_ok=True)
    if render.size != drawing.size:
        render = render.resize(drawing.size)
    return in_colours_of(drawing, render, figure)


def _close(picture):
    """A prepared picture without the space around the figure, for a sheet of all sides."""
    from ruinedfooocus.features.generation.mesh_paint import bounds

    left, top, right, bottom = bounds(np.asarray(picture.getchannel("A")) > 127)
    air = round((bottom - top) * 0.03)
    return picture.convert("RGB").crop((left - air, top - air, right + air, bottom + air))


def prepared_views(source, template, run_graph, stage):
    """The sides of a turnaround drawing as figurine pictures: ({view: picture}, the front
    as painted onto the model). None when it is no drawing or no model can prepare it."""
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
    return ready, pictures["front"]


def applies(template):
    """Whether this template makes a textured model from one picture (of one side or all)."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        detailed = comfy_templates._shape(template)["detailed"]
    except Exception:
        return False
    return detailed and len(comfy_templates.image_loaders(template)) == 1


def wanted(chosen, name):
    """The switch ``name`` as set, else its default."""
    default = next(option["default"] for option in OPTIONS if option["name"] == name)
    return bool(chosen.get(name, default))


def around(template, gen_data, callback, make):
    """A 3D job with its picture prepared and its colours put back. ``make(picture, views)``
    runs the template and returns its results; ``picture`` replaces the source, None keeps
    it, and ``views`` are the prepared sides for a template that takes them.
    Neither step may cost the model: when one fails, the job goes on without it."""
    from ruinedfooocus.app import async_worker as worker
    from ruinedfooocus.backends.comfy import workflow_runner
    from ruinedfooocus.features.generation import comfy_templates, mesh_paint

    source = comfy_templates.media_image(gen_data)
    chosen = (gen_data.get(comfy_templates.OPTIONS_KEY) or {}).get(template) or {}
    prepare, colours = wanted(chosen, PREPARE), wanted(chosen, COLOURS)
    if source is None or not applies(template) or not (prepare or colours):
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

    views = None

    def prepared():
        nonlocal views
        stage("Looking at the picture")
        if comfy_templates.takes_views(template):
            from ruinedfooocus.features.image_processing import turnaround

            found = prepared_views(source, template, run_graph, stage) if prepare else None
            if found is None:
                front = turnaround.split_views(source)["front"]
                return front, figure_in(front, template, run_graph), None
            views, front = found
            return front, np.asarray(front.getchannel("A")) > 127, front
        figure = figure_in(source, template, run_graph)
        lines = ink_share(source, figure)
        print(f"[3D] Lines in the picture: {lines:.3f} (a drawing: from {INK})", flush=True)
        if not prepare or lines < INK:
            return source, figure, None
        stage("Turning the drawing into a figurine")
        picture = as_figurine(source, figure, run_graph)
        if picture is None:
            print("[3D] The picture has ink lines; FLUX.2 Klein would prepare it.", flush=True)
            return source, figure, None
        return picture, np.asarray(picture.getchannel("A")) > 127, picture

    picture, figure, replaced = attempt("Preparing the picture", prepared) or (source, None, None)
    results = make(replaced, views)
    if not colours or figure is None:
        return results

    def paint(result):
        stage("Matching the picture's colours")
        path = mesh_paint.run(result.path, picture, run_graph, figure)
        Path(result.path).unlink(missing_ok=True)
        return type(result)(path, result.kind, result.info)

    return [
        (attempt("Matching the colours", lambda one=one: paint(one)) or one)
        if getattr(one, "kind", None) == "3d" and str(one.path).lower().endswith(".glb")
        else one
        for one in results
    ]
