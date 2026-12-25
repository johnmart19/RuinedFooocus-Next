"""Redraw a 3D character's face with an image model and paint it back onto the model.

A face is a small part of a full-body picture, so 3D models get their eyes smeared or
uneven. This looks at the head straight from the front, lets an image model redraw that
view lightly, and projects the result onto the texture. Shape, UVs and the other maps stay.
"""

import math
from pathlib import Path

import numpy as np

DISTANCE = 2.0  # In mesh units: 1 is the model's bounding-sphere diameter.
VIEW = 1024
HEAD = 2.3  # The view's height in face heights.
BAND_SIZE, BAND = 2048, 5  # The band's width in pixels at that texture size.


class NoFace(ValueError):
    pass


def _angle(height):
    return math.degrees(2 * math.atan(height / 2 / DISTANCE))


def _camera(prompt, key, mesh, height, x=0.0, y=0.0):
    prompt[key] = {
        "class_type": "CreateCameraInfo",
        "inputs": {
            "mode": "orbit",
            "mode.yaw": 0.0,
            "mode.pitch": 0.0,
            "mode.distance": DISTANCE,
            "target_x": x,
            "target_y": y,
            "target_z": 0.0,
            "roll": 0.0,
            "fov": _angle(height),
            "zoom": 1.0,
            "camera_type": "perspective",
            "mesh": mesh,
        },
    }
    return [key, 0]


def _view(prompt, key, mesh, camera, size):
    prompt[key] = {
        "class_type": "RenderMesh",
        "inputs": {
            "mesh": mesh,
            "mode": "auto",
            "width": size,
            "height": size,
            "background": "#d8d8d8",
            "camera_info": camera,
        },
    }
    return [key, 0]


def _mesh(prompt, model_file):
    prompt["face:load"] = {
        "class_type": "Load3DAdvanced",
        "inputs": {"model_file": model_file, "viewport_state": "", "width": 1024, "height": 1024},
    }
    prompt["face:mesh"] = {
        "class_type": "Get3DComponents",
        "inputs": {"model_3d": ["face:load", 0]},
    }
    return ["face:mesh", 0]


def front_graph(model_file):
    """The whole model from the front, to look for its face in."""
    prompt = {}
    mesh = _mesh(prompt, model_file)
    image = _view(prompt, "face:front", mesh, _camera(prompt, "face:camera", mesh, 1.0), 2048)
    prompt["face:save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image, "filename_prefix": "rf-face"},
    }
    return prompt, ["face:save"]


def head_graph(model_file, view):
    """The head as the image model sees it, to compare the painted model with what was drawn."""
    prompt = {}
    mesh = _mesh(prompt, model_file)
    height, x, y = view
    image = _view(prompt, "face:look", mesh, _camera(prompt, "face:at", mesh, height, x, y), VIEW)
    prompt["face:save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": image, "filename_prefix": "rf-face"},
    }
    return prompt, ["face:save"]


# Share of the face with thin dark lines the drawn picture does not have. A clean result
# has next to none; a face with a crack along its nose had 0.0075.
CRACKS = 0.004


def cracks(drawn, after, area):
    """How much of the painted head is dark lines that nobody drew: spots the camera hardly
    sees, which kept the old texture. ``area``: the painted part, as a mask."""
    import cv2

    from ruinedfooocus.features.generation.mesh_picture import ink_lines

    lines = ink_lines(after)
    # The same line may lie a few pixels beside.
    meant = cv2.dilate(ink_lines(drawn).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    where = cv2.resize(area.astype(np.uint8), lines.shape[::-1], interpolation=cv2.INTER_NEAREST)
    return float((lines & ~meant)[where > 0].mean()) if where.any() else 0.0


def is_worse(drawn, after, area):
    """Whether the painted head is not what was drawn: no face any more, or cracks."""
    from ruinedfooocus.features.image_processing.face_finder import find_faces

    return not find_faces(after) or cracks(drawn, after, area) > CRACKS


def head_view(box, size):
    """(height, x, y) of the head's view in mesh units, from a face box in the front view."""
    left, top, right, bottom = box
    height = min((bottom - top) * HEAD / size, 1.0)
    return (
        height,
        ((left + right) / 2 / size) - 0.5,
        # A little above the face's middle, where the hair is.
        0.5 - ((top + bottom) / 2 - (bottom - top) * 0.12) / size,
    )


def face_mask(box, view, size):
    """What is painted back: the face with a soft edge, in the head view's pixels."""
    from PIL import Image, ImageDraw, ImageFilter

    height, x, y = view
    left, top, right, bottom = box

    def place(px, py):
        return (
            ((px / size - 0.5 - x) / height + 0.5) * VIEW,
            ((y - 0.5 + py / size) / height + 0.5) * VIEW,
        )

    wide, tall = (right - left) * 0.22, (bottom - top) * 0.2
    corners = (*place(left - wide, top - tall), *place(right + wide, bottom + tall * 0.6))
    mask = Image.new("RGB", (VIEW, VIEW))
    radius = (corners[2] - corners[0]) * 0.4
    ImageDraw.Draw(mask).rounded_rectangle(corners, radius, fill="white")
    return mask.filter(ImageFilter.GaussianBlur(VIEW / 40))


def _scaled(image, size):
    return {
        "image": image,
        "upscale_method": "bilinear",
        "width": size,
        "height": size,
        "crop": "disabled",
    }


def redraw_graph(model_file, view, mask_file, drawing, drawing_outputs, size=8192):
    """``drawing``: an image-to-image graph whose source picture is replaced by the head's
    view; its result is painted onto the model's texture. Saves the texture, then what the
    image model drew."""
    prompt = dict(drawing)
    mesh = _mesh(prompt, model_file)
    height, x, y = view
    camera = _camera(prompt, "face:camera", mesh, height, x, y)
    image = _view(prompt, "face:head", mesh, camera, VIEW)
    sources = [
        key
        for key, node in drawing.items()
        if node["class_type"] == "LoadImage" and node["inputs"].get("image") == mask_file
    ]
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if isinstance(value, list) and len(value) == 2 and value[0] in sources:
                node["inputs"][name] = image
    for key in sources:
        prompt.pop(key)
    drawn = prompt[drawing_outputs[0]]["inputs"]["images"]
    for key in drawing_outputs:
        prompt.pop(key, None)
    prompt["face:mask_file"] = {"class_type": "LoadImage", "inputs": {"image": mask_file}}
    # Baked with a mask, spots the camera sees at a grazing angle (eyelids, nostrils) keep
    # the old texture: its smeared lines stayed as dark streaks. So the new view and the
    # face's area are both grown over what is not seen, then the one is laid on by the other.
    for name, picture in (("colour", drawn), ("area", ["face:mask_file", 0])):
        prompt[f"face:{name}"] = {
            "class_type": "BakeTextureFromViews",
            "inputs": {
                "mesh": mesh,
                "images": picture,
                "camera_info": camera,
                "resolution": 0,
                "blend_exponent": 4.0,
                "fill_unseen": True,
            },
        }
    # Only a narrow band around what the camera saw: grown further, the face's colours
    # reach the back of the head. Widened at a small size, which is quick.
    steps = (
        ("seen", "ThresholdMask", {"mask": ["face:colour", 1], "value": 0.02}),
        ("seen_image", "MaskToImage", {"mask": ["face:seen", 0]}),
        ("seen_small", "ImageScale", _scaled(["face:seen_image", 0], BAND_SIZE)),
        ("small", "ImageToMask", {"image": ["face:seen_small", 0], "channel": "red"}),
        (
            "wider",
            "GrowMask",
            {"mask": ["face:small", 0], "expand": BAND, "tapered_corners": True},
        ),
        ("wider_image", "MaskToImage", {"mask": ["face:wider", 0]}),
        ("wider_full", "ImageScale", _scaled(["face:wider_image", 0], size)),
        ("near", "ImageToMask", {"image": ["face:wider_full", 0], "channel": "red"}),
        ("where", "ImageToMask", {"image": ["face:area", 0], "channel": "red"}),
        (
            "mask",
            "MaskComposite",
            {
                "destination": ["face:where", 0],
                "source": ["face:near", 0],
                "x": 0,
                "y": 0,
                "operation": "multiply",
            },
        ),
    )
    for name, kind, inputs in steps:
        prompt[f"face:{name}"] = {"class_type": kind, "inputs": inputs}
    prompt["face:old"] = {"class_type": "MeshTextureToImage", "inputs": {"mesh": mesh}}
    prompt["face:paint"] = {
        "class_type": "ImageCompositeMasked",
        "inputs": {
            "destination": ["face:old", 0],
            "source": ["face:colour", 0],
            "x": 0,
            "y": 0,
            "resize_source": False,
            "mask": ["face:mask", 0],
        },
    }
    for name, image in (("save", ["face:paint", 0]), ("save_drawn", drawn)):
        prompt[f"face:{name}"] = {
            "class_type": "SaveImage",
            "inputs": {"images": image, "filename_prefix": f"rf-face-{name}"},
        }
    return prompt, ["face:save", "face:save_drawn"]


def _picture_of(texture):
    """The index of a glTF texture's picture; a WebP one is named by an extension."""
    webp = (texture.get("extensions") or {}).get("EXT_texture_webp") or {}
    return texture.get("source", webp.get("source"))


def _texture_view(document):
    """The model's one colour picture and its buffer view."""
    images = {
        _picture_of(document["textures"][texture["index"]])
        for material in document.get("materials") or []
        if (texture := (material.get("pbrMetallicRoughness") or {}).get("baseColorTexture"))
    }
    if len(images) != 1 or None in images:
        return None
    image = document["images"][images.pop()]
    return (image, image["bufferView"]) if "bufferView" in image else None


def with_texture(source, texture, target):
    """``source`` (a GLB) with another colour picture; every other byte of it is kept."""
    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb, _write_glb

    read = _read_glb(Path(source).read_bytes())
    found = _texture_view(read[0]) if read else None
    if found is None:
        raise ValueError("This tool needs a GLB with one colour texture, as RF's 3D models have.")
    document, binary = read
    image, colour = found
    packed = bytearray()
    for index, view in enumerate(document["bufferViews"]):
        start = view.get("byteOffset", 0)
        data = binary[start : start + view["byteLength"]]
        if index == colour:
            data = Path(texture).read_bytes()
        view["byteOffset"], view["byteLength"] = len(packed), len(data)
        packed += data + b"\0" * (-len(data) % 4)
    image["mimeType"] = "image/png"
    _name_as_png(document, document["images"].index(image))
    document["buffers"][0]["byteLength"] = len(packed)
    _write_glb(Path(target), document, bytes(packed))


def _name_as_png(document, picture):
    """Textures that show the new picture name it directly: the WebP extension is only for
    WebP, and goes from the file's list when nothing uses it any more."""
    webp = "EXT_texture_webp"
    textures = document.get("textures") or []
    for texture in textures:
        if _picture_of(texture) == picture and webp in (texture.get("extensions") or {}):
            texture["source"] = picture
            del texture["extensions"][webp]
            if not texture["extensions"]:
                del texture["extensions"]
    if any(webp in (texture.get("extensions") or {}) for texture in textures):
        return
    for key in ("extensionsUsed", "extensionsRequired"):
        if webp in (document.get(key) or []):
            document[key].remove(webp)
            if not document[key]:
                del document[key]


def texture_size(source):
    """The colour picture's side in pixels."""
    import io

    from PIL import Image

    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb

    document, binary = _read_glb(Path(source).read_bytes())
    view = document["bufferViews"][_texture_view(document)[1]]
    start = view.get("byteOffset", 0)
    return max(Image.open(io.BytesIO(binary[start : start + view["byteLength"]])).size)


def has_texture(source):
    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb

    read = _read_glb(Path(source).read_bytes())
    return bool(read and _texture_view(read[0]))


def image_models():
    """Installed models that draw from text, the default image model first."""
    from ruinedfooocus.features.generation import comfy_templates
    import ruinedfooocus.app.state as shared

    names = [
        name
        for name in shared.models.get_names("checkpoints")
        if (template := comfy_templates.template_for(name))
        and comfy_templates.text_to_image(template)
    ]
    default = shared.settings.default_settings.get("base_model")
    return sorted(names, key=lambda name: name != default)


def run(source, values, gen_data, run_graph):
    """The new GLB, in RF's cache. ``run_graph(prompt, outputs)`` returns the files a
    graph wrote there."""
    import uuid

    import folder_paths
    from PIL import Image

    from ruinedfooocus.features.generation import comfy_templates
    from ruinedfooocus.features.image_processing.face_finder import find_faces
    import ruinedfooocus.app.state as shared

    if not has_texture(source):
        raise ValueError("This tool needs a GLB with one colour texture, as RF's 3D models have.")
    model = values.get("model") or next(iter(image_models()), None)
    path = shared.models.get_file("checkpoints", model) if model else None
    template = comfy_templates.template_for(model) if path else None
    if template is None:
        raise ValueError("Install an image model first: it draws the face.")
    folder = Path(folder_paths.get_input_directory())
    folder.mkdir(parents=True, exist_ok=True)
    mask_file = f"rf-face-{uuid.uuid4().hex}.png"
    with comfy_templates.staged_sources({"media_model_path": str(source)}) as staged:
        model_file = staged[comfy_templates.MEDIA_MODEL_KEY]

        def seen(prompt, outputs):
            picture = Path(run_graph(prompt, outputs)[0])
            try:
                with Image.open(picture) as image:
                    return image.convert("RGB")
            finally:
                picture.unlink(missing_ok=True)

        front = seen(*front_graph(model_file))
        faces = find_faces(front)
        if not faces:
            raise NoFace("No face found from the front. The model must look forward.")
        view = head_view(faces[0], front.width)
        try:
            mask = face_mask(faces[0], view, front.width)
            mask.save(folder / mask_file)
            data = {
                "positive_prompt": gen_data.get("prompt") or "portrait, detailed eyes",
                "negative_prompt": gen_data.get("negative") or "",
                "seed": gen_data.get("seed"),
                "performance_selection": "Model Defaults",
                "width": VIEW,
                "height": VIEW,
                "hires_enabled": False,
                comfy_templates.SOURCE_KEY: {
                    "image": mask_file,  # Stands in for the head's view.
                    "mask": None,
                    "denoise": min(max(float(values.get("strength") or 0.45), 0.1), 0.9),
                    "grow": 0,
                    "margins": (0, 0, 0, 0),
                    "feather": 0,
                },
            }
            drawing, outputs = comfy_templates.build(template, path, data)
            graph = redraw_graph(
                model_file, view, mask_file, drawing, outputs, texture_size(source)
            )
            textures = run_graph(*graph)
        finally:
            (folder / mask_file).unlink(missing_ok=True)
    texture = Path(textures[0])
    with Image.open(textures[1]) as picture:
        drawn = picture.convert("RGB")
    Path(textures[1]).unlink(missing_ok=True)
    target = texture.with_suffix(".glb")
    with_texture(source, texture, target)
    texture.unlink(missing_ok=True)
    with comfy_templates.staged_sources({"media_model_path": str(target)}) as staged:
        after = seen(*head_graph(staged[comfy_templates.MEDIA_MODEL_KEY], view))
    if is_worse(drawn, after, np.asarray(mask.convert("L")) > 127):
        target.unlink(missing_ok=True)
        raise ValueError(
            "The new face came out worse than the old one, so the model stays as it was. Try a "
            "lower strength, another image model, or make the model again from its picture."
        )
    return target
