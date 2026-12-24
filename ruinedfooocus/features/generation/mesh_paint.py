"""Paint a 3D model with the colours of the picture it was made from.

A 3D model guesses its colours: white hair comes out grey, gold brown, and small patterns
are lost. The picture is still there, so it is laid over the model's front view, projected
onto the texture, and what that shows about the guess corrects the sides and the back.
"""

from pathlib import Path

import numpy as np

VIEW = 2048
MARGIN = 1.1  # The 3D templates crop the picture to its figure and a tenth around it.
BINS = 24  # Of the colour table, per channel.
SAMPLES = 400_000
GRAZING = (0.2, 0.45)  # The facing below which the picture is not used, and fully used.
LEAST_MATCH = 0.8  # Of the two outlines: the picture a model was made from gives 0.95 and more.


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
    place = np.float32(
        [
            [scale, 0, size / 2 - (left + right) / 2 * scale],
            [0, scale, size / 2 - (top + bottom) / 2 * scale],
        ]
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


def points_of(source):
    """The corner points of a GLB's mesh, as its nodes place them."""
    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb

    document, binary = _read_glb(Path(source).read_bytes())
    found = []
    for mesh in document["meshes"]:
        for part in mesh["primitives"]:
            accessor = document["accessors"][part["attributes"]["POSITION"]]
            view = document["bufferViews"][accessor["bufferView"]]
            start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
            found.append(np.frombuffer(binary, "<f4", accessor["count"] * 3, start).reshape(-1, 3))
    return np.concatenate(found)


def beyond_edge(picture, figure, inset=3):
    """The picture with the figure's edge colours continued over the background."""
    from scipy import ndimage

    solid = ndimage.binary_erosion(figure, iterations=inset)
    if not solid.any():
        solid = figure
    nearest = ndimage.distance_transform_edt(~solid, return_distances=False, return_indices=True)
    return np.ascontiguousarray(picture[nearest[0], nearest[1]])


def colour_table(guessed, real):
    """What to add to each guessed colour, learnt from pairs (0 to 1): a (3, B, B, B) table.
    A colour the pairs lack takes the change of the colours near it."""
    index = np.clip((guessed * BINS).astype(int), 0, BINS - 1)
    flat = index[:, 0] * BINS * BINS + index[:, 1] * BINS + index[:, 2]
    count = np.bincount(flat, minlength=BINS**3).astype(np.float64)
    change = real - guessed
    total = np.stack([np.bincount(flat, change[:, c], minlength=BINS**3) for c in range(3)], axis=1)
    used = np.flatnonzero(count > 8)
    mean, weight = total[used] / count[used, None], np.sqrt(count[used])
    centres = (np.stack(np.unravel_index(np.arange(BINS**3), (BINS,) * 3), 1) + 0.5) / BINS
    table = np.zeros((BINS**3, 3))
    for start in range(0, BINS**3, 2048):
        far = ((centres[start : start + 2048, None] - centres[used][None]) ** 2).sum(-1)
        # Near colours decide; where there are none, the nearest of all.
        reach = np.maximum(far.min(1, keepdims=True), 0.05**2)
        pull = weight * np.exp(-far / (2 * reach))
        table[start : start + 2048] = pull @ mean / pull.sum(1, keepdims=True)
    return table.T.reshape(3, BINS, BINS, BINS).astype(np.float32)


def recoloured(texture, painted, seen, facing):
    """The whole texture (H, W, 3, 0 to 1): the picture's colours wherever the view painted
    it, the corrected guess elsewhere. ``seen`` (0 to 1) is how surely the view saw a spot:
    it fades early beside every edge, eyes and hair included, so it only chooses what to
    learn from. ``facing`` (0 to 1): how squarely the surface faces the view; where it only
    grazes it, a pixel of the picture becomes a long streak."""
    import cv2
    import torch
    import torch.nn.functional as functional

    sure = np.flatnonzero(seen.ravel() > 0.6)
    if len(sure) < 1000:
        raise ValueError("The picture does not lie on the model's front.")
    chosen = np.random.default_rng(0).choice(sure, min(SAMPLES, len(sure)), replace=False)
    table = torch.from_numpy(
        colour_table(texture.reshape(-1, 3)[chosen], painted.reshape(-1, 3)[chosen])
    )[None]
    # A soft edge of a few pixels: at 8K a tenth of a millimetre on a figure.
    share = cv2.GaussianBlur(
        (np.abs(painted - texture).max(-1) > 1.5 / 255).astype(np.float32), (0, 0), 2
    )
    square = np.clip((facing - GRAZING[0]) / (GRAZING[1] - GRAZING[0]), 0, 1)
    share *= square * square * (3 - 2 * square)
    result = np.empty_like(texture)
    for top in range(0, texture.shape[0], 1024):  # In strips: 8K in one piece needs 6 GB.
        part = torch.from_numpy(texture[top : top + 1024])
        # grid_sample takes the last axis first; cell centres lie on the table's entries.
        at = (part.flip(-1) * BINS - 0.5) / (BINS - 1) * 2 - 1
        change = functional.grid_sample(
            table, at[None, None], align_corners=True, padding_mode="border"
        )[0, :, 0].permute(1, 2, 0)
        real, new = (torch.from_numpy(a[top : top + 1024]) for a in (painted, share))
        fixed = (part + change).clamp(0, 1)
        result[top : top + 1024] = (fixed + (real - fixed) * new[..., None]).numpy()
    return result


def _camera(prompt, camera):
    (px, py, pz), (tx, ty, tz) = camera["position"], camera["target"]
    prompt["paint:camera"] = {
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
    return ["paint:camera", 0]


def paint_graph(model_file, camera, picture_file, mask_file):
    """Bakes the picture onto the texture; saves it, how surely each spot was seen, the
    texture as it was, and the surface's direction (blue: towards the view)."""
    from ruinedfooocus.features.generation import mesh_face

    prompt = {}
    mesh = mesh_face._mesh(prompt, model_file)
    prompt["paint:picture"] = {"class_type": "LoadImage", "inputs": {"image": picture_file}}
    prompt["paint:mask_file"] = {"class_type": "LoadImage", "inputs": {"image": mask_file}}
    prompt["paint:mask"] = {
        "class_type": "ImageToMask",
        "inputs": {"image": ["paint:mask_file", 0], "channel": "red"},
    }
    seen_by = _camera(prompt, camera)
    prompt["paint:normal"] = {
        "class_type": "RenderMesh",
        "inputs": {
            "mesh": mesh,
            "mode": "normal",
            "width": VIEW,
            "height": VIEW,
            "background": "#000000",
            "camera_info": seen_by,
        },
    }
    for name, image in (("bake", "paint:picture"), ("facing", "paint:normal")):
        prompt[f"paint:{name}"] = {
            "class_type": "BakeTextureFromViews",
            "inputs": {
                "mesh": mesh,
                "images": [image, 0],
                "camera_info": seen_by,
                "resolution": 0,
                "blend_exponent": 1.0,
                "fill_unseen": False,
                "mask": ["paint:mask", 0],
            },
        }
    prompt["paint:seen"] = {"class_type": "MaskToImage", "inputs": {"mask": ["paint:bake", 1]}}
    prompt["paint:old"] = {"class_type": "MeshTextureToImage", "inputs": {"mesh": mesh}}
    saved = []
    for name, image in (
        ("new", "paint:bake"),
        ("how", "paint:seen"),
        ("was", "paint:old"),
        ("facing", "paint:facing"),
    ):
        saved.append(f"paint:save_{name}")
        prompt[saved[-1]] = {
            "class_type": "SaveImage",
            "inputs": {"images": [image, 0], "filename_prefix": f"rf-paint-{name}"},
        }
    return prompt, saved


def figure_of(picture):
    """The mask of the picture's figure: its transparency, or what is not background."""
    from ruinedfooocus.features.image_processing import turnaround

    if "A" in picture.getbands():
        alpha = np.asarray(picture.getchannel("A"))
        if alpha.min() < 128:
            return alpha > 127
    return turnaround.figure_mask(picture.convert("RGB"))


def run(source, picture, run_graph, figure=None):
    """The GLB ``source`` with the colours of the picture (an image or its path) it was
    made from; ``figure`` is the mask of its figure. ``run_graph(prompt, outputs)`` returns
    the files a graph wrote."""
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
    colours, inside = framed(np.asarray(picture.convert("RGB")), figure)
    camera = find_camera(points_of(source), inside)
    if camera["match"] < LEAST_MATCH:
        raise ValueError(
            "The picture does not show this model from the front, so its colours cannot be "
            "laid on it. Choose the picture the model was made from."
        )
    folder = Path(folder_paths.get_input_directory())
    folder.mkdir(parents=True, exist_ok=True)
    names = [f"rf-paint-{uuid.uuid4().hex}.png" for _ in range(2)]
    written = []
    with comfy_templates.staged_sources({"media_model_path": str(source)}) as staged:
        model_file = staged[comfy_templates.MEDIA_MODEL_KEY]
        try:
            Image.fromarray(colours).save(folder / names[0])
            Image.fromarray(inside.astype(np.uint8) * 255).save(folder / names[1])
            graph, outputs = paint_graph(model_file, camera, *names)
            baked = run_graph(graph, outputs)
            written += baked
            painted, seen, before, normals = (  # In the order of the graph's outputs.
                np.asarray(Image.open(path).convert(mode), np.float32) / 255
                for path, mode in zip(baked, ("RGB", "L", "RGB", "RGB"), strict=True)
            )
            result = recoloured(before, painted, seen, normals[..., 2] * 2 - 1)
            texture = Path(baked[0]).with_name(f"{Path(names[0]).stem}-done.png")
            Image.fromarray((result * 255 + 0.5).astype(np.uint8)).save(texture, compress_level=3)
            written.append(texture)
            target = texture.with_suffix(".glb")
            mesh_face.with_texture(source, texture, target)
            return target
        finally:
            for name in names:
                (folder / name).unlink(missing_ok=True)
            for path in written:
                Path(path).unlink(missing_ok=True)
