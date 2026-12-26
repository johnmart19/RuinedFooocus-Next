"""A character's head as a 3D model of its own, joined to the body.

A 3D model sees the whole picture in 1024 pixels. A face in a full figure gets about 100 of
them and came out as a mask with sunken eyes, whichever model made it. So the head is cut
out, built once more from all 1024 pixels, and put in the place of the body's head.

Both are built from cuts of one picture with one camera, so the head's size, place and tilt
follow from the cuts. Only its depth is measured, on the surface both models show.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ruinedfooocus.features.generation import mesh_seam

HEAD = "rf.mesh_head"
# What a run is told about its picture: {"fov": degrees} or {"keep": a name for the fov}.
CAMERA = "_rf_mesh_camera"
SIZE = 1024  # What the models read.
PAD = 1.1  # The room around the figure they were trained with.
# Around a found face, in its own widths and heights: hair, ears and hats, and the neck.
BESIDE, ABOVE, BELOW = 1.3, 1.4, 0.2
# A head that fills this much of the figure's frame has its pixels already.
LARGE = 0.55
# The cut runs through the narrowest place this near the lower edge of the found face. Where
# hair hides the neck, just above that edge: under the chin, over a collar.
NEAR_NECK, CUT = 0.15, 0.05


@dataclass(frozen=True)
class Frame:
    """A square cut of the picture: its middle and side in pixels, seen with ``fov`` degrees."""

    x: float
    y: float
    side: float
    fov: float | None = None

    @property
    def distance(self):
        """Of the camera from the middle of the model, whose frame is 1 wide there."""
        return 0.5 / np.tan(np.radians(float(self.fov or 0)) / 2)

    def pixels(self, points):
        """Where 3D points (x right, y up, z to the camera) are in the picture."""
        near = self.distance / (self.distance - points[:, 2])
        return (
            self.x + points[:, 0] * near * self.side,
            self.y - points[:, 1] * near * self.side,
        )


def applies(template):
    """Whether this workflow takes the picture as it is for paint and knows its camera."""
    from ruinedfooocus.features.generation import comfy_templates

    try:
        nodes = comfy_templates.workflow(template).prompt.values()
    except Exception:  # Not runnable here: its own run will say why.
        return False
    kinds = {node["class_type"] for node in nodes}
    return {"Trellis2TextureGuide", "Pixal3DConditioning", "ImageCropToMask"} <= kinds


def frame_of(figure):
    """The square around a figure's mask, with the usual room."""
    ys, xs = np.nonzero(figure)
    left, right, top, bottom = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(right - left, bottom - top) * PAD
    return Frame((left + right) / 2, (top + bottom) / 2, float(side))


def cut(picture, figure, frame):
    """The square ``frame`` of the picture, everything but the figure black and transparent."""
    import cv2
    from PIL import Image

    half = frame.side / 2
    box = (frame.x - half, frame.y - half, frame.x + half, frame.y + half)

    def part(image):
        return image.transform((SIZE, SIZE), Image.Transform.EXTENT, box, Image.Resampling.BICUBIC)

    # Smooth before it is enlarged: its pixel steps became teeth along ears and hair. It
    # begins at the edge and goes inwards, so nothing of the ground comes along.
    soft = cv2.GaussianBlur(np.asarray(figure, np.float32), (0, 0), 1.5)
    mask = part(Image.fromarray(((soft * 2 - 1).clip(0, 1) * 255).round().astype(np.uint8)))
    colours = np.asarray(part(picture.convert("RGB")), np.float32)
    colours *= np.asarray(mask, np.float32)[..., None] / 255
    result = Image.fromarray(colours.round().astype(np.uint8))
    result.putalpha(mask)
    return result


def find_head(figure, faces):
    """(the head's mask, the height in pixels to cut at) for the largest face, or None: nobody
    looks out of the picture, or the head is large enough already."""
    import cv2

    if not len(faces) or not np.any(figure):
        return None
    left, top, right, bottom = (float(value) for value in faces[0][:4])
    wide, high = right - left, bottom - top
    height, width = figure.shape
    area = np.zeros_like(figure, bool)
    rows = slice(max(0, round(top - ABOVE * high)), min(height, round(bottom + BELOW * high)))
    columns = slice(max(0, round(left - BESIDE * wide)), min(width, round(right + BESIDE * wide)))
    area[rows, columns] = figure[rows, columns]
    # A raised hand beside the head is a piece of its own here.
    _count, pieces = cv2.connectedComponents(area.astype(np.uint8))
    face = pieces[
        max(0, round(top)) : round(bottom),
        max(0, round(left)) : round(right),
    ]
    face = face[face > 0]
    if not face.size:
        return None
    head = pieces == np.bincount(face.ravel()).argmax()
    if frame_of(head).side > LARGE * frame_of(figure).side:
        return None
    return head, _neck(head, left, right, bottom, high) or bottom - CUT * high


def _neck(head, left, right, bottom, high):
    """The row where the figure under the face is narrowest, or None: hair covers the neck."""
    rows = range(
        max(0, round(bottom - NEAR_NECK * high)),
        min(len(head), round(bottom + NEAR_NECK * high)),
    )
    found = []
    for row in rows:
        ends = np.flatnonzero(np.diff(np.r_[False, head[row], False].astype(np.int8)))
        shared = [
            (min(end, right) - max(start, left), end - start) for start, end in ends.reshape(-1, 2)
        ]
        if shared and max(shared)[0] > 0:
            found.append((max(shared)[1], row))
    if not found or min(found)[0] > 0.8 * (right - left):
        return None
    return float(min(found)[1])


def head_frame(head, body):
    """The head's frame, seen by the body's camera: a smaller part of the same view."""
    frame = frame_of(head)
    fov = 2 * np.degrees(np.arctan(np.tan(np.radians(body.fov) / 2) * frame.side / body.side))
    return Frame(frame.x, frame.y, frame.side, float(fov))


def use_camera(prompt, data):
    """The graph for a picture that is cut already: it is not cut again, and its camera is the
    given one, or the found one is kept for the head."""
    camera = data.get(CAMERA)
    if not camera:
        return
    crop = next((k for k, n in prompt.items() if n["class_type"] == "ImageCropToMask"), None)
    if crop is None:
        return
    picture = prompt[crop]["inputs"]["images"]
    if "keep" in camera:  # The body: most of its back is guessed. A head shows its hair.
        from ruinedfooocus.backends.comfy import mesh_nodes

        mesh_nodes.steady_paint(prompt)
    prompt["rf:figure"] = {
        "class_type": "InvertMask",
        "inputs": {"mask": [picture[0], 1]},  # LoadImage gives what is transparent.
    }
    for node in prompt.values():
        for name, value in node["inputs"].items():
            if value == [crop, 0]:
                node["inputs"][name] = list(picture)
            elif value == [crop, 1]:
                node["inputs"][name] = ["rf:figure", 0]
    for node in list(prompt.values()):
        if node["class_type"] != "Pixal3DConditioning":
            continue
        if "fov" in camera:
            node["inputs"]["camera_angle_x"] = camera["fov"]
        else:
            prompt["rf:fov"] = {
                "class_type": "RFKeepNumber",
                "inputs": {"value": node["inputs"]["camera_angle_x"], "name": camera["keep"]},
            }
            node["inputs"]["camera_angle_x"] = ["rf:fov", 0]


@dataclass
class Part:
    """One mesh with its own material, as arrays."""

    points: np.ndarray
    normals: np.ndarray
    places: np.ndarray  # In the texture.
    faces: np.ndarray
    material: dict
    images: list  # [(bytes, type)] in the order the material's textures name them.

    def only(self, kept):
        faces = self.faces[kept]
        used, index = np.unique(faces, return_inverse=True)
        return Part(
            self.points[used],
            self.normals[used],
            self.places[used],
            index.reshape(faces.shape).astype(np.uint32),
            self.material,
            self.images,
        )


_COLUMNS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}


def _texture_slots(material):
    """The texture references of a glTF material, to be numbered anew."""
    pbr = material.get("pbrMetallicRoughness") or {}
    named = [pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture")]
    named += [material.get(f"{kind}Texture") for kind in ("normal", "occlusion", "emissive")]
    return [slot for slot in named if slot]


def read_part(path):
    """The one mesh of a GLB as ComfyUI writes it; ValueError for another layout."""
    import copy

    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb

    read = _read_glb(Path(path).read_bytes())
    if read is None:
        raise ValueError("Not a GLB file.")
    document, binary = read
    meshes = document.get("meshes") or []
    if len(meshes) != 1 or len(meshes[0]["primitives"]) != 1:
        raise ValueError("The 3D model has more than one mesh.")
    given = meshes[0]["primitives"][0]

    def view(index):
        one = document["bufferViews"][index]
        start = one.get("byteOffset", 0)
        return binary[start : start + one["byteLength"]]

    def array(index):
        one = document["accessors"][index]
        kind = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[one["componentType"]]
        columns = _COLUMNS[one["type"]]
        start = one.get("byteOffset", 0)
        values = np.frombuffer(view(one["bufferView"]), kind, one["count"] * columns, start)
        return values.reshape(-1, columns) if columns > 1 else values

    names = given["attributes"]
    material = copy.deepcopy(document["materials"][given["material"]])
    images = []
    for slot in _texture_slots(material):
        image = document["images"][document["textures"][slot["index"]]["source"]]
        found = (bytes(view(image["bufferView"])), image["mimeType"])
        if found not in images:
            images.append(found)
        slot["index"] = images.index(found)
    return Part(
        array(names["POSITION"]).copy(),
        array(names["NORMAL"]).copy(),
        array(names["TEXCOORD_0"]).copy(),
        array(given["indices"]).astype(np.uint32).reshape(-1, 3),
        material,
        images,
    )


def write_parts(path, parts):
    """One GLB of several meshes, each with its own textures."""
    import copy

    from ruinedfooocus.features.generation.mesh_tools_pipeline import _write_glb

    binary = bytearray()
    document = {
        "asset": {"version": "2.0", "generator": "RuinedFooocus"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(parts)))}],
        "samplers": [{"magFilter": 9729, "minFilter": 9729, "wrapS": 33071, "wrapT": 33071}],
    }
    lists = ("nodes", "meshes", "materials", "textures", "images", "accessors", "bufferViews")
    document |= {name: [] for name in lists}

    def add(name, value):
        document[name].append(value)
        return len(document[name]) - 1

    def view(data, **more):
        binary.extend(b"\0" * (-len(binary) % 4))
        start = len(binary)
        binary.extend(data)
        return add("bufferViews", dict(buffer=0, byteOffset=start, byteLength=len(data), **more))

    def accessor(array, kind, component, target, **more):
        where = view(array.tobytes(), target=target)
        count = len(array)
        return add(
            "accessors",
            dict(bufferView=where, componentType=component, count=count, type=kind, **more),
        )

    for name, part in parts.items():
        points = part.points.astype("<f4")
        low, high = points.min(0).tolist(), points.max(0).tolist()
        attributes = {
            "POSITION": accessor(points, "VEC3", 5126, 34962, min=low, max=high),
            "NORMAL": accessor(part.normals.astype("<f4"), "VEC3", 5126, 34962),
            "TEXCOORD_0": accessor(part.places.astype("<f4"), "VEC2", 5126, 34962),
        }
        indices = accessor(part.faces.astype("<u4").reshape(-1), "SCALAR", 5125, 34963)
        first = len(document["textures"])
        for data, kind in part.images:
            source = add("images", {"bufferView": view(data), "mimeType": kind})
            add("textures", {"source": source, "sampler": 0})
        material = copy.deepcopy(part.material)
        for slot in _texture_slots(material):
            slot["index"] += first
        primitive = dict(
            attributes=attributes, indices=indices, mode=4, material=add("materials", material)
        )
        mesh = add("meshes", {"name": name, "primitives": [primitive]})
        add("nodes", {"name": name, "mesh": mesh})
    document["buffers"] = [{"byteLength": len(binary)}]
    _write_glb(Path(path), document, bytes(binary))


def pose(head, body, depth):
    """(size, rotation, place) of the head's model in the body's, at ``depth`` towards the
    camera. The head's camera looked straight at it: so it faces along the body camera's ray."""
    near = (body.distance - depth) / body.distance
    place = np.array(
        [
            (head.x - body.x) / body.side * near,
            (body.y - head.y) / body.side * near,
            depth,
        ]
    )
    towards = np.array([-place[0], -place[1], body.distance - depth])
    towards /= np.linalg.norm(towards)
    right = np.cross([0.0, 1.0, 0.0], towards)
    right /= np.linalg.norm(right)
    turned = np.stack([right, np.cross(towards, right), towards], 1)
    return head.side / body.side * near, turned, place


def _surface(points, body, cell):
    """The points nearest to the camera, one for each ``cell`` pixels of the picture."""
    seen = np.stack(body.pixels(points), 1)
    places = np.floor(seen / cell).astype(np.int64)
    order = np.lexsort((-points[:, 2], places[:, 1], places[:, 0]))
    places = places[order]
    first = np.r_[True, np.any(places[1:] != places[:-1], axis=1)]
    return seen[order][first], points[order][first, 2]


def find_depth(head_points, body_points, head, body, area):
    """(depth, what is left over) at which both models show the same surface."""
    from scipy.spatial import KDTree

    cell = head.side / 160
    seen, depths = _surface(body_points, body, cell)
    x, y = (np.clip(seen[:, k].astype(int), 0, area.shape[1 - k] - 1) for k in (0, 1))
    seen, depths = seen[area[y, x]], depths[area[y, x]]
    if len(seen) < 50:
        raise ValueError("The body has no head at this place.")

    def left_over(depth):
        size, turned, place = pose(head, body, depth)
        own, own_depths = _surface(size * head_points @ turned.T + place, body, cell)
        away, nearest = KDTree(own).query(seen)
        near = away < 1.6 * cell
        if near.mean() < 0.3:
            return np.inf
        return float(np.median(np.abs(own_depths[nearest[near]] - depths[near])))

    best = min(np.linspace(-0.45, 0.45, 37), key=left_over)
    best = min(np.linspace(best - 0.025, best + 0.025, 21), key=left_over)
    return float(best), left_over(best)


def _pieces(part):
    """The number of the piece each face belongs to. By place: a texture's seam doubles the
    points, and judged by them the eyes were loose scraps."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    _, index = np.unique(np.round(part.points * 2e5).astype(np.int64), axis=0, return_inverse=True)
    faces = index.reshape(-1)[part.faces]
    count = int(index.max()) + 1
    edges = np.vstack([faces[:, :2], faces[:, 1:]])
    graph = coo_matrix((np.ones(len(edges), np.int8), (edges[:, 0], edges[:, 1])), (count, count))
    return connected_components(graph, directed=False)[1][faces[:, 0]]


def _colours(part):
    """(the base colour texture as an array, the colour at each point)"""
    from io import BytesIO

    from PIL import Image

    slot = part.material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    with Image.open(BytesIO(part.images[slot][0])) as image:
        texture = np.asarray(image.convert("RGB")).copy()
    height, width = texture.shape[:2]
    column = np.clip((part.places[:, 0] * width).astype(int), 0, width - 1)
    row = np.clip((part.places[:, 1] * height).astype(int), 0, height - 1)
    return texture, texture[row, column].astype(np.float32)


# The body's colours change this far below the cut, in head sizes, and are compared this near.
# Above it they change as far as the head's hair takes them on.
FADE, NEAR, UP = 0.5, 0.07, 0.45
# Another material lies there (a collar under white hair): nothing to match.
OTHER = 90


def match_behind(trunk, top, body, head, cut_at, middle):
    """Fade the head's colour into the body below the cut, where the picture does not show
    it: both models guess the back of long hair."""
    from scipy.spatial import KDTree

    from ruinedfooocus.backends.comfy import uv_raster

    size = np.ptp(top.points, axis=0).max()
    texture, own = _colours(trunk)
    _texture, wanted = _colours(top)
    rows = [(body.pixels(part.points)[1] - cut_at) / head.side for part in (trunk, top)]
    seam = [
        (np.abs(row) < NEAR) & (part.points[:, 2] < middle)
        for row, part in zip(rows, (trunk, top), strict=True)
    ]
    if min(seam[0].sum(), seam[1].sum()) < 200:
        return False
    points = trunk.points[seam[0]]
    count = 48
    away, nearest = KDTree(top.points[seam[1]]).query(points, count)
    nearest = np.asarray(nearest)
    change = wanted[seam[1]][nearest].mean(1)
    _away, nearest = KDTree(points).query(points, count)
    change -= own[seam[0]][nearest].mean(1)
    kept = (np.linalg.norm(change, axis=1) < OTHER) & (away[:, 0] < 0.2 * size)
    if kept.sum() < 200:
        return False
    points = points[kept]
    # One change of colour for all of it: a light strand, matched on its own, became a patch.
    change = np.median(change[kept], axis=0)

    # From above the seam's points say which strand it is; nothing of the front is changed.
    share = np.clip(1 - rows[0] / FADE, 0, 1) * (rows[0] > -UP)
    share *= np.clip((middle - trunk.points[:, 2]) / (0.15 * size), 0, 1)
    share = share * share * (3 - 2 * share)
    near = np.flatnonzero(share > 0)
    if not near.size:
        return False
    away, nearest = KDTree(points[:, ::2]).query(trunk.points[near][:, ::2], 8)
    share[near] *= np.clip(2 - away[:, 0] / (0.1 * size), 0, 1)
    moved = change[None] * share[:, None]

    faces = trunk.faces[(share[trunk.faces] > 0).any(1)]
    if texture.shape[0] != texture.shape[1] or not len(faces):
        return False
    face, weights, covered = (
        values.numpy()
        for values in uv_raster.rasterize(faces, trunk.places, len(texture), device="cpu")
    )
    added = np.zeros(texture.shape, np.float32)
    added[covered] = (moved[faces[face[covered]]] * weights[covered][..., None]).sum(1)
    texture = np.clip(texture + added, 0, 255).round().astype(np.uint8)
    _repaint(trunk, mesh_seam.past_edges(texture, covered))
    return True


def _repaint(part, texture):
    import cv2

    done, data = cv2.imencode(".png", texture[..., ::-1])
    if not done:
        raise ValueError("The colours could not be written.")
    slot = part.material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    part.images = list(part.images)
    part.images[slot] = (data.tobytes(), "image/png")


def below(points, body, line):
    """How far points are below a line of the picture: its sign, linear in space (the line and
    the camera make a plane)."""
    return points[:, 1] * -body.distance * body.side + (body.y - line) * (
        body.distance - points[:, 2]
    )


def meet_behind(trunk, top, body, head, cut_at, depth):
    """Long hair goes on over the cut without a step: colour first, then the head's surface."""
    match_behind(trunk, top, body, head, cut_at, depth)
    rows = [(body.pixels(part.points)[1] - cut_at) / head.side for part in (top, trunk)]
    textures = [_colours(part)[0] for part in (top, trunk)]
    near = np.abs(rows[0]) < mesh_seam.BAND
    if not near.any():
        return
    ends = np.percentile(top.points[near][:, [0, 2]], (2, 98), axis=0)
    size = np.ptp(top.points, axis=0).max()
    found = mesh_seam.take_on(top, trunk, rows, textures, tuple(ends.mean(0)), size)
    if found is not None:
        top.points, top.normals, texture = found
        _repaint(top, texture)


def join(body_path, head_path, body, head, area, cut_at, target):
    """Write ``target``: the body without its head, and the head in its place. Returns what
    is left over between both surfaces, as a share of the figure."""
    import cv2

    trunk, top = read_part(body_path), read_part(head_path)
    depth, rest = find_depth(top.points, trunk.points, head, body, area)
    size, turned, place = pose(head, body, depth)
    top.points = (size * top.points @ turned.T + place).astype(np.float32)
    top.normals = (top.normals @ turned.T).astype(np.float32)
    over = head.side * 0.012  # Both reach a little past the cut: no gap.

    try:
        meet_behind(trunk, top, body, head, cut_at, depth)
    except Exception as error:  # A line in the hair is better than the first face.
        print(f"[3D] The back was not matched: {error}", flush=True)
    # Through the triangles: cut around them, the edge had teeth.
    trunk, _ = mesh_seam.split(trunk, below(trunk.points, body, cut_at - over))
    for line in (cut_at - over, cut_at + over):
        top, _ = mesh_seam.split(top, below(top.points, body, line))

    middle = trunk.points[trunk.faces].mean(1)
    x, y = body.pixels(middle)
    # Only the head itself: over the shoulders the area can reach a raised arm.
    above = area.astype(np.uint8)
    above[max(0, round(cut_at)) :] = 0
    _count, parts, sizes, _middles = cv2.connectedComponentsWithStats(above)
    above = (parts == 1 + sizes[1:, cv2.CC_STAT_AREA].argmax()).astype(np.uint8)
    grown = 2 * round(head.side * 0.05) + 1
    around = cv2.dilate(above, np.ones((grown, grown), np.uint8)) > 0
    row, column = (
        np.clip(values.astype(int), 0, limit - 1)
        for values, limit in zip((y, x), area.shape, strict=True)
    )
    low, high = top.points[:, 2].min(), top.points[:, 2].max()
    room = np.ptp(top.points, axis=0).max() * 0.35  # The body's own hair reached further back.
    replaced = (
        around[row, column]
        & (y < cut_at - over)
        & (middle[:, 2] > low - room)
        & (middle[:, 2] < high + room)
    )
    x, y = body.pixels(top.points[top.faces].mean(1))
    # Past the cut only the neck and hair go on: the shoulder that begins there hung in the air.
    line = area[int(np.clip(round(cut_at) - 1, 0, len(area) - 1))]
    line = np.convolve(line, np.ones(2 * round(over) + 1), "same") > 0
    goes_on = line[np.clip(x.astype(int), 0, len(line) - 1)]
    top = top.only((y < cut_at - over) | (goes_on & (y < cut_at + over)))
    # Without scraps: what was cut off the shoulders hardly reaches above the cut.
    pieces = _pieces(top)
    _x, y = body.pixels(top.points[top.faces[:, 0]])
    highest = np.full(pieces.max() + 1, np.inf)
    np.minimum.at(highest, pieces, y)
    large = np.bincount(pieces) > 0.002 * len(pieces)
    top = top.only((large & (highest < cut_at - 0.15 * head.side))[pieces])
    trunk = trunk.only(~replaced)
    write_parts(target, {"body": trunk, "head": top})
    return rest
