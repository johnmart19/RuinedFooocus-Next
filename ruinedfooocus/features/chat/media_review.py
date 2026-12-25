"""A picture of a video or 3D result, so the chat model can review it.

A video becomes three of its frames side by side (start, middle, end); a 3D model
becomes four views (front, right, back, above) drawn on the CPU from the file's
own triangles, colours and base-colour texture. No GPU, no extra package: RF
already reads glTF/GLB (core.mesh_export) and video (PyAV).
"""

from pathlib import Path

VIDEO_SUFFIXES = (".mp4", ".webm", ".mov", ".mkv", ".avi")
MESH_SUFFIXES = (".glb", ".gltf")
VIEW = 384  # Pixels per side of one view or frame.
MAX_SAMPLES = 3_000_000


def note(picture):
    """What a reviewer should know about a preview picture ("" for other pictures)."""
    from PIL import Image

    try:
        with Image.open(picture) as image:
            return str(image.info.get("rf-note") or "")[:400]
    except OSError:
        return ""


def _textured(path):
    from ruinedfooocus.core import mesh_export

    document = mesh_export.read(path)
    return any(
        primitive.colors is not None
        or (
            primitive.material is not None
            and primitive.material < len(document.materials)
            and document.materials[primitive.material].base_image is not None
        )
        for primitive in document.primitives
    )


def preview(path, folder):
    """The PNG picture of ``path`` saved in ``folder``; ValueError when the file is
    neither a video nor a glTF/GLB model."""
    from PIL.PngImagePlugin import PngInfo

    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        image = video_strip(path)
        about = "An automatic preview of the finished video: three moments, left to right."
    elif suffix in MESH_SUFFIXES:
        image = mesh_views(path)
        about = (
            "An automatic preview: the one finished 3D model seen from the front, right, back "
            "and top."
        )
        if not _textured(path):
            # Qwen4 called the grey clay a fault and built the same chair again.
            about += (
                " The 3D model used makes shapes only, without colours or textures: grey is "
                "correct, judge the shape."
            )
    else:
        raise ValueError("Only a video or a glTF/GLB 3D model can be shown for review.")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / f"{path.stem}-review.png"
    facts = PngInfo()
    facts.add_text("rf-note", about)
    image.save(out, pnginfo=facts)
    return out


def video_strip(path, count=3):
    """Frames at 10%, 50% and 90% of a video, side by side."""
    import av
    from PIL import Image

    from ruinedfooocus.core.media_files import upright_image

    # Counted first, so that only the frames shown are kept: a whole clip fills gigabytes.
    # Packets are counted, which needs no decoding; a clip may show a frame less than it has.
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError("This file has no video track.")
        total = sum(1 for packet in container.demux(video=0) if packet.size)
    places = [min(total - 1, int(total * f)) for f in (0.1, 0.5, 0.9)][:count]
    kept, last = {}, None
    with av.open(str(path)) as container:
        for index, last in enumerate(container.decode(video=0)):
            if index in places:
                kept[index] = upright_image(last)
        if last is None:
            raise ValueError("The video has no frames.")
        picks = [kept.get(place) or upright_image(last) for place in places]
    scale = VIEW / max(picks[0].size)
    size = (max(1, int(picks[0].width * scale)), max(1, int(picks[0].height * scale)))
    strip = Image.new("RGB", (size[0] * len(picks) + 8 * (len(picks) - 1), size[1]), (24, 24, 24))
    for index, frame in enumerate(picks):
        strip.paste(frame.convert("RGB").resize(size), (index * (size[0] + 8), 0))
    return strip


def _face_colors(document, primitive, faces, samples_bary):
    """RGB per sample: the base-colour texture at the sample's UV, else vertex
    colours, else the material colour."""
    import io

    import numpy as np
    from PIL import Image

    material = (
        document.materials[primitive.material]
        if primitive.material is not None and primitive.material < len(document.materials)
        else None
    )
    base = np.array((material.base_color if material else (0.8, 0.8, 0.8, 1.0))[:3])
    if material is not None and material.base_image is not None and primitive.uvs is not None:
        data, _mime = document.images[material.base_image]
        texture = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float64) / 255
        uv = np.einsum("nk,nkd->nd", samples_bary, primitive.uvs[faces])
        h, w = texture.shape[:2]
        x = np.clip((uv[:, 0] % 1.0) * (w - 1), 0, w - 1).astype(np.int64)
        y = np.clip((uv[:, 1] % 1.0) * (h - 1), 0, h - 1).astype(np.int64)
        return texture[y, x] * base
    if primitive.colors is not None:
        colors = primitive.colors[:, :3]
        return np.einsum("nk,nkd->nd", samples_bary, colors[faces]) * base
    # An untextured model (Hunyuan3D's shape stage) in a light clay tone of its tint.
    clay = 0.8 * base / max(float(base.max()), 1e-6)
    return np.broadcast_to(clay, (len(faces), 3))


def _fill_gaps(image, depth, passes=2):
    """An (H, W, 3) picture whose empty pixels between drawn ones take the nearest
    neighbour's colour: random samples leave single-pixel gaps on a surface."""
    import numpy as np

    picture = image.reshape(VIEW, VIEW, 3).copy()
    depth = depth.reshape(VIEW, VIEW).copy()
    for _ in range(passes):
        empty = ~np.isfinite(depth)
        best_depth = np.full_like(depth, -np.inf)
        best_color = picture.copy()
        filled = np.zeros_like(empty)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if not (dy or dx):
                    continue
                shifted = np.roll(np.roll(depth, dy, axis=0), dx, axis=1)
                color = np.roll(np.roll(picture, dy, axis=0), dx, axis=1)
                better = empty & (shifted > best_depth)
                best_depth[better] = shifted[better]
                best_color[better] = color[better]
                filled |= better
        # Only a gap: at least 5 of the 8 neighbours are drawn (not the outline).
        drawn = sum(
            np.roll(np.roll(np.isfinite(depth), dy, axis=0), dx, axis=1)
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
            if dy or dx
        )
        gap = filled & (drawn >= 5)
        picture[gap] = best_color[gap]
        depth[gap] = best_depth[gap]
    return picture


def mesh_views(path):
    """Front, right, back and above views of a glTF/GLB model, lit from the viewer."""
    import numpy as np
    from PIL import Image

    from ruinedfooocus.core import mesh_export

    document = mesh_export.read(path)
    triangles, colors = [], []
    if not sum(len(p.faces) for p in document.primitives):
        raise ValueError("The 3D model has no triangles.")
    rng = np.random.default_rng(0)
    every = np.concatenate([np.asarray(p.positions, dtype=np.float64) for p in document.primitives])
    middle = (every.max(axis=0) + every.min(axis=0)) / 2
    reach = max(float(np.linalg.norm(every - middle, axis=1).max()), 1e-9)
    # Samples per triangle by its area in pixels (a view spans about 0.96 of the
    # picture across the model's diameter), so a big triangle of a low-poly model
    # is covered as well as a dense scan; at most MAX_SAMPLES in all.
    pixel_area = (0.48 * VIEW / reach) ** 2
    shapes = []
    for primitive in document.primitives:
        faces = np.asarray(primitive.faces, dtype=np.int64)
        if not len(faces):
            continue
        corners = np.asarray(primitive.positions, dtype=np.float64)[faces]  # (F, 3, 3)
        area = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        shapes.append((primitive, faces, corners, area * pixel_area * 3.0))
    wanted = sum(float(np.ceil(np.maximum(w, 1)).sum()) for *_, w in shapes)
    thin = min(1.0, MAX_SAMPLES / max(wanted, 1.0))
    for primitive, faces, corners, want in shapes:
        counts = np.clip(np.ceil(want * thin), 1, 20000).astype(np.int64)
        index = np.repeat(np.arange(len(faces)), counts)
        bary = rng.dirichlet((1.0, 1.0, 1.0), size=len(index))
        first = np.concatenate(([0], np.cumsum(counts)[:-1]))
        bary[first] = 1 / 3  # The centroid of every triangle.
        corners_rep = corners[index]
        points = np.einsum("nk,nkd->nd", bary, corners_rep)
        normal = np.cross(
            corners_rep[:, 1] - corners_rep[:, 0], corners_rep[:, 2] - corners_rep[:, 0]
        )
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
        triangles.append((points, normal))
        colors.append(_face_colors(document, primitive, faces[index], bary))
    points = np.concatenate([t[0] for t in triangles])
    normals = np.concatenate([t[1] for t in triangles])
    colors = np.clip(np.concatenate(colors), 0, 1)
    center = (points.max(axis=0) + points.min(axis=0)) / 2
    points = points - center
    # The farthest point from the centre: every rotated view fits the picture.
    radius = max(float(np.linalg.norm(points, axis=1).max()), 1e-9)

    def rotation(yaw, pitch):
        cy, sy, cp, sp = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return rx @ ry

    views = []
    for yaw, pitch in ((0, 0), (-np.pi / 2, 0), (np.pi, 0), (0, np.pi / 2.5)):
        turn = rotation(yaw, pitch)
        p = points @ turn.T
        n = normals @ turn.T
        # Two-sided Lambert light from the camera, plus ambient.
        shade = 0.35 + 0.65 * np.abs(n[:, 2])
        x = ((p[:, 0] / radius) * 0.48 + 0.5) * (VIEW - 1)
        y = ((-p[:, 1] / radius) * 0.48 + 0.5) * (VIEW - 1)
        column, row = np.round(x).astype(np.int64), np.round(y).astype(np.int64)
        inside = (column >= 0) & (column < VIEW) & (row >= 0) & (row < VIEW)
        pixel = np.where(inside, row * VIEW + column, -1)
        depth = np.where(inside, p[:, 2], -np.inf)
        # The nearest sample (largest z, the camera looks down -z) wins each pixel.
        order = np.lexsort((-depth, pixel))
        first = np.ones(len(order), dtype=bool)
        first[1:] = pixel[order][1:] != pixel[order][:-1]
        winners = order[first]
        winners = winners[pixel[winners] >= 0]
        image = np.full((VIEW * VIEW, 3), 0.12)
        image[pixel[winners]] = colors[winners] * shade[winners, None]
        nearest = np.full(VIEW * VIEW, -np.inf)
        nearest[pixel[winners]] = depth[winners]
        views.append(Image.fromarray((_fill_gaps(image, nearest) * 255).astype(np.uint8)))
    grid = Image.new("RGB", (VIEW * 2 + 8, VIEW * 2 + 8), (24, 24, 24))
    for index, view in enumerate(views):
        grid.paste(view, ((index % 2) * (VIEW + 8), (index // 2) * (VIEW + 8)))
    return grid
