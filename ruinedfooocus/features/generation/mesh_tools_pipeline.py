"""The Editor's GPU mesh tools for a 3D result: decimate, unwrap UVs, render.

They run as queued jobs on ComfyUI's own mesh nodes (``DecimateMesh``,
``UnwrapMesh``, ``RenderMesh``), which compute on ComfyUI's torch device: the GPU.
Sculta, a CPU program, is the fallback: when ComfyUI has no GPU, or the GPU run
fails (out of memory, a node missing after an update). Without Sculta installed,
ComfyUI's nodes run on the CPU instead.
"""

import logging
from pathlib import Path

# The job field naming the tool, and the Editor value that selects it.
KEY = "mesh_tool"
ENGINE_KEY = "mesh_tool_engine"
# Why a GPU run fell back to the CPU, and what that dropped (saved with the result).
NOTE_KEY = "mesh_tool_note"
PREFIX = "mesh:"
GROUP = "mesh_tools"
TOOLS = ("decimate", "unwrap", "render", "face", "paint", "rig")
# Render views as cameras around the mesh: (yaw, pitch) from the front.
VIEWS = {
    "front": (0.0, 0.0),
    "right": (90.0, 0.0),
    "back": (180.0, 0.0),
    "left": (270.0, 0.0),
    "top": (0.0, 89.0),
    "iso": (45.0, 30.0),
}
RESOLUTIONS = ("1024", "2048", "4096")
MATERIALS_NOTE = (
    "This model has several materials. Only the textures of the first one were kept, on every part."
)
# What Sculta can do in place of ComfyUI's nodes.
SCULTA_TOOLS = ("decimate", "unwrap", "render")
SHADING = {"texture": "auto", "clay": "solid", "normal": "normal", "depth": "depth"}
# Get3DComponents accepts these mesh formats. The percentage control also
# needs a triangle count, which mesh_triangles can read only for GLB, OBJ and STL.
MESH_SUFFIXES = (".glb", ".obj", ".stl", ".gltf")


def source_suffixes(name):
    if name in ("face", "paint", "rig"):
        return (".glb",)
    return (".glb", ".obj", ".stl") if name == "decimate" else MESH_SUFFIXES


log = logging.getLogger(__name__)


def tool(name) -> str | None:
    """The tool of an Editor value such as ``mesh:decimate``."""
    name = str(name or "")
    value = name.removeprefix(PREFIX) if name.startswith(PREFIX) else None
    return value if value in TOOLS else None


def options(gen_data) -> dict:
    raw = (gen_data.get("comfy_template_options") or {}).get(GROUP) or {}
    return {key: value for key, value in raw.items() if value is not None and value != ""}


def _number(values, name, default, low, high, cast=float):
    try:
        value = cast(values.get(name, default))
    except (TypeError, ValueError):
        value = default
    return min(max(value, low), high)


def mesh_triangles(path) -> int | None:
    """Triangles in a GLB, binary/ASCII STL or OBJ, read without loading the mesh."""
    import struct

    from ruinedfooocus.backends.sculta import runner

    path = Path(path)
    suffix = path.suffix.lower()
    try:
        if suffix == ".glb":
            return runner.glb_triangles(path)
        if suffix == ".stl":
            with path.open("rb") as f:
                head = f.read(84)
                if len(head) == 84:
                    count = struct.unpack("<I", head[80:84])[0]
                    if 84 + count * 50 == path.stat().st_size:
                        return count
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                return sum(1 for line in f if line.lstrip().startswith("facet"))
        if suffix == ".obj":
            total = 0
            with path.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.startswith("f "):
                        total += max(len(line.split()) - 3, 0)
            return total
    except (OSError, struct.error):
        return None
    return None


def gpu_device():
    """ComfyUI's torch device when it is a GPU, else None (CPU mode or no GPU)."""
    try:
        import comfy.model_management

        device = comfy.model_management.get_torch_device()
    except Exception:  # ComfyUI not loaded: no GPU to use.
        return None
    return None if getattr(device, "type", "cpu") == "cpu" else device


def _node(prompt, key, class_type, **inputs):
    prompt[key] = {"class_type": class_type, "inputs": inputs}
    return [key, 0]


def _bool(values, name, default):
    value = values.get(name, default)
    return value if isinstance(value, bool) else str(value).lower() in ("1", "true", "yes", "on")


def graph(
    name, model_file, values, triangles=None, textured=None, *, pbr_constants=(None, None)
) -> tuple[dict, list[str]]:
    """The ComfyUI prompt for a tool on the staged model file, and its output nodes.

    Decimate and Unwrap keep the model's look: the textured original is rendered from
    cameras all around and baked onto the new UV layout, and its surface detail is
    baked into a normal map and ambient occlusion, as a game-ready asset is made.
    ``textured``: the source's colours to keep ("pbr", "texture", "vertex" or None)."""
    prompt = {}
    _node(
        prompt,
        "load",
        "Load3DAdvanced",
        model_file=model_file,
        viewport_state="",
        width=1024,
        height=1024,
    )
    original = _node(prompt, "mesh", "Get3DComponents", model_3d=["load", 0])
    if name in ("decimate", "unwrap"):
        return _optimized(prompt, name, original, values, triangles, textured, pbr_constants)
    if name == "render":
        return _render(prompt, original, values)
    raise ValueError(f"Unknown mesh tool: {name}")


def _gray_hex(level: int) -> int:
    clamped = min(max(int(level), 0), 255)
    return (clamped << 16) | (clamped << 8) | clamped


def _optimized(prompt, name, original, values, triangles, textured, pbr_constants=(None, None)):
    resolution = str(values.get("resolution") or "2048")
    resolution = int(resolution if resolution in RESOLUTIONS else "2048")
    baking = _bool(values, "bake", True)
    default_crease = 180.0 if baking else 35.0
    crease_angle = _number(values, "crease_angle", default_crease, 0.0, 180.0)
    mesh = original
    if name == "decimate":
        # Image-to-3D meshes arrive unwelded and with small holes: mend them first.
        mesh = _node(prompt, "weld", "WeldVertices", mesh=mesh, epsilon_rel=1e-5, epsilon_abs=0.0)
        mesh = _node(
            prompt,
            "holes",
            "FillHoles",
            mesh=mesh,
            max_perimeter=0.03,
            weld_epsilon_rel=1e-5,
            max_vertices=16,
            fill_chains=False,
        )
        if _bool(values, "repair", False):
            # One closed surface from a broken (non-manifold, self-intersecting) mesh.
            mesh = _node(
                prompt,
                "remesh",
                "RemeshMesh",
                mesh=mesh,
                resolution=512,
                sign_mode="solid",
                **{"sign_mode.fill": 20.0, "sign_mode.qef": False},
                band=1.0,
                project_back=0.0,
                fix_poles=False,
                smooth_iters=0,
                drop_small_components=0.01,
                precluster_max_verts=20_000_000,
            )
        explicit_target = int(_number(values, "target_triangles", 0, 0, 50_000_000, int))
        if explicit_target > 0:
            target = max(min(explicit_target, triangles) if triangles else explicit_target, 4)
        else:
            percent = _number(values, "percent", 25, 1, 99)
            target = max(int((triangles or 0) * percent / 100), 4) if triangles else 0
        if not target:
            raise ValueError("The mesh's triangle count could not be read.")
        mesh = _node(
            prompt,
            "tool",
            "DecimateMesh",
            mesh=mesh,
            target_face_count=target,
            placement_mode="midpoint",
        )
    padding = int(_number(values, "padding", 2, 0, 16, int))
    low = _node(
        prompt,
        "unwrap",
        "UnwrapMesh",
        mesh=mesh,
        segmenter="pec",
        resolution=resolution,
        padding=padding,
        weld_distance=0.0002,
    )
    if not baking:
        return _saved(prompt, low, crease_angle=crease_angle)
    # Cameras all around the original (eight around it, one above, one below).
    cameras = _node(
        prompt,
        "cameras",
        "CreateCameraOrbit",
        camera_info=original,
        count=8,
        yaw=360.0,
        pitch=0.0,
        poles="top and bottom",
        start_yaw=0.0,
        start_pitch=0.0,
    )
    view = min(resolution, 2048)
    # Metallic, roughness and ambient occlusion carry little fine detail: baking them at
    # 1024 (AO with 32 rays) cut a 142k-triangle optimize on the GPU from 331 s to
    # about 110 s, with colour and normals still at full resolution.
    detail = min(resolution, 1024)

    def bake(key, texture=None, size=None):
        """The original seen from every camera (its own texture, or ``texture`` laid
        on its UVs), projected onto the new layout."""
        size = size or resolution
        extra = {"texture": texture} if texture is not None else {}
        _node(
            prompt,
            f"views_{key}",
            "RenderMesh",
            mesh=original,
            mode="auto",
            width=min(view, size),
            height=min(view, size),
            background="#000000",
            camera_info=cameras,
            **extra,
        )
        return _node(
            prompt,
            f"bake_{key}",
            "BakeTextureFromViews",
            mesh=low,
            images=[f"views_{key}", 0],
            camera_info=cameras,
            resolution=size,
            blend_exponent=4.0,
            fill_unseen=True,
            mask=[f"views_{key}", 1],
        )

    const_metal, const_rough = pbr_constants if pbr_constants else (None, None)
    if textured == "pbr":
        base = bake("color")
        # Bake metallic/roughness across views only when the channel actually varies;
        # constant channels (common on stylized/anime models) become a tiny flat image.
        if const_metal is None or const_rough is None:
            _node(prompt, "maps", "MeshTextureToImage", mesh=original)
        if const_metal is not None:
            metallic = _node(
                prompt,
                "metallic",
                "EmptyImage",
                width=64,
                height=64,
                batch_size=1,
                color=_gray_hex(const_metal),
            )
        else:
            metallic = bake("metallic", ["maps", 1], detail)
        if const_rough is not None:
            roughness = _node(
                prompt,
                "roughness",
                "EmptyImage",
                width=64,
                height=64,
                batch_size=1,
                color=_gray_hex(const_rough),
            )
        else:
            roughness = bake("roughness", ["maps", 2], detail)
    else:
        if textured in ("texture", "vertex"):
            base = bake("color")
        else:
            # No colours to keep: a light neutral base under the baked detail.
            base = _node(
                prompt,
                "base",
                "EmptyImage",
                width=resolution,
                height=resolution,
                batch_size=1,
                color=0xC8C8C8,
            )
        metallic = _node(
            prompt, "metallic", "EmptyImage", width=64, height=64, batch_size=1, color=0x000000
        )
        roughness = _node(
            prompt,
            "roughness",
            "EmptyImage",
            width=64,
            height=64,
            batch_size=1,
            color=0xB4B4B4,
        )
    normal_map = _node(
        prompt,
        "bake_normals",
        "BakeNormalMapFromMesh",
        low_poly=low,
        high_poly=original,
        resolution=resolution,
        cage_distance=0.05,
        ignore_backfaces=True,
    )
    occlusion = _node(
        prompt,
        "bake_ao",
        "BakeAmbientOcclusion",
        low_poly=low,
        high_poly=original,
        resolution=detail,
        samples=32,
        max_distance=0.5,
        strength=1.0,
        bias=0.01,
    )
    textured_mesh = _node(
        prompt,
        "apply",
        "ApplyTextureToMesh",
        mesh=low,
        base_color=base,
        metallic=metallic,
        roughness=roughness,
        occlusion=occlusion,
        normal_map=normal_map,
    )
    return _saved(prompt, textured_mesh, crease_angle=crease_angle)


def _render(prompt, original, values):
    view = str(values.get("view") or "quad")
    size = int(_number(values, "size", 2048, 256, 4096, int)) // 8 * 8
    if view == "quad":
        # Front, right, back, left: one turn, stitched 2 x 2 afterwards.
        orbit = {"count": 4, "yaw": 360.0, "pitch": 0.0, "start_yaw": 0.0, "start_pitch": 0.0}
        size = max(size // 2 // 8 * 8, 64)
    else:
        yaw, pitch = VIEWS.get(view, VIEWS["front"])
        orbit = {"count": 1, "yaw": 0.0, "pitch": 0.0, "start_yaw": yaw, "start_pitch": pitch}
    cameras = _node(
        prompt, "cameras", "CreateCameraOrbit", camera_info=original, poles="none", **orbit
    )
    # RenderMesh uses vertex normals for its surface-normal pass.
    smooth = _node(prompt, "normals", "MeshSmoothNormals", mesh=original, crease_angle=35.0)
    shading = str(values.get("shading") or "texture")
    # Supersample small previews to soften jagged silhouettes. Larger renders
    # stay at the requested resolution to bound peak rasterizer memory.
    pixels = 2 * size if size <= 512 else size
    image = _node(
        prompt,
        "tool",
        "RenderMesh",
        mesh=smooth,
        mode=SHADING.get(shading, "auto"),
        width=pixels,
        height=pixels,
        background="#f2f2f2",
        camera_info=cameras,
    )
    if pixels != size:
        image = _node(
            prompt,
            "resolve",
            "ImageScale",
            image=image,
            upscale_method="area",
            width=size,
            height=size,
            crop="disabled",
        )
    _node(prompt, "save", "SaveImage", filename_prefix="rf-mesh", images=image)
    return prompt, ["save"]


def _saved(prompt, mesh, *, crease_angle=35.0):
    """The mesh with smooth normals saved as a GLB: without normals, viewers shade every
    face flat. Baked organic meshes default to 180° so normal maps match the smooth basis."""
    smooth = _node(
        prompt, "normals", "MeshSmoothNormals", mesh=mesh, crease_angle=float(crease_angle)
    )
    _node(prompt, "save", "SaveGLB", filename_prefix="rf-mesh", mesh=smooth)
    return prompt, ["save"]


def pbr_channel_constants(path, *, tolerance=4) -> tuple[int | None, int | None]:
    """Return ``(metallic, roughness)`` as 0..255 ints when the GLB's ORM texture has a
    constant blue (metallic) or green (roughness) channel, else ``None`` for that channel."""
    import io

    import numpy as np
    from PIL import Image

    path = Path(path)
    if path.suffix.lower() != ".glb":
        return None, None
    try:
        read = _read_glb(path.read_bytes())
        if read is None:
            return None, None
        document, binary = read
        images = document.get("images") or []
        textures = document.get("textures") or []
        views = document.get("bufferViews") or []
        mr_sources = {
            textures[tex["index"]]["source"]
            for material in document.get("materials") or []
            if (tex := (material.get("pbrMetallicRoughness") or {}).get("metallicRoughnessTexture"))
            and tex.get("index") is not None
            and tex["index"] < len(textures)
            and "source" in textures[tex["index"]]
        }
        if len(mr_sources) != 1:
            return None, None
        img_meta = images[mr_sources.pop()]
        if "bufferView" not in img_meta:
            return None, None
        bv = views[img_meta["bufferView"]]
        start = int(bv.get("byteOffset", 0))
        raw = binary[start : start + int(bv["byteLength"])]
        with Image.open(io.BytesIO(raw)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        if arr.size == 0:
            return None, None
        rough = arr[:, :, 1]
        metal = arr[:, :, 2]
        const_metal = (
            round(float(metal.mean())) if int(metal.max()) - int(metal.min()) <= tolerance else None
        )
        const_rough = (
            round(float(rough.mean())) if int(rough.max()) - int(rough.min()) <= tolerance else None
        )
        return const_metal, const_rough
    except Exception:
        return None, None


def colours(path) -> str | None:
    """What a mesh file's colours are: "pbr" (base-colour and metallic-roughness
    images), "texture" (a base-colour image), "vertex" (per-vertex colours) or None."""
    path = Path(path)
    if path.suffix.lower() in (".glb", ".gltf"):
        document = _document(path)
        if document is None:
            return None
        maps = [
            material.get("pbrMetallicRoughness") or {}
            for material in document.get("materials") or []
        ]
        if any("baseColorTexture" in pbr for pbr in maps):
            pbr = any("metallicRoughnessTexture" in pbr for pbr in maps)
            return "pbr" if pbr else "texture"
        if any(
            "COLOR_0" in (primitive.get("attributes") or {})
            for mesh in document.get("meshes") or []
            for primitive in mesh.get("primitives") or []
        ):
            return "vertex"
        return None
    if path.suffix.lower() == ".ply":
        with path.open("rb") as f:
            return "vertex" if b"property uchar red" in f.read(4096) else None
    return None


def _document(path):
    """The JSON of a GLB or glTF file, or None when it is not one."""
    import json

    path = Path(path)
    if path.suffix.lower() == ".gltf":
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            return None
        return document if isinstance(document, dict) else None
    read = _read_glb(path.read_bytes()) if path.suffix.lower() == ".glb" else None
    return read[0] if read else None


def loses_materials(path) -> bool:
    """Whether ComfyUI's mesh nodes would change a model's look: they merge its parts and
    keep the material of the first."""
    document = _document(path) or {}
    used = {
        primitive.get("material")
        for mesh in document.get("meshes") or []
        for primitive in mesh.get("primitives") or []
    }
    return len(used) > 1 and plain_material(path) is None


def _read_glb(data):
    """(document, binary chunk) of a GLB, or None when it is not one."""
    import json
    import struct

    if len(data) < 20 or data[:4] != b"glTF":
        return None
    length, kind = struct.unpack("<II", data[12:20])
    if kind != 0x4E4F534A:
        return None
    document = json.loads(data[20 : 20 + length])
    binary = b""
    rest = data[20 + length :]
    if len(rest) >= 8:
        size, kind = struct.unpack("<II", rest[:8])
        if kind == 0x004E4942:
            binary = rest[8 : 8 + size]
    return document, binary


def _write_glb(path, document, binary):
    import json
    import struct

    chunk = json.dumps(document, separators=(",", ":")).encode()
    chunk += b" " * (-len(chunk) % 4)
    body = struct.pack("<II", len(chunk), 0x4E4F534A) + chunk
    if binary:
        binary += b"\0" * (-len(binary) % 4)
        body += struct.pack("<II", len(binary), 0x004E4942) + binary
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    temporary.replace(path)


def strip_textures(path):
    """Remove a GLB's images and texture references, and the image bytes with them.
    An unwrapped mesh keeps ComfyUI's copy of the old texture, which no longer fits
    its new UVs."""
    path = Path(path)
    read = _read_glb(path.read_bytes())
    if read is None:
        return
    document, binary = read
    if not document.get("images") and not document.get("textures"):
        return
    for key in ("images", "textures", "samplers"):
        document.pop(key, None)
    for material in document.get("materials") or []:
        for key in ("normalTexture", "occlusionTexture", "emissiveTexture"):
            material.pop(key, None)
        pbr = material.get("pbrMetallicRoughness") or {}
        for key in ("baseColorTexture", "metallicRoughnessTexture"):
            pbr.pop(key, None)
    # Keep only the buffer views accessors still read, packed again.
    views = document.get("bufferViews") or []
    used = sorted({a["bufferView"] for a in document.get("accessors") or [] if "bufferView" in a})
    remap, packed, kept = {}, bytearray(), []
    for old in used:
        view = dict(views[old])
        start = int(view.get("byteOffset", 0))
        packed += b"\0" * (-len(packed) % 4)
        view["byteOffset"] = len(packed)
        packed += binary[start : start + int(view["byteLength"])]
        remap[old] = len(kept)
        kept.append(view)
    for accessor in document.get("accessors") or []:
        if "bufferView" in accessor:
            accessor["bufferView"] = remap[accessor["bufferView"]]
    document["bufferViews"] = kept
    if document.get("buffers"):
        document["buffers"] = [{"byteLength": len(packed)}]
    _write_glb(path, document, bytes(packed))


def plain_material(path):
    """The colour, metalness and roughness every material of an untextured GLB shares, or
    None. ComfyUI's mesh nodes merge the materials and drop a colour that is no texture."""
    looks = []
    for material in (_document(path) or {}).get("materials") or []:
        pbr = material.get("pbrMetallicRoughness") or {}
        if "baseColorTexture" in pbr or "baseColorFactor" not in pbr:
            return None
        looks.append(
            {
                "baseColorFactor": [float(part) for part in pbr["baseColorFactor"]],
                "metallicFactor": float(pbr.get("metallicFactor", 1.0)),
                "roughnessFactor": float(pbr.get("roughnessFactor", 1.0)),
            }
        )
    return looks[0] if looks and all(look == looks[0] for look in looks) else None


def clay_material(path, look=None):
    """Give an untextured GLB its own plain colour back (``look``), else a light,
    non-metallic material. ComfyUI's Save GLB writes a fully metallic dark grey that viewers
    without an environment map show almost black. Textured materials are left as they are."""
    look = look or {
        "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
        "metallicFactor": 0.0,
        "roughnessFactor": 0.6,
    }
    path = Path(path)
    read = _read_glb(path.read_bytes())
    if read is None:
        return
    document, binary = read
    changed = False
    for material in document.get("materials") or []:
        pbr = material.setdefault("pbrMetallicRoughness", {})
        if "baseColorTexture" in pbr:
            continue
        pbr.update(look)
        changed = True
    if changed:
        _write_glb(path, document, binary)


def bake_transforms(path):
    """Write a GLB's parts where its nodes place them, each under a node of its own that
    moves nothing. Models from Blender or Sketchfab are often stored lying down or in
    centimetres, and a node stands them up; what reads the points alone, or gives the mesh
    a skeleton (glTF then ignores its node), needs them in place. Files with every node at
    rest stay as they are."""
    import numpy as np

    from ruinedfooocus.core import mesh_export

    path = Path(path)
    read = _read_glb(path.read_bytes())
    if read is None:
        return
    document, binary = read
    accessors = document.get("accessors") or []
    placed = mesh_export.placements(document)

    def at_rest(primitive):
        accessor = accessors[primitive["attributes"]["POSITION"]]
        view = document["bufferViews"][accessor["bufferView"]] if "bufferView" in accessor else {}
        return (
            primitive.get("mode", 4) == 4
            and accessor.get("componentType") == 5126
            and "bufferView" in accessor
            and view.get("byteStride", 12) == 12
        )

    if len({mesh for mesh, _, _ in placed}) == len(placed) and all(
        np.allclose(world, np.eye(4), atol=1e-6)
        and all(
            at_rest(primitive)
            for primitive in document["meshes"][mesh].get("primitives") or []
            if "POSITION" in (primitive.get("attributes") or {})
        )
        for mesh, world, _ in placed
    ):
        return
    reader = mesh_export.Reader(path)
    buffer = bytearray(binary)

    def store(values, kind):
        buffer.extend(b"\0" * (-len(buffer) % 4))
        raw = np.ascontiguousarray(values)
        document["bufferViews"].append(
            {"buffer": 0, "byteOffset": len(buffer), "byteLength": raw.nbytes}
        )
        buffer.extend(raw.tobytes())
        entry = {
            "bufferView": len(document["bufferViews"]) - 1,
            "componentType": 5126 if raw.dtype.kind == "f" else 5125,
            "count": len(raw),
            "type": kind,
        }
        if kind == "VEC3" and len(raw):
            entry["min"], entry["max"] = raw.min(0).tolist(), raw.max(0).tolist()
        accessors.append(entry)
        return len(accessors) - 1

    meshes, nodes = [], []
    for index, world, name in placed:
        linear = world[:3, :3]
        mirrored = np.linalg.det(linear) < 0
        turned = np.linalg.inv(linear).T if abs(np.linalg.det(linear)) > 1e-12 else linear

        def directions(accessor, matrix):
            values = reader.accessor(accessor).astype(np.float64)
            moved = values[:, :3] @ matrix.T
            length = np.linalg.norm(moved, axis=1, keepdims=True)
            return moved / np.where(length == 0, 1.0, length), values[:, 3:]

        mesh = {key: value for key, value in document["meshes"][index].items() if key != "weights"}
        parts = []
        for primitive in mesh.get("primitives") or []:
            attributes = dict(primitive.get("attributes") or {})
            if "POSITION" not in attributes:
                continue
            points = reader.accessor(attributes["POSITION"]).astype(np.float64)
            corners = (
                reader.accessor(primitive["indices"]).reshape(-1).astype(np.int64)
                if "indices" in primitive
                else np.arange(len(points))
            )
            faces = mesh_export.triangles(corners, int(primitive.get("mode", 4)))
            if faces is None or not len(faces):
                continue  # Points and lines have no surface.
            part = {k: v for k, v in primitive.items() if k not in ("targets", "mode")}
            if mirrored:
                faces = faces[:, [0, 2, 1]]
            if mirrored or primitive.get("mode", 4) != 4:
                part["indices"] = store(faces.reshape(-1).astype("<u4"), "SCALAR")
            attributes["POSITION"] = store((points @ linear.T + world[:3, 3]).astype("<f4"), "VEC3")
            if "NORMAL" in attributes:
                normals, _ = directions(attributes["NORMAL"], turned)
                attributes["NORMAL"] = store(normals.astype("<f4"), "VEC3")
            if "TANGENT" in attributes:
                along, side = directions(attributes["TANGENT"], linear)
                side = -side if mirrored else side
                attributes["TANGENT"] = store(np.hstack([along, side]).astype("<f4"), "VEC4")
            part["attributes"] = attributes
            parts.append(part)
        if parts:
            nodes.append({"mesh": len(meshes), **({"name": name} if name else {})})
            meshes.append({**mesh, "primitives": parts})
    if not meshes:
        raise mesh_export.MeshExportError("This model has no triangles to export.")
    # Skeletons, animations and cameras belong to the nodes that are gone.
    for key in ("skins", "animations", "cameras"):
        document.pop(key, None)
    document["accessors"], document["meshes"], document["nodes"] = accessors, meshes, nodes
    document["scene"], document["scenes"] = 0, [{"nodes": list(range(len(nodes)))}]
    document["buffers"] = [{"byteLength": len(buffer)}]
    _write_glb(path, document, bytes(buffer))


def _is_closed_primitive(positions, indices) -> bool:
    """Whether every edge on the welded vertex set is shared by at least two triangles."""
    import numpy as np

    if len(positions) == 0 or len(indices) == 0:
        return False
    quant = np.round(positions.astype(np.float64) * 1e5).astype(np.int64)
    _, inv = np.unique(quant, axis=0, return_inverse=True)
    tris = inv[indices.reshape(-1, 3)]
    edges = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], axis=0)
    edges.sort(axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool((counts == 1).sum() == 0)


def finalize_game_glb(
    path, *, ground_pivot=True, target_height=0.0, single_sided_if_closed=True
) -> None:
    """Prepare a GLB for Blender and game engines:
    - Optionally move the origin to bottom-center (feet on Y=0 in glTF / Z=0 in Blender).
    - Optionally scale uniformly to ``target_height`` metres.
    - Disable ``doubleSided`` on closed watertight meshes so backface culling works.
    - Strip internal ComfyUI node-graph JSON from ``asset.extras``."""
    import numpy as np

    path = Path(path)
    if ground_pivot or target_height > 0.0:
        bake_transforms(path)
    read = _read_glb(path.read_bytes())
    if read is None:
        return
    document, binary = read
    accessors = document.get("accessors") or []
    views = document.get("bufferViews") or []
    meshes = document.get("meshes") or []
    if not meshes or not accessors or not views:
        return

    buf = bytearray(binary)
    changed = False

    # Collect all POSITION accessors across primitives to compute shared bounds.
    pos_entries = []
    all_closed = True
    comp_map = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
    for mesh in meshes:
        for prim in mesh.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            acc_idx = attrs["POSITION"]
            acc = accessors[acc_idx]
            if acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
                continue
            bv = views[acc["bufferView"]]
            if bv.get("byteStride"):
                continue
            offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
            count = int(acc["count"])
            pos = np.frombuffer(buf, dtype=np.float32, count=count * 3, offset=offset).reshape(
                count, 3
            )
            pos_entries.append((acc, offset, count, pos.copy()))
            if single_sided_if_closed and "indices" in prim:
                idx_acc = accessors[prim["indices"]]
                idx_dtype = comp_map.get(idx_acc.get("componentType"))
                if idx_dtype is not None:
                    idx_bv = views[idx_acc["bufferView"]]
                    idx_off = int(idx_bv.get("byteOffset", 0)) + int(idx_acc.get("byteOffset", 0))
                    idx = np.frombuffer(
                        buf, dtype=idx_dtype, count=int(idx_acc["count"]), offset=idx_off
                    )
                    if not _is_closed_primitive(pos, idx):
                        all_closed = False
                else:
                    all_closed = False
            elif single_sided_if_closed:
                all_closed = False

    if pos_entries and (ground_pivot or target_height > 0.0):
        all_pos = np.concatenate([entry[3] for entry in pos_entries], axis=0)
        mins = all_pos.min(axis=0).astype(np.float64)
        maxs = all_pos.max(axis=0).astype(np.float64)
        height = float(maxs[1] - mins[1])
        scale = (float(target_height) / height) if (target_height > 0.0 and height > 1e-6) else 1.0
        center_x = float((mins[0] + maxs[0]) * 0.5)
        center_z = float((mins[2] + maxs[2]) * 0.5)
        min_y = float(mins[1])
        for acc, offset, _count, pos in pos_entries:
            updated = pos.astype(np.float64)
            if ground_pivot:
                updated[:, 0] -= center_x
                updated[:, 1] -= min_y
                updated[:, 2] -= center_z
            if scale != 1.0:
                updated *= scale
            out = updated.astype(np.float32)
            raw_bytes = out.tobytes()
            buf[offset : offset + len(raw_bytes)] = raw_bytes
            acc["min"] = [float(v) for v in out.min(axis=0)]
            acc["max"] = [float(v) for v in out.max(axis=0)]
        changed = True

    if single_sided_if_closed and pos_entries and all_closed:
        for material in document.get("materials") or []:
            if material.get("doubleSided") is True:
                material["doubleSided"] = False
                changed = True

    asset = document.get("asset")
    if isinstance(asset, dict):
        extras = asset.get("extras")
        if isinstance(extras, dict) and "prompt" in extras:
            extras.pop("prompt", None)
            if not extras:
                asset.pop("extras", None)
            changed = True

    if changed:
        _write_glb(path, document, bytes(buf))


def _place(path, name, values):
    """The size and origin asked for, whichever engine made the mesh."""
    finalize_game_glb(
        path,
        ground_pivot=_bool(values, "ground_pivot", name == "decimate"),
        target_height=_number(values, "height_m", 0.0, 0.0, 100.0),
    )


def _stitch(paths):
    """Four views as one 2 x 2 picture, in orbit order (front, right, back, left)."""
    from PIL import Image

    images = [Image.open(path).convert("RGB") for path in paths]
    if len(images) == 1:
        return images[0]
    w, h = images[0].size
    sheet = Image.new("RGB", (w * 2, h * 2), (242, 242, 242))
    for index, image in enumerate(images[:4]):
        sheet.paste(image, ((index % 2) * w, (index // 2) * h))
    return sheet


def _sculta_options(name, values, triangles=None) -> dict:
    """The same request in the fallback's terms; ``triangles``: how many the source has."""
    if name == "decimate":
        target = int(_number(values, "target_triangles", 0, 0, 50_000_000, int))
        if target and triangles:  # Sculta takes a share, not a number.
            return {"percent": round(min(max(100 * target / triangles, 1), 99), 2)}
        return {"percent": values.get("percent", 25)}
    if name == "unwrap":
        resolution = int(str(values.get("resolution") or "2048"))
        padding = _number(values, "padding", 2, 0, 16, int)
        return {"angle": 45, "margin": round(padding * 2 / resolution, 4)}
    return {"view": values.get("view") or "quad", "size": values.get("size", 2048)}


def _sculta_opens(source, name="render", values=None) -> bool:
    """Whether Sculta can stand in: installed, the file within its import limits, and
    nothing asked for that Sculta lacks. It cannot carry colours or detail over to a
    new mesh, and renders clay only."""
    from ruinedfooocus.backends.sculta import runner, runtime

    values = values or {}
    if name not in SCULTA_TOOLS:
        return False
    if name in ("decimate", "unwrap") and _bool(values, "bake", True):
        return False
    if name == "decimate" and _bool(values, "repair", False):
        return False
    if name == "render" and (
        str(values.get("shading") or "texture") != "clay"
        or _number(values, "size", 2048, 256, 4096) > 2048
    ):
        return False
    if runtime.installed() is None:
        return False
    try:
        runner.check_source(source)
    except runner.ScultaError:
        return False
    return True


def out_of_memory(error) -> bool:
    """Whether a failure (or what caused it) was the GPU running out of memory."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        text = f"{type(error).__name__} {error}".lower()
        if "outofmemory" in text or "out of memory" in text:
            return True
        error = error.__cause__ or error.__context__
    return False


def fallback_note(name, source, error) -> str:
    """What the CPU fallback (Sculta) changes, for the result's settings and the log."""
    reason = "ran out of GPU memory" if out_of_memory(error) else f"failed ({error})"
    note = f"The GPU {name} {reason}; Sculta ran it on the CPU instead."
    if name in ("decimate", "unwrap") and colours(source):
        note += " Sculta cannot carry colours over: the result has no texture or vertex colours."
    elif name == "render":
        note += " Sculta renders clay shading only."
    return note


def _raise_if_stopped(gen_data):
    """End a stopped job as stopped, not as failed."""
    import ruinedfooocus.app.async_worker as worker

    worker.check_interrupt(gen_data)


def _stop_check(gen_data):
    """Whether the job was stopped, for code that asks instead of being interrupted."""

    def stopped():
        try:
            _raise_if_stopped(gen_data)
        except BaseException:  # ComfyUI's interrupt is no Exception.
            return True
        return False

    return stopped


class pipeline:
    pipeline_type = ["mesh_tools"]
    model_hash = ""

    def parse_gen_data(self, gen_data):
        return gen_data

    def load_base_model(self, name, hash=None):
        return

    def load_loras(self, loras):
        return

    def process(self, gen_data=None, callback=None):
        name = gen_data[KEY]
        source = Path(gen_data.get("media_model_path") or "")
        if not source.is_file():
            raise ValueError("Choose a 3D model to process first.")
        values = options(gen_data)
        if callback is not None:
            callback(0, 0, 0, 1, None)
        if name == "face":
            # Drawn by an image model: no other engine can stand in.
            results = self._comfy_with_retry(name, source, values, gen_data, callback)
            gen_data[ENGINE_KEY] = "ComfyUI"
            return results
        if name == "rig":
            from ruinedfooocus.features.generation import mesh_rig

            results = mesh_rig.run(source, values, gen_data)
            gen_data[ENGINE_KEY] = "Auto-rig (CPU)"
            if callback is not None:
                callback(1, 0, 0, 1, None)
            return results
        gpu_error = None
        if gpu_device() is not None:
            try:
                results = self._comfy_with_retry(name, source, values, gen_data, callback)
                gen_data[ENGINE_KEY] = "ComfyUI (GPU)"
                return results
            except ValueError:
                raise
            except Exception as error:
                import ruinedfooocus.app.async_worker as worker

                # A stopped job stays stopped; only a failed one falls back.
                worker.check_interrupt(gen_data)
                if not _sculta_opens(source, name, values):
                    raise
                # Out of GPU memory, a node gone after an update...: Sculta on the CPU.
                gpu_error = error
        if _sculta_opens(source, name, values):
            if gpu_error is not None:
                note = fallback_note(name, source, gpu_error)
                gen_data[NOTE_KEY] = note
                log.warning("%s", note)
                if gen_data.get("task_id") is not None:
                    import ruinedfooocus.app.async_worker as worker

                    # The job's status line says it, not only the log.
                    worker.add_result(gen_data["task_id"], "preview", (-1, note, None))
            results = self._sculta(name, source, values, gen_data)
            gen_data[ENGINE_KEY] = "Sculta (CPU)"
        else:
            # No GPU, and no Sculta or a mesh beyond its limits: ComfyUI's nodes
            # still run, on the processor.
            results = self._comfy(name, source, values, gen_data, callback)
            gen_data[ENGINE_KEY] = "ComfyUI (CPU)"
        if callback is not None:
            callback(1, 0, 0, 1, None)
        return results

    def _comfy_with_retry(self, name, source, values, gen_data, callback):
        """ComfyUI's mesh nodes; out of GPU memory, once more after freeing every
        model ComfyUI still holds (an earlier job's image or 3D model)."""
        try:
            return self._comfy(name, source, values, gen_data, callback)
        except Exception as error:
            if not out_of_memory(error):
                raise
            import ruinedfooocus.app.async_worker as worker
            from ruinedfooocus.backends.comfy import workflow_runner

            worker.check_interrupt(gen_data)
            log.warning("Mesh tool ran out of GPU memory; freeing ComfyUI's models and retrying")
            workflow_runner.release()
            return self._comfy(name, source, values, gen_data, callback)

    def _comfy(self, name, source, values, gen_data, callback):
        from ruinedfooocus.backends.comfy import workflow_runner
        from ruinedfooocus.core import media_files
        from ruinedfooocus.features.generation import comfy_templates

        stopped = _stop_check(gen_data)

        def run(prompt, outputs):
            try:
                return workflow_runner.run(
                    prompt, outputs, progress=progress, check_cancelled=stopped
                )
            except workflow_runner.WorkflowError:
                _raise_if_stopped(gen_data)
                raise

        def progress(value, total, preview=None, text=False):
            if callback is not None and not text:
                try:
                    callback(value, 0, 0, total or 1, None)
                except Exception:  # RF's callback raises to stop; the hook sees it.
                    pass

        if name in ("face", "paint"):
            from ruinedfooocus.features.generation import mesh_face, mesh_paint, mesh_picture

            def run_graph(prompt, outputs):
                files = run(prompt, outputs)
                if not files:
                    raise RuntimeError("ComfyUI wrote no result.")
                return files

            if name == "paint":
                picture = gen_data.get("media_image_path")
                figure = mesh_picture.figure_of_file(picture, run_graph) if picture else None
                path = mesh_paint.run(source, picture, run_graph, figure)
            else:
                path = mesh_face.run(source, values, gen_data, run_graph)
            return [media_files.MediaResult(path, "3d", media_files.mesh_info(path))]
        triangles = mesh_triangles(source) if name == "decimate" else None
        textured = colours(source)
        constants = pbr_channel_constants(source) if textured == "pbr" else (None, None)
        staged_request = {"media_model_path": str(source)}
        with comfy_templates.staged_sources(staged_request) as staged:
            prompt, outputs = graph(
                name,
                staged[comfy_templates.MEDIA_MODEL_KEY],
                values,
                triangles,
                textured=textured,
                pbr_constants=constants,
            )
            files = run(prompt, outputs)
        if not files:
            raise RuntimeError("ComfyUI wrote no result.")
        shows_colours = (
            str(values.get("shading") or "texture") == "texture"
            if name == "render"
            else _bool(values, "bake", True)
        )
        if shows_colours and loses_materials(source):
            gen_data[NOTE_KEY] = MATERIALS_NOTE
            log.warning("%s", MATERIALS_NOTE)
            if gen_data.get("task_id") is not None:
                import ruinedfooocus.app.async_worker as worker

                # Shown with the result, not only while it is made.
                worker.add_result(gen_data["task_id"], "text", MATERIALS_NOTE)
        if name == "render":
            return [_stitch(sorted(files))]
        path = Path(files[0])
        if name == "unwrap" and not _bool(values, "bake", True):
            # New UVs without a bake: ComfyUI's copy of the old texture no longer fits.
            strip_textures(path)
        clay_material(path, None if textured else plain_material(source))
        _place(path, name, values)
        return [media_files.MediaResult(path, "3d", media_files.mesh_info(path))]

    def _sculta(self, name, source, values, gen_data):
        import tempfile
        import uuid

        from ruinedfooocus.backends.sculta import runner
        from ruinedfooocus.core import media_files

        folder = Path(tempfile.gettempdir()) / "rf-mesh-tools"
        folder.mkdir(parents=True, exist_ok=True)
        triangles = mesh_triangles(source) if name == "decimate" else None
        try:
            result = runner.run(
                name,
                source,
                _sculta_options(name, values, triangles),
                run_id=f"job-{gen_data.get('task_id', uuid.uuid4().hex)}",
                target_for=lambda suffix: folder / f"{uuid.uuid4().hex}{suffix}",
                cancelled=_stop_check(gen_data),
            )
        except runner.ScultaError as error:
            _raise_if_stopped(gen_data)
            raise ValueError(str(error)) from error
        path = result.files[0]
        if name == "render":
            from PIL import Image

            with Image.open(path) as image:
                picture = image.convert("RGB")
            path.unlink(missing_ok=True)
            return [picture]
        try:
            _place(path, name, values)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return [media_files.MediaResult(path, "3d", media_files.mesh_info(path))]
