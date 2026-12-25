"""Export a 3D result (GLB or glTF) for Blender, Unity and other 3D tools.

Read with the app's own glTF reader (numpy only: the project venv has no trimesh,
assimp, FBX SDK or USD). Formats:

- ``glb``: the file itself (a GLB source is copied).
- ``gltf``: a ZIP of ``.gltf`` + ``.bin`` (textures stay in the binary buffer).
- ``obj``: a ZIP of ``.obj`` + ``.mtl`` + texture images. Base colour (``map_Kd``),
  normal (``map_Bump``), emissive (``map_Ke``) and the metallic/roughness image split
  into ``map_Pm``/``map_Pr`` (Blender's OBJ importer reads these PBR extensions).
- ``stl``: binary STL, geometry only, Z up (3D printing and Blender's STL default).
- ``ply``: binary PLY with normals, UVs (``s``/``t``) and vertex colours; a textured
  mesh gets its base-colour texture sampled into the vertex colours. Z up.

FBX, Collada (DAE) and USDZ need a writer the app does not ship (FBX SDK or
Blender, pycollada or trimesh, usd-core); they are not offered.
"""

import base64
from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import shutil
import struct
import zipfile

FORMATS = {
    "glb": {
        "label": "GLB (glTF binary)",
        "extension": ".glb",
        "textures": True,
        "apps": ["Blender", "Unity (glTFast)", "Godot", "Unreal", "three.js"],
    },
    "gltf": {
        "label": "glTF + BIN (.zip)",
        "extension": ".zip",
        "textures": True,
        "apps": ["Blender", "Godot", "Unreal", "Substance"],
    },
    "obj": {
        "label": "OBJ + MTL + textures (.zip)",
        "extension": ".zip",
        "textures": True,
        "apps": ["Blender", "Unity", "Maya", "3ds Max", "Cinema 4D", "ZBrush"],
    },
    "stl": {
        "label": "STL (geometry only)",
        "extension": ".stl",
        "textures": False,
        "apps": ["3D printing slicers", "Blender", "CAD"],
    },
    "ply": {
        "label": "PLY (vertex colours)",
        "extension": ".ply",
        "textures": False,
        "apps": ["Blender", "MeshLab", "CloudCompare"],
    },
}
SOURCE_SUFFIXES = (".glb", ".gltf")

_COMPONENTS = {
    5120: "<i1",
    5121: "<u1",
    5122: "<i2",
    5123: "<u2",
    5125: "<u4",
    5126: "<f4",
}
_WIDTH = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_UNSUPPORTED = ("KHR_draco_mesh_compression", "EXT_meshopt_compression")


class MeshExportError(ValueError):
    """A file this exporter cannot read or write; the message is for the user."""


@dataclass
class Material:
    name: str
    base_color: tuple = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 1.0
    roughness: float = 1.0
    emissive: tuple = (0.0, 0.0, 0.0)
    # Image indices into Document.images, or None.
    base_image: int | None = None
    metal_rough_image: int | None = None
    normal_image: int | None = None
    emissive_image: int | None = None
    # glTF reads the alpha of an "OPAQUE" material as 1, whatever its texture holds.
    alpha_mode: str = "OPAQUE"


@dataclass
class Primitive:
    positions: object
    faces: object
    normals: object = None
    uvs: object = None
    colors: object = None
    material: int | None = None
    name: str = "mesh"


@dataclass
class Document:
    primitives: list = field(default_factory=list)
    materials: list = field(default_factory=list)
    # (bytes, mime type) per glTF image.
    images: list = field(default_factory=list)


def formats_for(path) -> list[dict]:
    """The export formats for a 3D file, as ``{"format", "label", "extension",
    "textures", "apps"}``; empty when it is not a GLB or glTF."""
    suffix = Path(path).suffix.lower()
    if suffix not in SOURCE_SUFFIXES:
        return []
    # A glTF with separate files is not packed into a GLB or a second glTF here.
    names = list(FORMATS) if suffix == ".glb" else ["obj", "stl", "ply"]
    return [{"format": name, **FORMATS[name]} for name in names]


# --- Reading ----------------------------------------------------------------------


def _read_container(path: Path):
    data = path.read_bytes()
    if path.suffix.lower() == ".glb":
        if len(data) < 20 or data[:4] != b"glTF":
            raise MeshExportError("This is not a GLB file.")
        length, kind = struct.unpack("<II", data[12:20])
        if kind != 0x4E4F534A:
            raise MeshExportError("This GLB has no JSON chunk.")
        document = json.loads(data[20 : 20 + length])
        binary = b""
        rest = data[20 + length :]
        if len(rest) >= 8:
            size, kind = struct.unpack("<II", rest[:8])
            if kind == 0x004E4942:
                binary = rest[8 : 8 + size]
        return document, binary
    try:
        return json.loads(data.decode("utf-8")), b""
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MeshExportError("This glTF file could not be read.") from error


def _uri_bytes(uri: str, folder: Path) -> bytes:
    if uri.startswith("data:"):
        header, _, payload = uri.partition(",")
        if not header.endswith(";base64"):
            raise MeshExportError("A glTF data URI is not base64.")
        return base64.b64decode(payload)
    from urllib.parse import unquote

    target = (folder / unquote(uri)).resolve()
    if not target.is_relative_to(folder.resolve()) or not target.is_file():
        raise MeshExportError(f"The glTF file {uri!r} is missing beside the model.")
    return target.read_bytes()


def _matrix(node):
    import numpy as np

    if "matrix" in node:
        return np.array(node["matrix"], dtype=np.float64).reshape(4, 4).T
    x, y, z, w = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0],
            [0, 0, 0, 1],
        ]
    )
    scale = np.diag([*node.get("scale", (1.0, 1.0, 1.0)), 1.0])
    translation = np.eye(4)
    translation[:3, 3] = node.get("translation", (0.0, 0.0, 0.0))
    return translation @ rotation @ scale


def triangles(indices, mode):
    """The (N, 3) corner indices of a primitive, or None for points and lines."""
    import numpy as np

    if mode == 4:
        return indices[: len(indices) // 3 * 3].reshape(-1, 3)
    if mode == 5:  # Strip: every other triangle is flipped to keep the winding.
        count = len(indices) - 2
        if count <= 0:
            return np.zeros((0, 3), dtype=np.int64)
        tri = np.stack([indices[:-2], indices[1:-1], indices[2:]], axis=1)
        odd = np.arange(count) % 2 == 1
        tri[odd] = tri[odd][:, [1, 0, 2]]
        return tri
    if mode == 6:  # Fan around the first vertex.
        if len(indices) < 3:
            return np.zeros((0, 3), dtype=np.int64)
        first = np.full(len(indices) - 2, indices[0])
        return np.stack([first, indices[1:-1], indices[2:]], axis=1)
    return None


class Reader:
    """The parts of a GLB or glTF file as numpy arrays."""

    def __init__(self, path: Path):
        self.path = path
        self.document, binary = _read_container(path)
        self.buffers = []
        for index, buffer in enumerate(self.document.get("buffers") or []):
            if "uri" in buffer:
                self.buffers.append(_uri_bytes(buffer["uri"], path.parent))
            elif index == 0:
                self.buffers.append(binary)
            else:
                raise MeshExportError("A glTF buffer has no data.")
        used = set(self.document.get("extensionsRequired") or []) | set(
            self.document.get("extensionsUsed") or []
        )
        blocked = [name for name in _UNSUPPORTED if name in used]
        if blocked:
            raise MeshExportError(
                f"This model is compressed ({', '.join(blocked)}); export it from a viewer "
                "that decompresses it, or use the GLB as it is."
            )

    def view_bytes(self, index) -> bytes:
        view = self.document["bufferViews"][index]
        buffer = self.buffers[view.get("buffer", 0)]
        start = int(view.get("byteOffset", 0))
        return buffer[start : start + int(view["byteLength"])]

    def accessor(self, index):
        import numpy as np

        accessor = self.document["accessors"][index]
        if accessor.get("sparse"):
            raise MeshExportError("Sparse glTF accessors are not supported.")
        dtype = np.dtype(_COMPONENTS[accessor["componentType"]])
        width = _WIDTH[accessor["type"]]
        count = int(accessor["count"])
        if "bufferView" not in accessor:
            values = np.zeros((count, width), dtype=dtype)
        else:
            view = self.document["bufferViews"][accessor["bufferView"]]
            data = self.view_bytes(accessor["bufferView"])
            offset = int(accessor.get("byteOffset", 0))
            element = dtype.itemsize * width
            stride = int(view.get("byteStride") or element)
            needed = offset + stride * (count - 1) + element if count else 0
            if needed > len(data):
                raise MeshExportError("A glTF accessor reads past its buffer.")
            values = np.ndarray(
                (count, width),
                dtype=dtype,
                buffer=data,
                offset=offset,
                strides=(stride, dtype.itemsize),
            ).copy()
        if accessor.get("normalized") and dtype.kind in "iu":
            limit = float(np.iinfo(dtype).max)
            values = np.maximum(values.astype(np.float64) / limit, -1.0)
        return values

    def image(self, index) -> tuple[bytes, str]:
        image = self.document["images"][index]
        if "bufferView" in image:
            return self.view_bytes(image["bufferView"]), image.get("mimeType") or "image/png"
        uri = image.get("uri") or ""
        mime = image.get("mimeType") or (
            uri[5:].split(";")[0] if uri.startswith("data:") else _mime(uri)
        )
        return _uri_bytes(uri, self.path.parent), mime


def _mime(name: str) -> str:
    suffix = Path(name).suffix.lower()
    return {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(
        suffix, "image/png"
    )


def _texture_image(document, info):
    """The image index a textureInfo points at (WebP and Basis sources included)."""
    if not info:
        return None
    textures = document.get("textures") or []
    index = info.get("index")
    if index is None or index >= len(textures):
        return None
    texture = textures[index]
    source = texture.get("source")
    for extension in (texture.get("extensions") or {}).values():
        if isinstance(extension, dict) and "source" in extension:
            source = extension["source"] if source is None else source
    return source


def placements(gltf) -> list:
    """(mesh index, world matrix, node name) of every mesh the scene shows."""
    import numpy as np

    nodes = gltf.get("nodes") or []
    scenes = gltf.get("scenes") or []
    if scenes:
        roots = scenes[int(gltf.get("scene", 0))].get("nodes") or []
    else:
        children = {child for node in nodes for child in node.get("children") or []}
        roots = [index for index in range(len(nodes)) if index not in children]
    placed = []  # (mesh index, world matrix, node name)
    stack = [(index, np.eye(4)) for index in roots]
    seen = 0
    while stack:
        index, parent = stack.pop()
        seen += 1
        if seen > 100000:
            raise MeshExportError("The glTF node tree is too deep or cyclic.")
        node = nodes[index]
        world = parent @ _matrix(node)
        if "mesh" in node:
            placed.append((node["mesh"], world, node.get("name")))
        stack.extend((child, world) for child in node.get("children") or [])
    if not nodes:
        placed = [(index, np.eye(4), None) for index in range(len(gltf.get("meshes") or []))]
    return placed


def read(path) -> Document:
    """The model's triangles in world space (node transforms applied), materials and
    images."""
    import numpy as np

    path = Path(path)
    reader = Reader(path)
    gltf = reader.document
    result = Document()
    for index, material in enumerate(gltf.get("materials") or []):
        pbr = material.get("pbrMetallicRoughness") or {}
        result.materials.append(
            Material(
                name=_safe_name(material.get("name") or f"material_{index}"),
                base_color=tuple(pbr.get("baseColorFactor", (1.0, 1.0, 1.0, 1.0))),
                metallic=float(pbr.get("metallicFactor", 1.0)),
                roughness=float(pbr.get("roughnessFactor", 1.0)),
                emissive=tuple(material.get("emissiveFactor", (0.0, 0.0, 0.0))),
                base_image=_texture_image(gltf, pbr.get("baseColorTexture")),
                metal_rough_image=_texture_image(gltf, pbr.get("metallicRoughnessTexture")),
                normal_image=_texture_image(gltf, material.get("normalTexture")),
                emissive_image=_texture_image(gltf, material.get("emissiveTexture")),
                alpha_mode=str(material.get("alphaMode") or "OPAQUE"),
            )
        )
    for index in range(len(gltf.get("images") or [])):
        result.images.append(reader.image(index))

    meshes = gltf.get("meshes") or []
    for mesh_index, world, node_name in placements(gltf):
        mesh = meshes[mesh_index]
        linear = world[:3, :3]
        normal_matrix = np.linalg.inv(linear).T if abs(np.linalg.det(linear)) > 1e-12 else linear
        flipped = np.linalg.det(linear) < 0
        for number, primitive in enumerate(mesh.get("primitives") or []):
            if any(name in (primitive.get("extensions") or {}) for name in _UNSUPPORTED):
                raise MeshExportError("This model's meshes are compressed (Draco or meshopt).")
            attributes = primitive.get("attributes") or {}
            if "POSITION" not in attributes:
                continue
            positions = reader.accessor(attributes["POSITION"]).astype(np.float64)
            if "indices" in primitive:
                indices = reader.accessor(primitive["indices"]).reshape(-1).astype(np.int64)
            else:
                indices = np.arange(len(positions), dtype=np.int64)
            faces = triangles(indices, int(primitive.get("mode", 4)))
            if faces is None or not len(faces):
                continue  # Points and lines have no surface to export.
            if flipped:
                faces = faces[:, [0, 2, 1]]
            positions = positions @ linear.T + world[:3, 3]
            normals = None
            if "NORMAL" in attributes:
                normals = reader.accessor(attributes["NORMAL"]).astype(np.float64)
                normals = normals @ normal_matrix.T
                length = np.linalg.norm(normals, axis=1, keepdims=True)
                normals = normals / np.where(length == 0, 1.0, length)
            uvs = None
            if "TEXCOORD_0" in attributes:
                uvs = reader.accessor(attributes["TEXCOORD_0"]).astype(np.float64)
            colors = None
            if "COLOR_0" in attributes:
                colors = reader.accessor(attributes["COLOR_0"]).astype(np.float64)
                if colors.max(initial=0.0) > 1.0:  # Unnormalized 8-bit colours.
                    colors = colors / 255.0
            name = _safe_name(mesh.get("name") or node_name or f"mesh_{mesh_index}")
            result.primitives.append(
                Primitive(
                    positions=positions,
                    faces=faces,
                    normals=normals,
                    uvs=uvs,
                    colors=colors,
                    material=primitive.get("material"),
                    name=name if number == 0 else f"{name}_{number}",
                )
            )
    if not result.primitives:
        raise MeshExportError("This model has no triangles to export.")
    return result


def _safe_name(name: str) -> str:
    cleaned = "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name)).strip("._")
    return cleaned[:64] or "mesh"


# --- Writing ----------------------------------------------------------------------


def _image_file(data: bytes, mime: str, stem: str) -> tuple[str, bytes]:
    """A texture as PNG or JPEG (what every importer opens); WebP and others become PNG."""
    if mime in ("image/png", "image/jpeg"):
        return stem + (".png" if mime == "image/png" else ".jpg"), data
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
    return stem + ".png", buffer.getvalue()


def _channel_png(data: bytes, channel: int) -> bytes:
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        band = image.convert("RGBA").getchannel(channel)
        buffer = io.BytesIO()
        band.save(buffer, format="PNG")
    return buffer.getvalue()


def _rows(array, fmt: str) -> str:
    if not len(array):
        return ""
    template = fmt + "\n"
    return "".join(template % tuple(row) for row in array.tolist())


def _no_material(model: Document, primitive: Primitive) -> bool:
    return primitive.material is None or primitive.material >= len(model.materials)


def write_obj(model: Document, stem: str) -> dict[str, bytes]:
    """{file name: bytes} for an OBJ, its MTL and its texture images."""
    import numpy as np

    files: dict[str, bytes] = {}
    images: dict[tuple, str] = {}

    def image(index, channel=None, suffix=""):
        key = (index, channel)
        if key not in images:
            data, mime = model.images[index]
            base = f"{stem}_texture{index}{suffix}"
            if channel is None:
                name, payload = _image_file(data, mime, base)
            else:
                name, payload = base + ".png", _channel_png(data, channel)
            files[name] = payload
            images[key] = name
        return images[key]

    # An MTL finds a material by its name, which glTF allows several to share; a part
    # without one would take the material of the part before it.
    names: list[str] = []
    materials = list(model.materials)
    if materials and any(_no_material(model, primitive) for primitive in model.primitives):
        materials.append(Material(name="no_material", metallic=0.0))
    for material in materials:
        name, number = material.name, 2
        while name in names:
            name, number = f"{material.name}_{number}", number + 1
        names.append(name)

    mtl = []
    for name, material in zip(names, materials, strict=True):
        r, g, b, a = (list(material.base_color) + [1.0] * 4)[:4]
        opaque = material.alpha_mode == "OPAQUE"
        if opaque:
            a = 1.0
        lines = [
            f"newmtl {name}",
            f"Kd {r:.6f} {g:.6f} {b:.6f}",
            "Ka 0 0 0",
            "Ks 0 0 0",
            f"d {a:.6f}",
            "illum 2",
            f"Pm {material.metallic:.6f}",
            f"Pr {material.roughness:.6f}",
            "Ke {:.6f} {:.6f} {:.6f}".format(*(list(material.emissive) + [0, 0, 0])[:3]),
        ]
        if material.base_image is not None:
            lines.append(f"map_Kd {image(material.base_image)}")
            if not opaque:
                # The alpha as grey: programs read this map's brightness.
                lines.append(f"map_d {image(material.base_image, 3, '_alpha')}")
        if material.metal_rough_image is not None:
            # glTF packs roughness in green and metalness in blue.
            lines.append(f"map_Pr {image(material.metal_rough_image, 1, '_roughness')}")
            lines.append(f"map_Pm {image(material.metal_rough_image, 2, '_metallic')}")
        if material.normal_image is not None:
            lines.append(f"map_Bump -bm 1.0 {image(material.normal_image)}")
        if material.emissive_image is not None:
            lines.append(f"map_Ke {image(material.emissive_image)}")
        mtl.append("\n".join(lines))
    files[f"{stem}.mtl"] = ("\n\n".join(mtl) + "\n").encode("utf-8")

    parts = [f"# Exported by RuinedFooocus\nmtllib {stem}.mtl\n"]
    v_offset = vt_offset = vn_offset = 1
    for primitive in model.primitives:
        parts.append(f"o {primitive.name}\n")
        positions = primitive.positions
        if primitive.colors is not None:
            colors = np.clip(primitive.colors[:, :3], 0.0, 1.0)
            parts.append(_rows(np.hstack([positions, colors]), "v %.6f %.6f %.6f %.4f %.4f %.4f"))
        else:
            parts.append(_rows(positions, "v %.6f %.6f %.6f"))
        has_uv = primitive.uvs is not None
        has_normal = primitive.normals is not None
        if has_uv:
            # glTF's UV origin is the top left; OBJ's the bottom left.
            uv = np.column_stack([primitive.uvs[:, 0], 1.0 - primitive.uvs[:, 1]])
            parts.append(_rows(uv, "vt %.6f %.6f"))
        if has_normal:
            parts.append(_rows(primitive.normals, "vn %.6f %.6f %.6f"))
        if names:
            own = -1 if _no_material(model, primitive) else primitive.material
            parts.append(f"usemtl {names[own]}\n")
        faces = primitive.faces
        columns = [faces + v_offset]
        if has_uv:
            columns.append(faces + vt_offset)
        if has_normal:
            columns.append(faces + vn_offset)
        corners = np.stack(columns, axis=2).reshape(len(faces), -1)
        if has_uv and has_normal:
            corner = "%d/%d/%d"
        elif has_uv:
            corner = "%d/%d"
        elif has_normal:
            corner = "%d//%d"
        else:
            corner = "%d"
        parts.append(_rows(corners, "f " + " ".join([corner] * 3)))
        v_offset += len(positions)
        vt_offset += len(primitive.uvs) if has_uv else 0
        vn_offset += len(primitive.normals) if has_normal else 0
    files[f"{stem}.obj"] = "".join(parts).encode("utf-8")
    return files


def _z_up(points):
    """glTF is Y up; STL and PLY importers (Blender, slicers) expect Z up."""
    import numpy as np

    return np.column_stack([points[:, 0], -points[:, 2], points[:, 1]])


# Slicers read STL as millimetres, and a generated model is about 2 units tall.
PRINT_MM = 100.0


def print_scale(model: Document) -> float:
    """What makes a small model PRINT_MM on its longest side; 1 when it has a real size."""
    import numpy as np

    points = np.concatenate([primitive.positions for primitive in model.primitives])
    longest = float(np.ptp(points, axis=0).max()) if len(points) else 0.0
    return PRINT_MM / longest if 0 < longest < 10 else 1.0


def write_stl(model: Document, scale: float = 1.0) -> bytes:
    import numpy as np

    triangles = np.concatenate(
        [_z_up(primitive.positions)[primitive.faces] for primitive in model.primitives]
    ).astype(np.float32) * np.float32(scale)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = (normals / np.where(length == 0, 1.0, length)).astype(np.float32)
    record = np.zeros(
        len(triangles), dtype=[("normal", "<f4", 3), ("corners", "<f4", (3, 3)), ("attr", "<u2")]
    )
    record["normal"] = normals
    record["corners"] = triangles
    header = b"RuinedFooocus binary STL".ljust(80, b" ")
    return header + struct.pack("<I", len(triangles)) + record.tobytes()


def _sample_texture(model: Document, primitive: Primitive):
    """Per-vertex RGBA (0-1) read from the base-colour texture at each UV, or None."""
    import numpy as np

    if primitive.material is None or primitive.material >= len(model.materials):
        return None
    material = model.materials[primitive.material]
    factor = np.array((list(material.base_color) + [1.0] * 4)[:4])
    if material.base_image is None or primitive.uvs is None:
        return np.tile(factor, (len(primitive.positions), 1))
    from PIL import Image

    data, _ = model.images[material.base_image]
    with Image.open(io.BytesIO(data)) as image:
        pixels = np.asarray(image.convert("RGBA"), dtype=np.float64) / 255.0
    height, width = pixels.shape[:2]
    u = np.mod(primitive.uvs[:, 0], 1.0)
    v = np.mod(primitive.uvs[:, 1], 1.0)
    x = np.clip((u * width).astype(np.int64), 0, width - 1)
    y = np.clip((v * height).astype(np.int64), 0, height - 1)
    return pixels[y, x] * factor


def write_ply(model: Document) -> tuple[bytes, bool]:
    """A binary PLY, and whether a texture was sampled into its vertex colours."""
    import numpy as np

    sampled = False
    positions, normals, uvs, colors, faces = [], [], [], [], []
    offset = 0
    all_normals = all(p.normals is not None for p in model.primitives)
    all_uvs = all(p.uvs is not None for p in model.primitives)
    for primitive in model.primitives:
        positions.append(_z_up(primitive.positions))
        if all_normals:
            normals.append(_z_up(primitive.normals))
        if all_uvs:
            uvs.append(np.column_stack([primitive.uvs[:, 0], 1.0 - primitive.uvs[:, 1]]))
        rgba = None
        if primitive.colors is not None:
            rgba = np.ones((len(primitive.positions), 4))
            rgba[:, : primitive.colors.shape[1]] = primitive.colors[:, :4]
        texture = _sample_texture(model, primitive)
        if texture is not None:
            if model.materials[primitive.material].base_image is not None:
                sampled = sampled or primitive.uvs is not None
            rgba = texture if rgba is None else rgba * texture
        colors.append(rgba if rgba is not None else np.ones((len(primitive.positions), 4)))
        faces.append(primitive.faces + offset)
        offset += len(primitive.positions)
    count = offset
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    if all_normals:
        fields += [("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if all_uvs:
        fields += [("s", "<f4"), ("t", "<f4")]
    fields += [("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1")]
    vertices = np.zeros(count, dtype=fields)
    stacked = np.concatenate(positions)
    vertices["x"], vertices["y"], vertices["z"] = stacked.T
    if all_normals:
        vertices["nx"], vertices["ny"], vertices["nz"] = np.concatenate(normals).T
    if all_uvs:
        vertices["s"], vertices["t"] = np.concatenate(uvs).T
    rgba = np.clip(np.round(np.concatenate(colors) * 255.0), 0, 255).astype(np.uint8)
    vertices["red"], vertices["green"], vertices["blue"], vertices["alpha"] = rgba.T
    triangles = np.concatenate(faces)
    face_records = np.zeros(len(triangles), dtype=[("n", "u1"), ("index", "<i4", 3)])
    face_records["n"] = 3
    face_records["index"] = triangles
    header = ["ply", "format binary_little_endian 1.0", "comment Exported by RuinedFooocus"]
    header.append(f"element vertex {count}")
    names = {"<f4": "float", "u1": "uchar"}
    header += [f"property {names[kind]} {name}" for name, kind in fields]
    header += [f"element face {len(triangles)}", "property list uchar int vertex_indices"]
    header.append("end_header")
    body = ("\n".join(header) + "\n").encode("ascii")
    return body + vertices.tobytes() + face_records.tobytes(), sampled


def _gltf_zip_files(source: Path, stem: str) -> dict[str, bytes]:
    document, binary = _read_container(source)
    buffers = document.get("buffers") or []
    if buffers and "uri" not in buffers[0]:
        buffers[0] = {"byteLength": len(binary), "uri": f"{stem}.bin"}
    files = {f"{stem}.gltf": json.dumps(document, indent=1).encode("utf-8")}
    if binary:
        files[f"{stem}.bin"] = binary
    return files


def _zip(target: Path, files: dict[str, bytes]):
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)


def export(source, fmt: str, dest_dir) -> dict:
    """Write ``source`` (GLB or glTF) as ``fmt`` in ``dest_dir``.

    Returns ``{"path": Path, "textures": [file names kept], "warnings": [text]}``."""
    fmt = str(fmt or "").lower()
    source = Path(source)
    if fmt not in FORMATS:
        raise MeshExportError(f"Unknown 3D export format: {fmt}")
    if fmt not in {item["format"] for item in formats_for(source)}:
        raise MeshExportError(f"A {source.suffix or 'file'} model cannot be exported as {fmt}.")
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(source.stem)
    warnings: list[str] = []
    textures: list[str] = []
    if fmt == "glb":
        target = dest_dir / f"{stem}.glb"
        shutil.copyfile(source, target)
        return {"path": target, "textures": textures, "warnings": warnings}
    if fmt == "gltf":
        target = dest_dir / f"{stem}-gltf.zip"
        _zip(target, _gltf_zip_files(source, stem))
        return {"path": target, "textures": textures, "warnings": warnings}
    model = read(source)
    if fmt == "obj":
        files = write_obj(model, stem)
        textures = [name for name in files if not name.endswith((".obj", ".mtl"))]
        target = dest_dir / f"{stem}-obj.zip"
        _zip(target, files)
    elif fmt == "stl":
        target = dest_dir / f"{stem}.stl"
        scale = print_scale(model)
        target.write_bytes(write_stl(model, scale))
        if scale != 1.0:
            warnings.append("Made 100 mm on its longest side. Your slicer can change the size.")
        if model.images or any(p.colors is not None for p in model.primitives):
            warnings.append("STL holds geometry only: colours and textures are not kept.")
    else:
        target = dest_dir / f"{stem}.ply"
        data, sampled = write_ply(model)
        target.write_bytes(data)
        if sampled:
            warnings.append(
                "PLY has no texture images: the base-colour texture was sampled into "
                "vertex colours (detail depends on the mesh's density)."
            )
    return {"path": target, "textures": textures, "warnings": warnings}
