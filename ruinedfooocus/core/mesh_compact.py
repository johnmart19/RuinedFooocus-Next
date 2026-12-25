"""Smaller GLB files that every program still opens.

ComfyUI writes textures as PNG: an 8K colour and a 4K normal picture take 50 MB. As JPEG,
which is part of glTF itself (Blender, Unity, Godot, Unreal and three.js read it without an
extension), they take a third, with no difference to see at this quality. Metal, roughness and shadow
hold no fine detail and are kept at 2K. The shape is not touched.
"""

import io
from pathlib import Path

QUALITY = 93
MATERIAL_SIDE = 2048
WORTH = 300_000  # Smaller pictures stay as they are.


def as_jpeg(data, side=None) -> bytes | None:
    """The picture as JPEG with full colour resolution (at most ``side`` pixels), or None when it has transparency or
    would not get smaller."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        if image.format == "JPEG":
            return None
        if "A" in image.getbands() and image.getchannel("A").getextrema()[0] < 255:
            return None
        packed = io.BytesIO()
        image = image.convert("RGB")
        if side and max(image.size) > side:
            image.thumbnail((side, side), Image.Resampling.BOX)
        image.save(packed, "JPEG", quality=QUALITY, subsampling=0)
    return packed.getvalue() if packed.tell() < len(data) else None


def _material_pictures(document) -> dict:
    """{buffer view: largest side} of the pictures that hold only metal, roughness and
    shadow."""
    fine, plain = set(), set()
    for material in document.get("materials") or []:
        pbr = material.get("pbrMetallicRoughness") or {}
        for group, refs in (
            (fine, (pbr.get("baseColorTexture"), material.get("normalTexture"))),
            (fine, (material.get("emissiveTexture"),)),
            (plain, (pbr.get("metallicRoughnessTexture"), material.get("occlusionTexture"))),
        ):
            group.update(document["textures"][ref["index"]].get("source") for ref in refs if ref)
    images = document.get("images") or []
    return {images[i].get("bufferView"): MATERIAL_SIDE for i in plain - fine if i is not None}


def compact(path) -> bool:
    """Store the large PNG pictures of a GLB as JPEG, in place. False when nothing changed."""
    from concurrent.futures import ThreadPoolExecutor

    from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb, _write_glb

    path = Path(path)
    read = _read_glb(path.read_bytes())
    if read is None or len(read[0].get("buffers") or []) != 1:
        return False
    document, binary = read
    views = document.get("bufferViews") or []

    def data_of(view):
        start = view.get("byteOffset", 0)
        return binary[start : start + view["byteLength"]]

    materials = _material_pictures(document)
    large = {
        image["bufferView"]: image
        for image in document.get("images") or []
        if image.get("mimeType") == "image/png"
        and "bufferView" in image
        and views[image["bufferView"]]["byteLength"] > WORTH
    }
    with ThreadPoolExecutor(3) as pool:
        packed = pool.map(lambda view: as_jpeg(data_of(views[view]), materials.get(view)), large)
        new = {view: data for view, data in zip(large, packed, strict=True) if data}
    if not new:
        return False
    whole = bytearray()
    for index, view in enumerate(views):
        data = new.get(index) or data_of(view)
        view["byteOffset"], view["byteLength"] = len(whole), len(data)
        whole += data + b"\0" * (-len(data) % 4)
        if index in new:
            large[index]["mimeType"] = "image/jpeg"
    document["buffers"][0]["byteLength"] = len(whole)
    _write_glb(path, document, bytes(whole))
    return True
