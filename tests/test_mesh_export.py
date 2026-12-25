"""3D export for Blender, Unity and other tools: a tiny textured GLB built here."""

import io
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest import mock
import zipfile

import numpy as np
from PIL import Image

from ruinedfooocus.core import mesh_export


def _png(colour):
    buffer = io.BytesIO()
    Image.new("RGB", (2, 2), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def _textured_glb(path, *, extensions_used=None):
    """A quad (two triangles) with normals, UVs, a red base-colour texture and a
    metallic-roughness texture, under a node moved 1 m up."""
    positions = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4")
    normals = np.array([[0, 0, 1]] * 4, dtype="<f4")
    uvs = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype="<f4")
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u2")
    images = [_png((255, 0, 0)), _png((0, 128, 255))]
    chunks, views, offset = [], [], 0
    for blob in (positions.tobytes(), normals.tobytes(), uvs.tobytes(), indices.tobytes(), *images):
        pad = b"\0" * (-len(blob) % 4)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(blob)})
        chunks.append(blob + pad)
        offset += len(blob) + len(pad)
    binary = b"".join(chunks)
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "translation": [0, 1, 0], "name": "Quad"}],
        "meshes": [
            {
                "name": "Quad",
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                        "indices": 3,
                        "material": 0,
                    }
                ],
            }
        ],
        "materials": [
            {
                "name": "Painted",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                    "metallicFactor": 0.0,
                },
            }
        ],
        "textures": [{"source": 0}, {"source": 1}],
        "images": [
            {"bufferView": 4, "mimeType": "image/png"},
            {"bufferView": 5, "mimeType": "image/png"},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": 4, "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}],
    }
    if extensions_used:
        document["extensionsUsed"] = extensions_used
    chunk = json.dumps(document).encode()
    chunk += b" " * (-len(chunk) % 4)
    body = struct.pack("<II", len(chunk), 0x4E4F534A) + chunk
    body += struct.pack("<II", len(binary), 0x004E4942) + binary
    path.write_bytes(b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body)
    return path


class MeshExportTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.glb = _textured_glb(self.dir / "chair.glb")
        self.out = self.dir / "out"

    def test_formats(self):
        self.assertEqual(
            [item["format"] for item in mesh_export.formats_for(self.glb)],
            ["glb", "gltf", "obj", "stl", "ply"],
        )
        self.assertEqual(mesh_export.formats_for(self.dir / "clip.mp4"), [])
        with self.assertRaises(mesh_export.MeshExportError):
            mesh_export.export(self.glb, "fbx", self.out)

    def test_obj_zip_keeps_textures(self):
        result = mesh_export.export(self.glb, "obj", self.out)
        with zipfile.ZipFile(result["path"]) as archive:
            names = set(archive.namelist())
            obj = archive.read("chair.obj").decode()
            mtl = archive.read("chair.mtl").decode()
            for line in mtl.splitlines():
                if line.startswith("map_"):
                    referenced = line.split()[-1]
                    self.assertIn(referenced, names, line)
                    Image.open(io.BytesIO(archive.read(referenced))).verify()
            base = next(line for line in mtl.splitlines() if line.startswith("map_Kd"))
            texture = Image.open(io.BytesIO(archive.read(base.split()[-1]))).convert("RGB")
            self.assertEqual(texture.getpixel((0, 0)), (255, 0, 0))
        self.assertIn("mtllib chair.mtl", obj)
        self.assertIn("usemtl Painted", obj)
        self.assertIn("map_Pr", mtl)
        self.assertIn("map_Pm", mtl)
        self.assertEqual(sum(line.startswith("f ") for line in obj.splitlines()), 2)
        vertices = [line.split()[1:] for line in obj.splitlines() if line.startswith("v ")]
        # The node's translation is applied: the quad sits 1 m higher.
        self.assertEqual(min(float(v[1]) for v in vertices), 1.0)
        # V is flipped for OBJ's bottom-left UV origin.
        self.assertIn("vt 0.000000 0.000000", obj)
        self.assertIn("f 1/1/1 2/2/2 3/3/3", obj)
        self.assertTrue(result["textures"])

    def test_obj_materials_with_one_name_stay_apart(self):
        flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        faces, uvs = np.array([[0, 1, 2]]), np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)

        def part(material):
            return mesh_export.Primitive(flat, faces, uvs=uvs, material=material)

        model = mesh_export.Document(
            primitives=[part(0), part(1), part(None)],
            materials=[
                mesh_export.Material("Material", base_image=0),
                mesh_export.Material("Material", base_image=1),
            ],
            images=[(_png("red"), "image/png"), (_png("blue"), "image/png")],
        )
        files = mesh_export.write_obj(model, "two")
        mtl = files["two.mtl"].decode()
        used = [
            line.split()[1]
            for line in files["two.obj"].decode().splitlines()
            if line.startswith("usemtl")
        ]
        self.assertEqual(used, ["Material", "Material_2", "no_material"])
        for name in used:
            self.assertEqual(mtl.count(f"newmtl {name}\n"), 1)
        own = mtl.split("newmtl Material_2\n")[1].split("newmtl")[0]
        self.assertIn("map_Kd two_texture1.png", own)

    def test_obj_is_see_through_only_where_the_model_is(self):
        picture = Image.new("RGBA", (2, 1), (10, 10, 10, 255))
        picture.putpixel((1, 0), (10, 10, 10, 0))
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG")
        flat = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float64)
        part = mesh_export.Primitive(flat, np.array([[0, 1, 2]]), uvs=flat[:, :2], material=0)
        for mode in ("OPAQUE", "BLEND"):
            material = mesh_export.Material("m", base_image=0, alpha_mode=mode)
            model = mesh_export.Document([part], [material], [(buffer.getvalue(), "image/png")])
            files = mesh_export.write_obj(model, "leaf")
            mtl = files["leaf.mtl"].decode()
            if mode == "OPAQUE":
                self.assertNotIn("map_d", mtl)
                continue
            name = next(line for line in mtl.splitlines() if line.startswith("map_d")).split()[1]
            alpha = Image.open(io.BytesIO(files[name]))
            self.assertEqual([alpha.getpixel((x, 0)) for x in (0, 1)], [255, 0])

    def test_stl_and_ply(self):
        stl = mesh_export.export(self.glb, "stl", self.out)
        self.assertEqual(stl["path"].stat().st_size, 84 + 50 * 2)
        self.assertTrue(stl["warnings"])
        # Slicers read millimetres: 100 on the longest side, not 1.
        import numpy as np

        corners = np.frombuffer(
            stl["path"].read_bytes()[84:],
            dtype=[("n", "<f4", 3), ("c", "<f4", (3, 3)), ("a", "<u2")],
        )["c"].reshape(-1, 3)
        self.assertAlmostEqual(float(np.ptp(corners, axis=0).max()), 100.0, places=2)
        ply = mesh_export.export(self.glb, "ply", self.out)
        data = ply["path"].read_bytes()
        header, _, body = data.partition(b"end_header\n")
        self.assertIn(b"element vertex 4", header)
        self.assertIn(b"element face 2", header)
        self.assertIn(b"property uchar red", header)
        vertex = np.frombuffer(
            body[: 4 * 36],
            dtype=[
                ("p", "<f4", 3),
                ("n", "<f4", 3),
                ("st", "<f4", 2),
                ("rgba", "u1", 4),
            ],
        )
        # The red texture became the vertex colours.
        self.assertEqual(vertex["rgba"][0].tolist(), [255, 0, 0, 255])
        # Z up: glTF's +Y (raised by the node) is +Z here.
        self.assertEqual(vertex["p"][:, 2].min(), 1.0)
        self.assertTrue(ply["warnings"])

    def test_glb_copy_and_gltf_zip(self):
        copy = mesh_export.export(self.glb, "glb", self.out)
        self.assertEqual(copy["path"].read_bytes(), self.glb.read_bytes())
        gltf = mesh_export.export(self.glb, "gltf", self.out)
        with zipfile.ZipFile(gltf["path"]) as archive:
            document = json.loads(archive.read("chair.gltf"))
            self.assertIn(document["buffers"][0]["uri"], archive.namelist())

    def test_compressed_model_is_refused(self):
        compressed = _textured_glb(
            self.dir / "draco.glb", extensions_used=["KHR_draco_mesh_compression"]
        )
        with self.assertRaises(mesh_export.MeshExportError):
            mesh_export.export(compressed, "obj", self.out)

    def test_route_grants_guest_and_returns_url(self):
        from ruinedfooocus.server.routes import media

        with (
            mock.patch.object(media, "_resolve_allowed_file", return_value=self.glb),
            mock.patch.object(media, "_conversion_folder", return_value=self.out / "x"),
            mock.patch(
                "ruinedfooocus.integrations.media_paths.media_file_url",
                side_effect=lambda path: "/media?path=" + str(path),
            ),
            mock.patch("ruinedfooocus.server.security_policy.grant") as grant,
        ):
            response = media.export_mesh(media.MeshExportRequest(path="x", format="OBJ"))
            formats = media.mesh_export_formats(path="x")
        self.assertEqual(response["filename"], "chair-obj.zip")
        self.assertEqual(response["format"], "obj")
        self.assertTrue(Path(response["path"]).is_file())
        self.assertTrue(response["url"])
        grant.assert_called_once()
        self.assertEqual(len(formats["formats"]), 5)


if __name__ == "__main__":
    unittest.main()
