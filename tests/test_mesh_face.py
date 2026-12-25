"""Redrawing a 3D character's face: where it looks, what it paints, what it keeps."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from ruinedfooocus.features.generation import mesh_face
from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb, _write_glb
from ruinedfooocus.features.image_processing import face_finder


class MeshFaceTests(unittest.TestCase):
    def test_the_head_view_is_centred_on_the_face(self):
        box = (900, 200, 1000, 320)
        height, x, y = mesh_face.head_view(box, 2048)
        self.assertAlmostEqual(height, 120 * mesh_face.HEAD / 2048)
        self.assertAlmostEqual(x, 950 / 2048 - 0.5)
        self.assertGreater(y, 0.5 - 260 / 2048)
        mask = mesh_face.face_mask(box, (height, x, y), 2048)
        self.assertEqual(mask.getpixel((512, 540)), (255, 255, 255))
        for corner in ((0, 0), (1023, 0), (0, 1023), (1023, 1023)):
            self.assertEqual(mask.getpixel(corner), (0, 0, 0))

    def test_the_head_replaces_the_source_picture_and_the_result_is_baked(self):
        drawing = {
            "1": {"class_type": "LoadImage", "inputs": {"image": "mask.png"}},
            "2": {"class_type": "VAEEncode", "inputs": {"pixels": ["1", 0], "vae": ["9", 0]}},
            "3": {"class_type": "VAEDecode", "inputs": {"samples": ["2", 0], "vae": ["9", 0]}},
            "4": {"class_type": "SaveImage", "inputs": {"images": ["3", 0]}},
        }
        prompt, outputs = mesh_face.redraw_graph("a.glb", (0.1, 0, 0.4), "mask.png", drawing, ["4"])
        self.assertEqual(prompt["2"]["inputs"]["pixels"], ["face:head", 0])
        bake = prompt["face:colour"]["inputs"]
        paint = prompt["face:paint"]["inputs"]
        self.assertEqual(paint["destination"], ["face:old", 0])
        self.assertEqual(prompt["face:area"]["inputs"]["images"], ["face:mask_file", 0])
        self.assertEqual(bake["images"], ["3", 0])
        self.assertEqual(bake["camera_info"], prompt["face:head"]["inputs"]["camera_info"])
        self.assertNotIn("1", prompt)
        self.assertNotIn("4", prompt)
        self.assertEqual(outputs, ["face:save", "face:save_drawn"])
        self.assertEqual(prompt["face:save_drawn"]["inputs"]["images"], ["3", 0])
        json.dumps(prompt)

    def test_a_face_with_new_cracks_is_not_kept(self):
        plain = Image.new("RGB", (400, 400), (240, 210, 195))
        cracked = plain.copy()
        for x in (180, 200, 220):
            ImageDraw.Draw(cracked).line((x, 60, x, 340), fill=(20, 10, 10), width=2)
        area = np.zeros((400, 400), bool)
        area[50:350, 100:300] = True
        with patch.object(face_finder, "find_faces", return_value=[(100, 50, 300, 350)]):
            self.assertTrue(mesh_face.is_worse(plain, cracked, area))
            self.assertFalse(mesh_face.is_worse(cracked, plain, area))
            # Lines that were drawn are no cracks, also when they lie a little beside.
            beside = Image.fromarray(np.roll(np.asarray(cracked), 2, axis=1))
            self.assertFalse(mesh_face.is_worse(cracked, beside, area))
        with patch.object(face_finder, "find_faces", return_value=[]):
            self.assertTrue(mesh_face.is_worse(plain, plain, area))

    def test_only_the_colour_picture_changes(self):
        parts = [b"VERTICES", b"OLDCOLOUR", b"ROUGHNESS"]
        views, packed = [], b""
        for part in parts:
            views.append({"buffer": 0, "byteOffset": len(packed), "byteLength": len(part)})
            packed += part + b"\0" * (-len(part) % 4)
        document = {
            "buffers": [{"byteLength": len(packed)}],
            "bufferViews": views,
            "images": [{"bufferView": 1, "mimeType": "image/webp"}, {"bufferView": 2}],
            "textures": [{"source": 0}, {"source": 1}],
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorTexture": {"index": 0},
                        "metallicRoughnessTexture": {"index": 1},
                    }
                }
            ],
        }
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "a.glb"), Path(folder, "b.glb")
            picture = Path(folder, "new.png")
            picture.write_bytes(b"A LONGER NEW COLOUR")
            _write_glb(source, document, packed)
            self.assertTrue(mesh_face.has_texture(source))
            mesh_face.with_texture(source, picture, target)
            result, binary = _read_glb(target.read_bytes())
        found = [
            binary[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]
            for v in result["bufferViews"]
        ]
        self.assertEqual(found, [parts[0], b"A LONGER NEW COLOUR", parts[2]])
        self.assertEqual(result["images"][0]["mimeType"], "image/png")

    def test_a_webp_colour_picture_is_replaced_by_a_png(self):
        webp = "EXT_texture_webp"
        document = {
            "buffers": [{"byteLength": 8}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 8}],
            "images": [{"bufferView": 0, "mimeType": "image/webp"}],
            "textures": [{"extensions": {webp: {"source": 0}}}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "extensionsUsed": [webp],
            "extensionsRequired": [webp],
        }
        with tempfile.TemporaryDirectory() as folder:
            source, target = Path(folder, "a.glb"), Path(folder, "b.glb")
            picture = Path(folder, "new.png")
            picture.write_bytes(b"NEW")
            _write_glb(source, document, b"OLDWEBP!")
            self.assertTrue(mesh_face.has_texture(source))
            mesh_face.with_texture(source, picture, target)
            result, _ = _read_glb(target.read_bytes())
            # A picture no reader here opens (KTX2) is no colour picture.
            document["textures"] = [{"extensions": {"KHR_texture_basisu": {"source": 0}}}]
            _write_glb(source, document, b"OLDKTX2!")
            self.assertFalse(mesh_face.has_texture(source))
        self.assertEqual(result["textures"], [{"source": 0}])
        self.assertNotIn("extensionsUsed", result)
        self.assertNotIn("extensionsRequired", result)


if __name__ == "__main__":
    unittest.main()
