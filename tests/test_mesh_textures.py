"""Textures of a finished model: packed as JPEG, and carried over to a new UV layout."""

import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from ruinedfooocus.backends.comfy import mesh_nodes, uv_raster
from ruinedfooocus.core import mesh_compact
from ruinedfooocus.features.generation import mesh_tools_pipeline as mt


def _png(size, mode="RGB", seed=0):
    noise = np.random.default_rng(seed).integers(0, 256, (*size, len(mode)), np.uint8)
    packed = io.BytesIO()
    Image.fromarray(noise, mode).save(packed, "PNG")
    return packed.getvalue()


class PackedTests(unittest.TestCase):
    def pack(self, pictures, material):
        views, whole = [], bytearray()
        for data in pictures:
            views.append({"buffer": 0, "byteOffset": len(whole), "byteLength": len(data)})
            whole += data + b"\0" * (-len(data) % 4)
        document = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(whole)}],
            "bufferViews": views,
            "images": [{"bufferView": i, "mimeType": "image/png"} for i in range(len(views))],
            "textures": [{"source": i} for i in range(len(views))],
            "materials": [material],
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.glb")
            mt._write_glb(path, document, bytes(whole))
            changed = mesh_compact.compact(path)
            read, binary = mt._read_glb(path.read_bytes())
        return changed, [
            (
                image["mimeType"],
                Image.open(io.BytesIO(binary[view["byteOffset"] :][: view["byteLength"]])).size,
            )
            for image, view in zip(read["images"], read["bufferViews"], strict=True)
        ]

    def test_large_pictures_become_jpeg_and_plain_maps_smaller(self):
        material = {
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicRoughnessTexture": {"index": 1},
            }
        }
        with patch.object(mesh_compact, "MATERIAL_SIDE", 256):
            changed, images = self.pack([_png((512, 512)), _png((512, 512))], material)
        self.assertTrue(changed)
        self.assertEqual(images, [("image/jpeg", (512, 512)), ("image/jpeg", (256, 256))])

    def test_transparent_and_small_pictures_stay(self):
        material = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
        changed, images = self.pack([_png((512, 512), "RGBA"), _png((8, 8))], material)
        self.assertFalse(changed)
        self.assertEqual([kind for kind, _size in images], ["image/png"] * 2)


def _sheet(flip=False):
    """Two squares, one a hair behind the other and facing away, side by side in the UVs:
    ``flip`` lays them out the other way round."""
    v = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=torch.float32)
    behind = v - torch.tensor([0, 0, 0.001])
    uv = torch.tensor([[0.02, 0.02], [0.48, 0.02], [0.02, 0.98], [0.48, 0.98]])
    other = uv + torch.tensor([0.5, 0])
    front = torch.tensor([[0, 1, 2], [1, 3, 2]])
    return SimpleNamespace(
        parts=(
            torch.cat([v, behind]),
            torch.cat([front, front.flip(1) + 4]),
            None,
            torch.cat([other, uv] if flip else [uv, other]),
            None,
        ),
        texture=None,
        metallic_roughness=None,
    )


class TransferTests(unittest.TestCase):
    def test_each_spot_takes_the_colour_of_the_surface_facing_its_way(self):
        package = ModuleType("comfy_extras.nodes_save_3d")
        package.get_mesh_batch_item = lambda mesh, _index: mesh.parts
        modules = {"comfy_extras": ModuleType("comfy_extras"), package.__name__: package}
        source = _sheet()
        source.texture = torch.zeros(1, 64, 64, 3)
        source.texture[:, :, :32, 0] = 1  # The front red, the back blue.
        source.texture[:, :, 32:, 2] = 1
        source.metallic_roughness = torch.full((1, 4, 4, 3), 0.25)
        raster = uv_raster.rasterize
        with (
            patch.dict(sys.modules, modules),
            patch.object(uv_raster, "rasterize", lambda *given: raster(*given, device="cpu")),
        ):
            base, metallic, rough = mesh_nodes.RFTextureFromMesh().transfer(
                _sheet(flip=True), source, 64
            )
        self.assertEqual(tuple(base.shape), (1, 64, 64, 3))
        np.testing.assert_allclose(base[0, 30, 48], (1, 0, 0), atol=0.01)
        np.testing.assert_allclose(base[0, 30, 16], (0, 0, 1), atol=0.01)
        # Beside the islands too: no black edge comes in when the model is small on screen.
        self.assertGreater(float(base[0].sum(-1).min()), 0.9)
        np.testing.assert_allclose(metallic, 0.25, atol=0.01)
        np.testing.assert_allclose(rough, 0.25, atol=0.01)


if __name__ == "__main__":
    unittest.main()
