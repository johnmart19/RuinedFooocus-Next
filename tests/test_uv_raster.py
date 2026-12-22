"""RF's fast UV rasterizer gives ComfyUI's own result."""

from pathlib import Path
import sys
import unittest

import numpy as np

from ruinedfooocus.backends.comfy import uv_raster

COMFY = Path(__file__).parents[1] / "repositories" / "ComfyUI"


@unittest.skipUnless(COMFY.is_dir(), "ComfyUI is not installed")
class UvRasterTests(unittest.TestCase):
    def setUp(self):
        if str(COMFY) not in sys.path:
            sys.path.insert(0, str(COMFY))
            self.addCleanup(sys.path.remove, str(COMFY))
        import comfy.cli_args

        comfy.cli_args.args.cpu = True

    def compare(self, faces, uvs, size):
        import torch

        from comfy_extras import nodes_mesh_postprocess as nodes

        original = getattr(
            nodes, "_rf_original_rasterize_uv_barycentric", nodes._rasterize_uv_barycentric
        )
        expected = original(faces, uvs, size)
        found = uv_raster.rasterize(faces, uvs, size)
        self.assertTrue(torch.equal(expected[2], found[2]))
        self.assertTrue(torch.equal(expected[0], found[0]))
        self.assertLess(float((expected[1] - found[1]).abs().max()), 1e-3)

    def test_overlapping_small_and_large_triangles(self):
        random = np.random.default_rng(3)
        corners = random.random((400, 1, 2)) + random.normal(0, 0.02, (400, 3, 2))
        corners[:4] = random.random((4, 3, 2))
        corners[5] = corners[5, :1]  # Without an area.
        uvs = np.clip(corners, 0, 1).reshape(-1, 2)
        faces = np.arange(1200).reshape(-1, 3)
        self.compare(faces, uvs, 256)
        batch, uv_raster.BATCH = uv_raster.BATCH, 700
        try:
            self.compare(faces, uvs, 256)
        finally:
            uv_raster.BATCH = batch

    def test_a_mesh_without_faces(self):
        self.compare(np.zeros((0, 3), np.int64), np.zeros((0, 2), np.float32), 64)

    def test_install_replaces_it_once_and_keeps_the_original(self):
        from comfy_extras import nodes_mesh_postprocess as nodes

        own = nodes._rasterize_uv_barycentric
        self.addCleanup(setattr, nodes, "_rasterize_uv_barycentric", own)
        uv_raster.install()
        uv_raster.install()
        self.assertIs(nodes._rasterize_uv_barycentric, uv_raster.rasterize)
        self.assertIsNot(nodes._rf_original_rasterize_uv_barycentric, uv_raster.rasterize)


if __name__ == "__main__":
    unittest.main()
