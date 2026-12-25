import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ruinedfooocus.features.generation import mesh_rig, mesh_tools_pipeline as mt


def _box_mesh(center, size):
    """Return (verts, tris) for a closed axis-aligned box."""
    cx, cy, cz = center
    sx, sy, sz = size
    hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.uint32,
    )
    return verts, tris


def _build_apose_humanoid(duplicate_seam=True):
    """Build a synthetic A-pose humanoid mesh (torso, head, 2 separated arms, 2 separated legs)."""
    parts = [
        # Torso + pelvis
        _box_mesh((0.0, 0.98, 0.0), (0.28, 0.48, 0.16)),
        # Neck + head
        _box_mesh((0.0, 1.32, 0.0), (0.10, 0.10, 0.10)),
        _box_mesh((0.0, 1.50, 0.0), (0.18, 0.24, 0.18)),
        # Left arm (A-pose angled out to +X)
        _box_mesh((0.28, 1.15, 0.0), (0.24, 0.08, 0.08)),
        _box_mesh((0.46, 1.00, 0.0), (0.22, 0.07, 0.07)),
        # Right arm (A-pose angled out to -X)
        _box_mesh((-0.28, 1.15, 0.0), (0.24, 0.08, 0.08)),
        _box_mesh((-0.46, 1.00, 0.0), (0.22, 0.07, 0.07)),
        # Left leg (separated at +X)
        _box_mesh((0.10, 0.52, 0.0), (0.10, 0.44, 0.10)),
        _box_mesh((0.10, 0.15, 0.0), (0.09, 0.30, 0.09)),
        # Right leg (separated at -X)
        _box_mesh((-0.10, 0.52, 0.0), (0.10, 0.44, 0.10)),
        _box_mesh((-0.10, 0.15, 0.0), (0.09, 0.30, 0.09)),
    ]
    v_list, t_list = [], []
    offset = 0
    for v, t in parts:
        v_list.append(v)
        t_list.append(t + offset)
        offset += len(v)
    verts = np.concatenate(v_list, axis=0)
    tris = np.concatenate(t_list, axis=0)
    if duplicate_seam:
        # Duplicate the first 8 torso vertices to simulate split UV-seam vertices.
        verts = np.concatenate([verts, verts[:8].copy()], axis=0)
    return verts, tris


def _write_test_glb(path: Path, verts: np.ndarray, tris: np.ndarray) -> None:
    pos_raw = np.ascontiguousarray(verts, dtype="<f4").tobytes()
    idx_raw = np.ascontiguousarray(tris.ravel(), dtype="<u4").tobytes()
    binary = pos_raw + idx_raw
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "buffers": [{"byteLength": len(binary)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_raw)},
            {"buffer": 0, "byteOffset": len(pos_raw), "byteLength": len(idx_raw)},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": verts.min(axis=0).tolist(),
                "max": verts.max(axis=0).tolist(),
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": int(tris.size),
                "type": "SCALAR",
            },
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    mt._write_glb(path, doc, binary)


class MeshRigTests(unittest.TestCase):
    def test_detect_apose_and_write_valid_skinned_glb(self):
        verts, tris = _build_apose_humanoid(duplicate_seam=True)
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "char.glb"
            dst = Path(tmp) / "char_rigged.glb"
            _write_test_glb(src, verts, tris)
            spec = mesh_rig.rig_glb(src, dst, ground_pivot=True, target_height=1.65)
            self.assertIn(spec.pose, ("a-pose", "t-pose"))
            self.assertAlmostEqual(spec.height, 1.65, places=3)

            doc, binary = mt._read_glb(dst.read_bytes())
            self.assertEqual(len(doc["skins"]), 1)
            skin = doc["skins"][0]
            self.assertEqual(len(skin["joints"]), len(mesh_rig.BONE_HIERARCHY))
            self.assertEqual(doc["nodes"][0]["skin"], 0)
            self.assertIn(skin["skeleton"], doc["scenes"][0]["nodes"])

            prim = doc["meshes"][0]["primitives"][0]
            self.assertIn("JOINTS_0", prim["attributes"])
            self.assertIn("WEIGHTS_0", prim["attributes"])

            # Verify weights sum to 1.0 and UV-seam duplicate vertices have identical weights.
            w_acc = doc["accessors"][prim["attributes"]["WEIGHTS_0"]]
            w_bv = doc["bufferViews"][w_acc["bufferView"]]
            w_arr = np.frombuffer(
                binary,
                dtype="<f4",
                count=w_acc["count"] * 4,
                offset=w_bv["byteOffset"],
            ).reshape(-1, 4)
            row_sums = w_arr.sum(axis=1)
            np.testing.assert_allclose(row_sums, np.ones(len(verts)), atol=1e-4)
            # Last 8 vertices are exact UV-seam duplicates of the first 8.
            np.testing.assert_allclose(w_arr[:8], w_arr[-8:], atol=1e-6)

            j_acc = doc["accessors"][prim["attributes"]["JOINTS_0"]]
            j_bv = doc["bufferViews"][j_acc["bufferView"]]
            j_arr = np.frombuffer(
                binary,
                dtype="<u2",
                count=j_acc["count"] * 4,
                offset=j_bv["byteOffset"],
            ).reshape(-1, 4)
            np.testing.assert_array_equal(j_arr[:8], j_arr[-8:])

    def test_a_model_its_node_stands_up_is_rigged_standing(self):
        verts, tris = _build_apose_humanoid()
        half = 0.5**0.5
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "char.glb", Path(tmp) / "rigged.glb"
            # Stored lying down, in centimetres, as Blender and Sketchfab files often are.
            _write_test_glb(src, np.stack([verts[:, 0], -verts[:, 2], verts[:, 1]], 1) * 100, tris)
            doc, binary = mt._read_glb(src.read_bytes())
            doc["nodes"][0].update(rotation=[-half, 0, 0, half], scale=[0.01, 0.01, 0.01])
            mt._write_glb(src, doc, binary)
            spec = mesh_rig.rig_glb(src, dst, target_height=1.65)
            doc, binary = mt._read_glb(dst.read_bytes())
            points, _, _ = mesh_rig._extract_mesh_geometry(doc, binary)
        self.assertEqual(spec.pose, "a-pose")
        wanted = np.ptp(verts, axis=0) * 1.65 / np.ptp(verts[:, 1])
        np.testing.assert_allclose(np.ptp(points, axis=0), wanted, atol=1e-4)

    def test_a_failed_or_stopped_run_leaves_no_copy(self):
        class Interrupted(BaseException):
            pass

        def check(_gen_data):
            raise Interrupted

        verts, tris = _build_apose_humanoid()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "char.glb"
            with patch.object(mesh_rig.tempfile, "gettempdir", return_value=tmp):
                _write_test_glb(source, verts * [1, 0, 1], tris)  # Flat.
                with self.assertRaisesRegex(ValueError, "too small"):
                    mesh_rig.run(source, {}, {})
                _write_test_glb(source, verts, tris)
                with (
                    patch.object(mt, "_raise_if_stopped", check),
                    self.assertRaises(Interrupted),
                ):
                    mesh_rig.run(source, {}, {})
            self.assertEqual(list((Path(tmp) / "rf-mesh-tools").iterdir()), [])

    def test_a_wide_skirt_is_not_taken_for_the_arms(self):
        def cloud(low, high, count):
            return np.random.default_rng(3).uniform(low, high, (count, 3))

        def limb(start, end, count=600):
            along = np.linspace(0, 1, count)[:, None]
            middle = np.array(start) + along * (np.array(end) - np.array(start))
            return middle + cloud((-0.03,) * 3, (0.03,) * 3, count)

        parts = [
            cloud((-0.12, 0.9, -0.08), (0.12, 1.35, 0.08), 1500),
            cloud((-0.09, 1.38, -0.09), (0.09, 1.65, 0.09), 800),
            cloud((-0.32, 0.72, -0.2), (0.32, 0.9, 0.2), 6000),  # The skirt.
        ]
        for side in (1, -1):
            parts.append(limb((side * 0.17, 1.33, 0), (side * 0.42, 0.93, 0)))
            parts.append(limb((side * 0.08, 0.72, 0), (side * 0.08, 0.0, 0)))
        spec = mesh_rig.detect_humanoid_skeleton(np.concatenate(parts))
        for suffix in ("L", "R"):
            elbow = spec.heads[mesh_rig.BONE_INDEX[f"LowerArm.{suffix}"]][1]
            hand = spec.heads[mesh_rig.BONE_INDEX[f"Hand.{suffix}"]][1]
            self.assertGreater(elbow, hand + 0.04)

    def test_mesh_tools_registers_rig_action(self):
        from ruinedfooocus.features.image_processing import mesh_tools

        self.assertEqual(mt.tool("mesh:rig"), "rig")
        self.assertEqual(mt.source_suffixes("rig"), (".glb",))
        rows = mesh_tools.editor_rows("en")
        rig_rows = [r for r in rows if r["template"] == "mesh:rig"]
        self.assertEqual(len(rig_rows), 1)
        self.assertEqual(rig_rows[0]["makes"], "3d")


if __name__ == "__main__":
    unittest.main()
