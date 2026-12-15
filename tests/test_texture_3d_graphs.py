"""Texturing a 3D model headless: a mesh instead of the viewport's camera, and an
unwrap step for meshes without UVs (Hunyuan3D's output into UltraTex)."""

import json
import struct
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct


class _Loader:
    RETURN_NAMES = ["model_3d", "model_3d_info", "camera_info", "width", "height"]


class _Orbit:
    @staticmethod
    def INPUT_TYPES():
        return {"required": {"camera_info": ("LOAD3D_CAMERA,MESH", {})}}


class _CameraOnly:
    @staticmethod
    def INPUT_TYPES():
        return {"required": {"camera_info": ("LOAD3D_CAMERA", {})}}


def _glb(path: Path, with_uvs: bool):
    attributes = {"POSITION": 0, **({"TEXCOORD_0": 1} if with_uvs else {})}
    document = json.dumps({"meshes": [{"primitives": [{"attributes": attributes}]}]}).encode()
    document += b" " * (-len(document) % 4)
    path.write_bytes(
        b"glTF"
        + struct.pack("<II", 2, 20 + len(document))
        + struct.pack("<I", len(document))
        + b"JSON"
        + document
    )


def _graph():
    return {
        "234": {
            "class_type": "Load3DAdvanced",
            "inputs": {"model_file": "m.glb", "viewport_state": ""},
        },
        "11": {"class_type": "Get3DComponents", "inputs": {"model_3d": ["234", 0]}},
        "18": {"class_type": "CreateCameraOrbit", "inputs": {"camera_info": ["234", 2]}},
        "13": {"class_type": "RenderMesh", "inputs": {"mesh": ["11", 0]}},
        "22": {"class_type": "BakeTextureFromViews", "inputs": {"mesh": ["11", 0]}},
    }


class Texture3DGraphTests(unittest.TestCase):
    def setUp(self):
        mappings = {"Load3DAdvanced": _Loader, "CreateCameraOrbit": _Orbit, "Other": _CameraOnly}
        patcher = patch.dict(
            sys.modules, {"nodes": types.SimpleNamespace(NODE_CLASS_MAPPINGS=mappings)}
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_the_orbit_gets_the_mesh_when_there_is_no_viewport_camera(self):
        prompt = _graph()
        ct._frame_mesh_without_viewport(prompt)
        self.assertEqual(prompt["18"]["inputs"]["camera_info"], ["11", 0])

    def test_a_given_camera_or_a_camera_only_input_is_kept(self):
        prompt = _graph()
        prompt["234"]["inputs"]["viewport_state"] = {"camera_info": {"position": {}}}
        ct._frame_mesh_without_viewport(prompt)
        self.assertEqual(prompt["18"]["inputs"]["camera_info"], ["234", 2])
        prompt = _graph()
        prompt["18"]["class_type"] = "Other"
        ct._frame_mesh_without_viewport(prompt)
        self.assertEqual(prompt["18"]["inputs"]["camera_info"], ["234", 2])

    def test_a_mesh_without_uvs_is_unwrapped_before_texturing(self):
        with tempfile.TemporaryDirectory() as folder:
            _glb(Path(folder) / "m.glb", with_uvs=False)
            prompt = _graph()
            fake = types.SimpleNamespace(get_input_directory=lambda: folder)
            with patch.dict(sys.modules, {"folder_paths": fake}):
                ct._unwrap_mesh_without_uvs(prompt, {ct.MEDIA_MODEL_KEY: "m.glb"})
        self.assertEqual(prompt["rf-unwrap-11"]["class_type"], "UnwrapMesh")
        self.assertEqual(prompt["rf-unwrap-11"]["inputs"]["mesh"], ["11", 0])
        for key in ("13", "22"):
            self.assertEqual(prompt[key]["inputs"]["mesh"], ["rf-unwrap-11", 0])

    def test_a_mesh_with_uvs_is_left_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            _glb(Path(folder) / "m.glb", with_uvs=True)
            prompt = _graph()
            fake = types.SimpleNamespace(get_input_directory=lambda: folder)
            with patch.dict(sys.modules, {"folder_paths": fake}):
                ct._unwrap_mesh_without_uvs(prompt, {ct.MEDIA_MODEL_KEY: "m.glb"})
        self.assertNotIn("rf-unwrap-11", prompt)

    def test_uv_detection_reads_obj_and_glb(self):
        with tempfile.TemporaryDirectory() as folder:
            obj = Path(folder) / "a.obj"
            obj.write_text("v 0 0 0\nvt 0 0\nf 1/1 1/1 1/1\n")
            self.assertTrue(ct._mesh_has_uvs(obj))
            obj.write_text("v 0 0 0\nf 1 1 1\n")
            self.assertFalse(ct._mesh_has_uvs(obj))
            stl = Path(folder) / "a.stl"
            stl.write_bytes(b"solid")
            self.assertFalse(ct._mesh_has_uvs(stl))


if __name__ == "__main__":
    unittest.main()
