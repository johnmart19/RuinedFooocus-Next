"""The Editor's GPU mesh tools: the ComfyUI graphs they build, which engine runs a
job (ComfyUI on the GPU first, Sculta on the CPU as the fallback, ComfyUI on the
CPU without Sculta) and how the jobs API takes them. No ComfyUI or GPU runs here."""

from contextlib import contextmanager
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import ruinedfooocus.app  # noqa: F401 (its worker module is stood in for below)
from ruinedfooocus.backends.sculta import runtime
from ruinedfooocus.core import media_files, mesh_export
from ruinedfooocus.features.generation import mesh_tools_pipeline as mt

from tests.test_sculta import _glb


def _inputs(prompt, key):
    return prompt[key]["inputs"]


class GraphTests(unittest.TestCase):
    def test_optimize_mends_reduces_unwraps_and_bakes_the_full_material(self):
        prompt, outputs = mt.graph(
            "decimate", "3d/m.glb", {"percent": 25, "resolution": "4096"}, 142_254, "pbr"
        )
        self.assertEqual(outputs, ["save"])
        self.assertEqual(_inputs(prompt, "load")["model_file"], "3d/m.glb")
        # Mend, reduce, lay out: weld -> fill holes -> decimate -> unwrap.
        self.assertEqual(_inputs(prompt, "weld")["mesh"], ["mesh", 0])
        self.assertEqual(_inputs(prompt, "holes")["mesh"], ["weld", 0])
        self.assertEqual(_inputs(prompt, "tool")["mesh"], ["holes", 0])
        self.assertEqual(_inputs(prompt, "tool")["target_face_count"], 35_563)
        self.assertEqual(_inputs(prompt, "unwrap")["mesh"], ["tool", 0])
        self.assertEqual(_inputs(prompt, "unwrap")["resolution"], 4096)
        self.assertNotIn("remesh", prompt)
        # Colours, metal and roughness: looked up on the original, for the new layout.
        textures = _inputs(prompt, "textures")
        self.assertEqual(prompt["textures"]["class_type"], "RFTextureFromMesh")
        self.assertEqual((textures["mesh"], textures["source"]), (["unwrap", 0], ["mesh", 0]))
        self.assertEqual(textures["resolution"], 4096)
        # Detail from the dense original.
        self.assertEqual(_inputs(prompt, "bake_normals")["high_poly"], ["mesh", 0])
        self.assertEqual(_inputs(prompt, "bake_normals")["low_poly"], ["unwrap", 0])
        self.assertEqual(_inputs(prompt, "bake_normals")["resolution"], 4096)
        self.assertEqual(_inputs(prompt, "bake_ao")["resolution"], 1024)
        self.assertEqual(_inputs(prompt, "bake_ao")["samples"], 64)
        apply = _inputs(prompt, "apply")
        self.assertEqual(apply["mesh"], ["unwrap", 0])
        self.assertEqual(
            [apply[name] for name in ("base_color", "metallic", "roughness")],
            [["textures", 0], ["textures", 1], ["textures", 2]],
        )
        self.assertEqual(apply["normal_map"], ["bake_normals", 0])
        self.assertEqual(apply["occlusion"], ["bake_ao", 0])
        self.assertEqual(_inputs(prompt, "normals")["mesh"], ["apply", 0])
        self.assertEqual(_inputs(prompt, "save")["mesh"], ["normals", 0])
        with self.assertRaises(ValueError):
            mt.graph("decimate", "3d/m.glb", {"percent": 25}, None)

    def test_without_material_maps_the_material_stays_matte(self):
        prompt, _ = mt.graph("decimate", "m", {}, 1000, "texture")
        self.assertEqual(_inputs(prompt, "apply")["base_color"], ["textures", 0])
        self.assertEqual(_inputs(prompt, "roughness")["color"], 0xB4B4B4)
        untextured, _ = mt.graph("decimate", "m", {}, 1000, None)
        self.assertNotIn("textures", untextured)
        self.assertEqual(_inputs(untextured, "apply")["base_color"], ["base", 0])
        # Detail is baked either way.
        self.assertIn("bake_normals", untextured)

    def test_repair_rebuilds_one_closed_surface_first(self):
        prompt, _ = mt.graph("decimate", "m", {"repair": True}, 1000, None)
        remesh = _inputs(prompt, "remesh")
        self.assertEqual((remesh["mesh"], remesh["sign_mode"]), (["holes", 0], "solid"))
        self.assertEqual(_inputs(prompt, "tool")["mesh"], ["remesh", 0])

    def test_shape_only_skips_the_bake(self):
        prompt, _ = mt.graph("decimate", "m", {"bake": False}, 1000, "pbr")
        self.assertNotIn("apply", prompt)
        self.assertEqual(_inputs(prompt, "normals")["mesh"], ["unwrap", 0])
        unwrap, _ = mt.graph("unwrap", "m", {"resolution": "999", "padding": 40}, None, "pbr")
        self.assertNotIn("tool", unwrap)
        self.assertEqual(_inputs(unwrap, "unwrap")["mesh"], ["mesh", 0])
        self.assertEqual(_inputs(unwrap, "unwrap")["resolution"], 2048)
        self.assertEqual(_inputs(unwrap, "unwrap")["padding"], 16)
        self.assertIn("textures", unwrap)

    def test_render_views(self):
        prompt, _outputs = mt.graph("render", "3d/m.glb", {"view": "quad", "size": 2048})
        orbit = _inputs(prompt, "cameras")
        self.assertEqual((orbit["count"], orbit["yaw"]), (4, 360.0))
        self.assertEqual(orbit["camera_info"], ["mesh", 0])
        # Four views of half the size make the 2 x 2 sheet; textured, smooth-shaded.
        render = _inputs(prompt, "tool")
        self.assertEqual((render["width"], render["mode"]), (1024, "auto"))
        self.assertEqual(render["mesh"], ["normals", 0])
        self.assertEqual(prompt["save"]["class_type"], "SaveImage")
        single = mt.graph("render", "m", {"view": "iso", "size": 777, "shading": "clay"})[0]
        self.assertEqual(_inputs(single, "cameras")["count"], 1)
        self.assertEqual(
            (_inputs(single, "cameras")["start_yaw"], _inputs(single, "cameras")["start_pitch"]),
            mt.VIEWS["iso"],
        )
        self.assertEqual(_inputs(single, "tool")["width"], 776)
        self.assertEqual(_inputs(single, "tool")["mode"], "solid")

    def test_rendered_views_leave_no_files_in_the_cache(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as folder:
            views = [Path(folder) / f"{index}.png" for index in range(4)]
            for index, path in enumerate(views):
                Image.new("RGB", (8, 8), (index * 60, 0, 0)).save(path)
            sheet = mt._stitch(views)
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertEqual(sheet.size, (16, 16))
        self.assertEqual(sheet.getpixel((12, 12)), (180, 0, 0))

    def test_small_studio_passes_supersample_then_return_the_requested_size(self):
        for shading in ("normal", "depth"):
            graph, _ = mt.graph("render", "m", {"view": "front", "size": 512, "shading": shading})
            self.assertEqual(_inputs(graph, "tool")["mode"], shading)
            self.assertEqual(_inputs(graph, "tool")["width"], 1024)
            self.assertEqual(_inputs(graph, "resolve")["width"], 512)
            self.assertEqual(_inputs(graph, "save")["images"], ["resolve", 0])
        self.assertNotIn("resolve", mt.graph("render", "m", {"size": 4096})[0])

    def test_fallback_never_drops_repairs_or_halves_the_requested_render(self):
        with (
            patch.object(runtime, "installed", return_value={"tag": "v"}),
            patch("ruinedfooocus.backends.sculta.runner.check_source"),
        ):
            self.assertFalse(mt._sculta_opens("m.glb", "decimate", {"repair": True, "bake": False}))
            self.assertFalse(mt._sculta_opens("m.glb", "render", {"shading": "clay", "size": 4096}))
            self.assertTrue(mt._sculta_opens("m.glb", "render", {"shading": "clay"}))
            self.assertEqual(mt._sculta_options("render", {})["size"], 2048)

    def test_tools_by_editor_value(self):
        self.assertEqual(mt.tool("mesh:unwrap"), "unwrap")
        self.assertIsNone(mt.tool("mesh:sculpt"))
        self.assertIsNone(mt.tool("audiocpp:kokoro"))

    def test_colours_of_a_file(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "m.glb"

        def write(materials=(), attributes=None):
            document = {
                "asset": {"version": "2.0"},
                "materials": list(materials),
                "meshes": [{"primitives": [{"attributes": attributes or {"POSITION": 0}}]}],
            }
            mt._write_glb(path, document, b"")
            return mt.colours(path)

        base = {"baseColorTexture": {"index": 0}}
        orm = {"metallicRoughnessTexture": {"index": 1}}
        self.assertEqual(write([{"pbrMetallicRoughness": {**base, **orm}}]), "pbr")
        self.assertEqual(write([{"pbrMetallicRoughness": base}]), "texture")
        self.assertEqual(write(attributes={"POSITION": 0, "COLOR_0": 1}), "vertex")
        self.assertIsNone(write())


class ClayMaterialTests(unittest.TestCase):
    def glb(self, materials, binary=b"BIN!"):
        document = json.dumps({"asset": {"version": "2.0"}, "materials": materials}).encode()
        document += b" " * (-len(document) % 4)
        body = struct.pack("<II", len(document), 0x4E4F534A) + document
        body += struct.pack("<II", len(binary), 0x004E4942) + binary
        return b"glTF" + struct.pack("<II", 2, 12 + len(body)) + body

    def read(self, data):
        length = struct.unpack("<I", data[12:16])[0]
        self.assertEqual(struct.unpack("<I", data[8:12])[0], len(data))
        self.assertTrue(data.endswith(b"BIN!"))
        return json.loads(data[20 : 20 + length])

    def test_untextured_metal_becomes_clay_and_textures_stay(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "m.glb"
        metal = {
            "pbrMetallicRoughness": {"metallicFactor": 1.0, "baseColorFactor": [0.22] * 3 + [1]}
        }
        textured = {
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 1.0}
        }
        path.write_bytes(self.glb([metal, textured]))
        mt.clay_material(path)
        clay, kept = self.read(path.read_bytes())["materials"]
        self.assertEqual(clay["pbrMetallicRoughness"]["metallicFactor"], 0.0)
        self.assertEqual(clay["pbrMetallicRoughness"]["baseColorFactor"], [0.8, 0.8, 0.8, 1.0])
        self.assertEqual(kept, textured)

    def test_a_plain_colour_comes_back(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "m.glb"
        red = {"pbrMetallicRoughness": {"baseColorFactor": [0.9, 0.1, 0.1, 1.0]}}
        path.write_bytes(self.glb([red, red]))
        look = mt.plain_material(path)
        self.assertEqual(look["baseColorFactor"], [0.9, 0.1, 0.1, 1.0])
        path.write_bytes(self.glb([{}]))
        mt.clay_material(path, look)
        self.assertEqual(
            self.read(path.read_bytes())["materials"][0], {"pbrMetallicRoughness": look}
        )
        blue = {"pbrMetallicRoughness": {"baseColorFactor": [0.1, 0.1, 0.9, 1.0]}}
        path.write_bytes(self.glb([red, blue]))  # Merged into one: neither is right.
        self.assertIsNone(mt.plain_material(path))


class StripTexturesTests(unittest.TestCase):
    def test_images_and_their_bytes_go_and_geometry_stays(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "m.glb"
        positions = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
        image = b"\x89PNG" + b"x" * 1000
        document = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(image) + len(positions)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(image)},
                {"buffer": 0, "byteOffset": len(image), "byteLength": len(positions)},
            ],
            "accessors": [{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
        }
        mt._write_glb(path, document, image + positions)
        mt.strip_textures(path)
        mt.clay_material(path)
        stripped, binary = mt._read_glb(path.read_bytes())
        self.assertNotIn("images", stripped)
        self.assertEqual(stripped["accessors"][0]["bufferView"], 0)
        self.assertEqual(
            stripped["bufferViews"], [{"buffer": 0, "byteOffset": 0, "byteLength": 36}]
        )
        self.assertEqual(binary[:36], positions)
        self.assertEqual(stripped["buffers"], [{"byteLength": 36}])
        pbr = stripped["materials"][0]["pbrMetallicRoughness"]
        self.assertEqual(pbr["metallicFactor"], 0.0)


class TriangleCountTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.dir = Path(self.folder.name)

    def test_counts_without_loading(self):
        glb = self.dir / "a.glb"
        glb.write_bytes(_glb(300))
        self.assertEqual(mt.mesh_triangles(glb), 300)
        stl = self.dir / "b.stl"
        stl.write_bytes(b"\0" * 80 + struct.pack("<I", 2) + b"\0" * 100)
        self.assertEqual(mt.mesh_triangles(stl), 2)
        ascii_stl = self.dir / "c.stl"
        ascii_stl.write_text("solid x\n facet normal 0 0 1\n facet normal 0 0 1\nendsolid\n")
        self.assertEqual(mt.mesh_triangles(ascii_stl), 2)
        obj = self.dir / "d.obj"
        obj.write_text("v 0 0 0\nf 1 2 3\nf 1 2 3 4\n")
        self.assertEqual(mt.mesh_triangles(obj), 3)


class EngineChoiceTests(unittest.TestCase):
    """ComfyUI on the GPU first; Sculta when there is none or the GPU run fails."""

    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        source = Path(self.folder.name) / "m.glb"
        source.write_bytes(_glb(100))
        self.gen_data = {
            mt.KEY: "decimate",
            "media_model_path": str(source),
            "comfy_template_options": {mt.GROUP: {"percent": 30, "bake": False}},
        }
        self.result = [media_files.MediaResult(source, "3d", {})]
        self.calls = []
        self.pipeline = mt.pipeline()
        self.statuses = []
        self.worker = SimpleNamespace(
            check_interrupt=lambda gen_data: None,
            add_result=lambda task_id, flag, product: self.statuses.append(product[1]),
        )
        self.releases = []
        for item in (
            patch.object(mt.pipeline, "_comfy", side_effect=lambda *a: self.engine("comfy", a)),
            patch.object(mt.pipeline, "_sculta", side_effect=lambda *a: self.engine("sculta", a)),
            # RF's worker (it imports ComfyUI): only its stop check is used here.
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": self.worker}),
            patch(
                "ruinedfooocus.backends.comfy.workflow_runner.release",
                side_effect=lambda: self.releases.append(True),
            ),
        ):
            item.start()
            self.addCleanup(item.stop)
        self.comfy_error = None
        self.comfy_fails = 1

    def engine(self, name, args):
        self.calls.append((name, args[1], args[2]))
        if name == "comfy" and self.comfy_error is not None and len(self.calls) <= self.comfy_fails:
            raise self.comfy_error
        return self.result

    def run_with(self, gpu, sculta):
        with (
            patch.object(mt, "gpu_device", return_value="cuda" if gpu else None),
            patch.object(runtime, "installed", return_value={"tag": "v"} if sculta else None),
        ):
            return self.pipeline.process(dict(self.gen_data))

    def test_the_gpu_runs_it_when_there_is_one(self):
        data = dict(self.gen_data)
        with (
            patch.object(mt, "gpu_device", return_value="cuda"),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
        ):
            self.assertEqual(self.pipeline.process(data), self.result)
        self.assertEqual([call[0] for call in self.calls], ["comfy"])
        self.assertEqual(self.calls[0][2], {"percent": 30, "bake": False})
        self.assertEqual(data[mt.ENGINE_KEY], "ComfyUI (GPU)")

    def test_sculta_is_the_cpu_fallback(self):
        self.run_with(gpu=False, sculta=True)
        self.assertEqual([call[0] for call in self.calls], ["sculta"])

    def test_a_failed_gpu_run_falls_back_to_sculta(self):
        self.comfy_error = RuntimeError("node missing")
        self.run_with(gpu=True, sculta=True)
        self.assertEqual([call[0] for call in self.calls], ["comfy", "sculta"])
        self.assertFalse(self.releases)

    def test_out_of_memory_frees_comfyui_and_retries_on_the_gpu(self):
        self.comfy_error = RuntimeError("CUDA out of memory")
        data = dict(self.gen_data)
        with (
            patch.object(mt, "gpu_device", return_value="cuda"),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
        ):
            self.pipeline.process(data)
        self.assertEqual([call[0] for call in self.calls], ["comfy", "comfy"])
        self.assertEqual(self.releases, [True])
        self.assertEqual(data[mt.ENGINE_KEY], "ComfyUI (GPU)")
        self.assertNotIn(mt.NOTE_KEY, data)

    def test_the_cpu_fallback_says_what_it_dropped(self):
        self.comfy_error = RuntimeError("CUDA out of memory")
        self.comfy_fails = 2
        data = dict(self.gen_data, task_id=7)
        with (
            patch.object(mt, "gpu_device", return_value="cuda"),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
            patch.object(mt, "colours", return_value="texture"),
        ):
            self.pipeline.process(data)
        self.assertEqual([call[0] for call in self.calls], ["comfy", "comfy", "sculta"])
        note = data[mt.NOTE_KEY]
        self.assertIn("out of GPU memory", note)
        self.assertIn("no texture", note)
        self.assertEqual(self.statuses, [note])
        self.assertEqual(data[mt.ENGINE_KEY], "Sculta (CPU)")

    def test_without_sculta_a_gpu_failure_is_reported(self):
        self.comfy_error = RuntimeError("CUDA out of memory")
        self.comfy_fails = 2
        with self.assertRaisesRegex(RuntimeError, "out of memory"):
            self.run_with(gpu=True, sculta=False)

    def test_a_stopped_gpu_run_does_not_fall_back(self):
        self.comfy_error = RuntimeError("Interrupted")

        def stopped(gen_data):
            raise KeyboardInterrupt("stopped")

        self.worker.check_interrupt = stopped
        with self.assertRaises(KeyboardInterrupt):
            self.run_with(gpu=True, sculta=True)
        self.assertEqual([call[0] for call in self.calls], ["comfy"])

    def test_stop_is_seen_although_comfyuis_interrupt_is_no_exception(self):
        class Interrupted(BaseException):
            pass

        def check(_gen_data):
            raise Interrupted

        self.assertFalse(mt._stop_check({})())
        self.worker.check_interrupt = check
        self.assertTrue(mt._stop_check({})())

    def test_without_gpu_or_sculta_comfyui_runs_on_the_cpu(self):
        data = dict(self.gen_data)
        with (
            patch.object(mt, "gpu_device", return_value=None),
            patch.object(runtime, "installed", return_value=None),
        ):
            self.pipeline.process(data)
        self.assertEqual([call[0] for call in self.calls], ["comfy"])
        self.assertEqual(data[mt.ENGINE_KEY], "ComfyUI (CPU)")

    def test_a_mesh_beyond_sculta_limits_runs_in_comfyui_on_the_cpu(self):
        source = Path(self.gen_data["media_model_path"])
        source.write_bytes(_glb(250_000))
        data = dict(self.gen_data)
        with (
            patch.object(mt, "gpu_device", return_value=None),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
        ):
            self.pipeline.process(data)
        self.assertEqual([call[0] for call in self.calls], ["comfy"])
        self.assertEqual(data[mt.ENGINE_KEY], "ComfyUI (CPU)")

    def test_a_bake_never_falls_back_to_sculta(self):
        data = dict(self.gen_data, comfy_template_options={mt.GROUP: {"percent": 30}})
        with (
            patch.object(mt, "gpu_device", return_value=None),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
        ):
            self.pipeline.process(data)
        # Sculta cannot carry the look over: ComfyUI does it, on the processor.
        self.assertEqual([call[0] for call in self.calls], ["comfy"])
        self.comfy_error = RuntimeError("CUDA out of memory")
        self.comfy_fails = 2  # The retry after freeing ComfyUI fails too.
        self.calls.clear()
        with (
            patch.object(mt, "gpu_device", return_value="cuda"),
            patch.object(runtime, "installed", return_value={"tag": "v"}),
            self.assertRaisesRegex(RuntimeError, "out of memory"),
        ):
            self.pipeline.process(dict(data))

    def test_a_tool_sculta_lacks_never_falls_back_to_it(self):
        for name in ("paint", "face", "rig"):
            with patch.object(runtime, "installed", return_value={"tag": "v"}):
                self.assertFalse(mt._sculta_opens(self.gen_data["media_model_path"], name, {}))
        self.gen_data[mt.KEY] = "paint"
        self.run_with(gpu=False, sculta=True)
        self.assertEqual([call[0] for call in self.calls], ["comfy"])
        self.comfy_error = RuntimeError("the real reason")
        self.calls.clear()
        with self.assertRaisesRegex(RuntimeError, "the real reason"):
            self.run_with(gpu=True, sculta=True)

    def test_a_missing_source_is_refused(self):
        with self.assertRaisesRegex(ValueError, "3D model"):
            self.pipeline.process({mt.KEY: "decimate", "media_model_path": ""})

    def test_fallback_options_match_the_request(self):
        self.assertEqual(mt._sculta_options("decimate", {"percent": 30}), {"percent": 30})
        # A number of triangles becomes the share Sculta takes, within its limits.
        for target, source, percent in (
            (15_000, 60_000, 25),
            (15_000, 10_000, 99),
            (100, 200_000, 1),
            (15_000, None, 30),
        ):
            values = {"percent": 30, "target_triangles": target}
            self.assertEqual(mt._sculta_options("decimate", values, source), {"percent": percent})
        self.assertEqual(
            mt._sculta_options("unwrap", {"resolution": "2048", "padding": 4}),
            {"angle": 45, "margin": 0.0039},
        )
        self.assertEqual(
            mt._sculta_options("render", {"view": "iso", "size": 512}), {"view": "iso", "size": 512}
        )


def _parts_glb(path, materials, *, nodes=None):
    """A GLB with a triangle per entry of ``materials`` (an index or None)."""
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 2, 0]], "<f4")
    corners = np.array([0, 1, 2], "<u4")
    normals = np.array([[0, 0, 1]] * 3, "<f4")
    binary = points.tobytes() + corners.tobytes() + normals.tobytes()
    document = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": nodes or [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {"POSITION": 0, "NORMAL": 2},
                        "indices": 1,
                        **({"material": index} if index is not None else {}),
                    }
                    for index in materials
                ]
            }
        ],
        "materials": [
            {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}},
            {"pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5125, "count": 3, "type": "SCALAR"},
            {"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC3"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": 36},
            {"buffer": 0, "byteOffset": 36, "byteLength": 12},
            {"buffer": 0, "byteOffset": 48, "byteLength": 36},
        ],
        "buffers": [{"byteLength": len(binary)}],
    }
    mt._write_glb(path, document, binary)
    return path


class SeveralMaterialsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_a_model_that_loses_materials_is_known(self):
        self.assertTrue(mt.loses_materials(_parts_glb(self.root / "a.glb", [0, 1])))
        self.assertTrue(mt.loses_materials(_parts_glb(self.root / "b.glb", [0, None])))
        # Materials that no part uses change nothing.
        self.assertFalse(mt.loses_materials(_parts_glb(self.root / "c.glb", [0, 0])))

    def test_the_result_says_so(self):
        source = _parts_glb(self.root / "m.glb", [0, 1])
        said = []
        worker = SimpleNamespace(add_result=lambda *event: said.append(event))

        def ran(prompt, outputs, **_options):
            made = self.root / "made.glb"
            made.write_bytes(source.read_bytes())
            return [str(made)]

        @contextmanager
        def staged(data, **_options):
            yield {**data, "_comfy_media_model": "3d/m.glb"}

        for values, warned in (({}, True), ({"bake": False}, False)):
            said.clear()
            data = {"task_id": 7}
            with (
                patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
                patch("ruinedfooocus.backends.comfy.workflow_runner.run", ran),
                patch("ruinedfooocus.features.generation.comfy_templates.staged_sources", staged),
            ):
                mt.pipeline()._comfy("decimate", source, values, data, None)
            self.assertEqual(data.get(mt.NOTE_KEY), mt.MATERIALS_NOTE if warned else None)
            self.assertEqual(said, [(7, "text", mt.MATERIALS_NOTE)] if warned else [])

    def test_a_gltf_keeps_its_textures_like_a_glb(self):
        glb = _parts_glb(self.root / "m.glb", [0])
        document, _ = mt._read_glb(glb.read_bytes())
        gltf = self.root / "m.gltf"
        gltf.write_text(json.dumps(document), encoding="utf-8")
        self.assertEqual((mt.colours(glb), mt.colours(gltf)), ("texture", "texture"))
        gltf.write_text("{", encoding="utf-8")
        self.assertIsNone(mt.colours(gltf))


class PlacedPartsTests(unittest.TestCase):
    """A mesh its nodes move, turn or repeat."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "m.glb"

    def test_the_points_move_to_where_the_model_shows_them(self):
        half = 0.5**0.5
        nodes = [
            {"children": [1, 2], "rotation": [-half, 0, 0, half], "scale": [0.01, 0.01, 0.01]},
            {"mesh": 0, "translation": [0, 0, 100]},
            {"mesh": 0, "scale": [-1, 1, 1]},  # Mirrored.
        ]
        _parts_glb(self.path, [0], nodes=nodes)
        before = mesh_export.read(self.path)
        mt.bake_transforms(self.path)
        document, _ = mt._read_glb(self.path.read_bytes())
        self.assertTrue(all(set(node) <= {"mesh", "name"} for node in document["nodes"]))
        after = mesh_export.read(self.path)
        self.assertEqual(len(after.primitives), 2)
        for old, new in zip(before.primitives, after.primitives[::-1], strict=True):
            np.testing.assert_allclose(
                old.positions[old.faces], new.positions[new.faces], atol=1e-6
            )
            np.testing.assert_allclose(old.normals, new.normals, atol=1e-6)

    def test_a_model_at_rest_is_left_alone(self):
        _parts_glb(self.path, [0, 1])
        before = self.path.read_bytes()
        mt.bake_transforms(self.path)
        self.assertEqual(self.path.read_bytes(), before)

    def test_a_height_is_that_of_the_model_as_it_stands(self):
        _parts_glb(self.path, [0], nodes=[{"mesh": 0, "scale": [1, 10, 1]}])
        mt.finalize_game_glb(self.path, target_height=1.5)
        self.assertAlmostEqual(
            float(np.ptp(mesh_export.read(self.path).primitives[0].positions[:, 1])), 1.5, places=5
        )

    def test_a_compressed_model_says_so(self):
        _parts_glb(self.path, [0])
        document, binary = mt._read_glb(self.path.read_bytes())
        document["extensionsUsed"] = ["KHR_draco_mesh_compression"]
        for accessor in document["accessors"]:
            del accessor["bufferView"]
        mt._write_glb(self.path, document, binary)
        with self.assertRaisesRegex(ValueError, "compressed"):
            mt.bake_transforms(self.path)


class JobSettingsTests(unittest.TestCase):
    def test_a_mesh_tool_job_carries_its_tool_and_needs_a_model(self):
        from fastapi import HTTPException

        from ruinedfooocus.server.routes import generation
        from ruinedfooocus.server.schemas import GenerationJobRequest

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        source = Path(folder.name) / "m.glb"
        source.write_bytes(_glb(10))
        settings = SimpleNamespace(default_settings={"base_model": "anima.safetensors"})
        resolutions = SimpleNamespace(aspect_ratios={}, CUSTOM_RESOLUTION="Custom...")
        with (
            patch("ruinedfooocus.app.state.settings", settings, create=True),
            patch("ruinedfooocus.app.state.resolution_settings", resolutions, create=True),
            patch(
                "ruinedfooocus.server.routes.generation.saved_performance",
                return_value="Speed",
                create=True,
            ),
            patch(
                "ruinedfooocus.server.routes.media._resolve_allowed_file",
                side_effect=Path,
            ),
        ):
            data = generation.job_settings(
                GenerationJobRequest(
                    checkpoint="mesh:render",
                    media_model=str(source),
                    comfy_template_options={"mesh_tools": {"view": "iso"}},
                )
            )
            self.assertEqual(data[mt.KEY], "render")
            self.assertEqual(data["media_model_path"], str(source))
            for suffix in (".spz", ".ply", ".step", ".fbx"):
                with self.assertRaises(HTTPException) as invalid:
                    generation.job_settings(
                        GenerationJobRequest(checkpoint="mesh:render", media_model="test" + suffix)
                    )
                self.assertEqual(invalid.exception.status_code, 400)
            with self.assertRaises(HTTPException) as missing:
                generation.job_settings(GenerationJobRequest(checkpoint="mesh:decimate"))
        self.assertEqual(missing.exception.status_code, 400)


class GameReadinessTests(unittest.TestCase):
    def test_target_triangles_and_crease_angle_defaults(self):
        prompt, _ = mt.graph(
            "decimate", "m.glb", {"target_triangles": 30_000, "percent": 50}, 700_000, "pbr"
        )
        self.assertEqual(_inputs(prompt, "tool")["target_face_count"], 30_000)
        self.assertEqual(_inputs(prompt, "normals")["crease_angle"], 180.0)

        # Explicit target works even when source triangle count is unknown.
        prompt2, _ = mt.graph("decimate", "m.glb", {"target_triangles": 15_000}, None, None)
        self.assertEqual(_inputs(prompt2, "tool")["target_face_count"], 15_000)

        # Shape-only defaults to 35 deg hard creases unless overridden.
        shape, _ = mt.graph("decimate", "m.glb", {"bake": False}, 1000, "pbr")
        self.assertEqual(_inputs(shape, "normals")["crease_angle"], 35.0)
        custom, _ = mt.graph("decimate", "m.glb", {"crease_angle": 60.0}, 1000, "pbr")
        self.assertEqual(_inputs(custom, "normals")["crease_angle"], 60.0)

    def test_constant_pbr_channels_skip_multiview_bake(self):
        import io
        from PIL import Image

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "flat_orm.glb"
        buf = io.BytesIO()
        # R=AO(170), G=roughness(227), B=metallic(0)
        Image.new("RGB", (16, 16), (170, 227, 0)).save(buf, format="PNG")
        img_bytes = buf.getvalue()
        doc = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": len(img_bytes)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(img_bytes)}],
            "images": [{"bufferView": 0, "mimeType": "image/png"}],
            "textures": [{"source": 0}],
            "materials": [{"pbrMetallicRoughness": {"metallicRoughnessTexture": {"index": 0}}}],
        }
        mt._write_glb(path, doc, img_bytes)
        self.assertEqual(mt.pbr_channel_constants(path), (0, 227))

        prompt, _ = mt.graph(
            "decimate", "m.glb", {"percent": 25}, 1000, "pbr", pbr_constants=(0, 227)
        )
        self.assertEqual(_inputs(prompt, "apply")["metallic"], ["metallic", 0])
        self.assertEqual(_inputs(prompt, "apply")["roughness"], ["roughness", 0])
        self.assertEqual(_inputs(prompt, "metallic")["color"], 0x000000)
        self.assertEqual(_inputs(prompt, "roughness")["color"], 0xE3E3E3)

    def test_finalize_game_glb_grounds_scales_culls_and_cleans_extras(self):
        import numpy as np

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "cube.glb"
        # Closed unit cube centered at (1.0, 0.0, -2.0) with Y in [-0.5, 0.5]
        verts = np.array(
            [
                [0.5, -0.5, -2.5],
                [1.5, -0.5, -2.5],
                [1.5, 0.5, -2.5],
                [0.5, 0.5, -2.5],
                [0.5, -0.5, -1.5],
                [1.5, -0.5, -1.5],
                [1.5, 0.5, -1.5],
                [0.5, 0.5, -1.5],
            ],
            dtype=np.float32,
        )
        faces = np.array(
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
        v_bytes = verts.tobytes()
        f_bytes = faces.tobytes()
        binary = v_bytes + f_bytes
        doc = {
            "asset": {"version": "2.0", "generator": "ComfyUI", "extras": {"prompt": "{...}"}},
            "buffers": [{"byteLength": len(binary)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes)},
                {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(f_bytes)},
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
                    "count": faces.size,
                    "type": "SCALAR",
                },
            ],
            "materials": [{"doubleSided": True}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        }
        mt._write_glb(path, doc, binary)
        mt.finalize_game_glb(path, ground_pivot=True, target_height=1.65)
        out_doc, _out_bin = mt._read_glb(path.read_bytes())
        acc = out_doc["accessors"][0]
        self.assertAlmostEqual(acc["min"][1], 0.0, places=5)
        self.assertAlmostEqual(acc["max"][1], 1.65, places=5)
        self.assertAlmostEqual((acc["min"][0] + acc["max"][0]) / 2, 0.0, places=5)
        self.assertAlmostEqual((acc["min"][2] + acc["max"][2]) / 2, 0.0, places=5)
        self.assertFalse(out_doc["materials"][0]["doubleSided"])
        self.assertNotIn("extras", out_doc["asset"])


if __name__ == "__main__":
    unittest.main()
