"""A character's head, made as a 3D model of its own, sits where the picture shows it."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import cv2  # noqa: F401 - loaded before tests swap sys.modules, as is scipy
import numpy as np
from PIL import Image
from scipy import sparse, spatial  # noqa: F401

import ruinedfooocus.app
from ruinedfooocus.features.generation import comfy_templates as ct, mesh_head as mh, mesh_seam

PIXEL = b"\x89PNG"
FACE = (170, 60, 230, 130)


def figure():
    """A head on a neck over wide shoulders, and a hand raised beside it."""
    mask = np.zeros((600, 400), bool)
    mask[40:130, 160:240] = True  # head
    mask[130:150, 190:210] = True  # neck
    mask[150:560, 120:280] = True  # body
    mask[60:110, 270:290] = True  # hand
    return mask


def ball(middle, radius, count=60):
    """A closed round mesh: (points, faces)."""
    turn, rise = np.meshgrid(
        np.linspace(0, 2 * np.pi, count, endpoint=False), np.linspace(0, np.pi, count)
    )
    points = np.stack([np.sin(rise) * np.sin(turn), np.cos(rise), np.sin(rise) * np.cos(turn)], -1)
    points = points.reshape(-1, 3) * radius + middle
    faces = []
    for row in range(count - 1):
        for one in range(count):
            a, b = row * count + one, row * count + (one + 1) % count
            faces += [(a, a + count, b), (b, a + count, b + count)]
    return points, np.array(faces, np.uint32)


def part(points, faces, images=((PIXEL, "image/png"),)):
    material = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    places = np.zeros((len(points), 2), np.float32)
    normals = np.tile(np.float32([0, 0, 1]), (len(points), 1))
    return mh.Part(points.astype(np.float32), normals, places, faces, material, list(images))


class FindTests(unittest.TestCase):
    def test_the_head_ends_at_the_neck_and_leaves_the_hand_out(self):
        head, cut_at = mh.find_head(figure(), [FACE])
        self.assertTrue(head[80, 200])
        self.assertFalse(head[80, 280])  # The raised hand.
        self.assertFalse(head[300, 200])
        self.assertTrue(130 <= cut_at < 150)

    def test_hair_over_the_neck_is_cut_under_the_chin(self):
        mask = figure()
        mask[100:300, 140:260] = True
        _head, cut_at = mh.find_head(mask, [FACE])
        self.assertAlmostEqual(cut_at, 130 - mh.CUT * 70)

    def test_nobody_or_a_portrait_needs_no_second_model(self):
        self.assertIsNone(mh.find_head(figure(), []))
        self.assertIsNone(mh.find_head(np.zeros((9, 9), bool), [FACE]))
        portrait = figure()
        portrait[200:] = False
        self.assertIsNone(mh.find_head(portrait, [FACE]))

    def test_a_cut_shows_only_the_figure(self):
        picture = Image.new("RGB", (400, 600), (200, 100, 50))
        mask = figure()
        result = mh.cut(picture, mask, mh.frame_of(mask))
        self.assertEqual((result.size, result.mode), ((mh.SIZE, mh.SIZE), "RGBA"))
        self.assertEqual(result.getpixel((5, 5)), (0, 0, 0, 0))
        self.assertEqual(result.getpixel((512, 700)), (200, 100, 50, 255))


class CameraTests(unittest.TestCase):
    def graph(self):
        return {
            "1": {"class_type": "LoadImage", "inputs": {"image": "a.png"}},
            "2": {"class_type": "RemoveBackground", "inputs": {"image": ["1", 0]}},
            "3": {"class_type": "ImageCropToMask", "inputs": {"images": ["1", 0], "masks": ["2", 0]}},
            "4": {"class_type": "MoGeInference", "inputs": {"image": ["3", 0]}},
            "5": {
                "class_type": "Pixal3DConditioning",
                "inputs": {"image": ["3", 0], "camera_angle_x": ["4", 0]},
            },
            "6": {"class_type": "Trellis2TextureGuide", "inputs": {"mask": ["3", 1]}},
        }  # fmt: skip

    def test_a_cut_picture_is_not_cut_again_and_its_angle_is_kept(self):
        graph = self.graph()
        mh.use_camera(graph, {mh.CAMERA: {"keep": "run"}})
        self.assertEqual(graph["5"]["inputs"]["image"], ["1", 0])
        self.assertEqual(graph["6"]["inputs"]["mask"], ["rf:figure", 0])
        self.assertEqual(graph["5"]["inputs"]["camera_angle_x"], ["rf:fov", 0])
        self.assertEqual(graph["rf:fov"]["inputs"], {"value": ["4", 0], "name": "run"})

    def test_the_hidden_paint_is_agreed_on_by_three_guesses(self):
        import torch

        from ruinedfooocus.backends.comfy import mesh_nodes

        graph = self.graph() | {
            "7": {"class_type": "KSampler", "inputs": {"seed": 5, "latent_image": ["6", 2]}},
            "8": {
                "class_type": "Trellis2TextureGuideReencode",
                "inputs": {"positive": ["6", 0], "samples": ["7", 0]},
            },
            "9": {"class_type": "VaeDecodeTextureTrellis", "inputs": {"samples": ["8", 0]}},
            "10": {"class_type": "BakeTextureFromVoxel", "inputs": {"voxel_colors": ["9", 0]}},
        }
        head = {key: {**node, "inputs": dict(node["inputs"])} for key, node in graph.items()}
        mh.use_camera(graph, {mh.CAMERA: {"keep": "run"}})
        self.assertEqual(graph["10"]["inputs"]["voxel_colors"], ["rf:paint", 0])
        given = graph["rf:paint"]["inputs"]
        self.assertEqual(given["voxel"], ["9", 0])
        seeds = {graph["7"]["inputs"]["seed"]}
        for name in ("second", "third"):
            decode = graph[given[name][0]]
            sampler = graph[decode["inputs"]["samples"][0]]  # Without the long encoding.
            self.assertEqual(sampler["class_type"], "KSampler")
            seeds.add(sampler["inputs"]["seed"])
        self.assertEqual(len(seeds), 3)
        mh.use_camera(head, {mh.CAMERA: {"fov": 11.5}})
        self.assertNotIn("rf:paint", head)

        places = torch.tensor([[0, 1, 2, 3], [0, 4, 5, 6], [0, 7, 7, 7]])
        for shown in ([0, 1, 2, 3], [0, 1, 4, 2]):  # As it was, and before it stood upright.
            paints = []
            for stain in ((0.9, 0.7, 0.6), (0.1, 0.05, 0.0), (0.88, 0.7, 0.62)):
                colours = torch.tensor([[*stain, 0, 1, 1]] * 3)
                paints.append(SimpleNamespace(data=places, voxel_colors=colours, resolution=8))
            stained = [paints[1], paints[0], paints[2]]
            positive = [[None, {"trellis2_texture_guide_voxels": ([torch.tensor([shown])], [])}]]
            (result,) = mesh_nodes.RFSteadyPaint().agree(*stained, positive)
            agreed = result.voxel_colors[:, :3]
            self.assertLess(float((agreed[1:] - torch.tensor([0.89, 0.7, 0.61])).abs().max()), 0.03)
            np.testing.assert_allclose(agreed[0], (0.1, 0.05, 0.0), atol=1e-6)  # The picture's.
            np.testing.assert_allclose(stained[0].voxel_colors[1, :3], (0.1, 0.05, 0.0), atol=1e-6)

    def test_the_head_gets_the_bodys_camera(self):
        graph = self.graph()
        mh.use_camera(graph, {mh.CAMERA: {"fov": 11.5}})
        self.assertEqual(graph["5"]["inputs"]["camera_angle_x"], 11.5)
        self.assertNotIn("rf:fov", graph)

    def test_other_jobs_keep_their_graph(self):
        graph = self.graph()
        mh.use_camera(graph, {})
        self.assertEqual(graph, self.graph())

    def test_the_figures_transparency_reaches_the_workflow(self):
        cut = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        cut.paste((200, 40, 40, 255), (16, 16, 48, 48))
        with tempfile.TemporaryDirectory() as folder:
            paths = ModuleType("folder_paths")
            paths.get_input_directory = lambda: folder
            for camera, mode in (({"fov": 20.0}, "RGBA"), (None, "RGB")):
                data = {ct.MEDIA_KEY: "3d", ct.WORKFLOW_KEY: "mesh", "input_image": cut}
                data[mh.CAMERA] = camera
                with (
                    patch.dict(sys.modules, folder_paths=paths),
                    patch.object(ct, "takes_views", return_value=False),
                    ct.staged_sources(data) as staged,
                    Image.open(Path(folder) / staged[ct.MEDIA_IMAGE_KEY]) as written,
                ):
                    self.assertEqual(written.mode, mode)
                    if mode == "RGBA":
                        self.assertEqual(written.getchannel("A").getextrema(), (0, 255))

    def test_the_kept_angle_is_read_by_its_name(self):
        from ruinedfooocus.backends.comfy import mesh_nodes

        self.assertEqual(mesh_nodes.RFKeepNumber().keep(30.5, "run"), (30.5,))
        self.assertEqual(mesh_nodes.KEPT_NUMBERS.pop("run"), 30.5)


class CutTests(unittest.TestCase):
    def test_an_enlarged_edge_has_no_steps_and_no_ground(self):
        y, x = np.mgrid[:200, :200]
        figure = x + y / 3 < 120  # A slanted edge: a mask of yes and no has steps there.
        picture = np.where(figure[..., None], (200, 40, 40), (40, 40, 200)).astype(np.uint8)
        made = np.asarray(
            mh.cut(Image.fromarray(picture), figure, mh.Frame(100.0, 100.0, 100.0))
        ).astype(float)
        alpha = made[..., 3]
        edge = np.argmax(alpha[100:-100] < 128, axis=1)
        line = np.polyval(np.polyfit(np.arange(len(edge)), edge, 1), np.arange(len(edge)))
        self.assertLess(np.abs(edge - line).max(), 2.5)  # One pixel of the picture is 10 here.
        solid = alpha > 200
        self.assertLess(made[solid][:, 2].mean(), 60)


class JoinTests(unittest.TestCase):
    """The body has a rough head; the fine one was made from its own cut, by its own camera."""

    body = mh.Frame(500, 500, 1000, 30.0)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.middle, self.radius = np.array([0.05, 0.3, 0.06]), 0.08
        rough, faces = ball(self.middle, self.radius)
        trunk, more = ball(np.array([0.05, -0.1, 0.0]), 0.3)
        points = np.vstack([rough, trunk])
        mh.write_parts(
            self.folder / "body.glb", {"body": part(points, np.vstack([faces, more + len(rough)]))}
        )
        x, y = self.body.pixels(rough)
        self.area = np.zeros((1000, 1000), bool)
        self.area[int(y.min()) : int(y.max()), int(x.min()) : int(x.max())] = True
        self.head = mh.head_frame(self.area, self.body)
        self.fine, self.fine_faces = ball(self.middle, self.radius, 90)

    def write_head(self, points):
        size, turned, place = mh.pose(self.head, self.body, self.middle[2])
        own = (points - place) @ turned / size  # As its own camera saw it.
        mh.write_parts(self.folder / "head.glb", {"head": part(own, self.fine_faces)})

    def test_size_place_and_depth_follow_from_the_cuts(self):
        self.write_head(self.fine)
        head = mh.read_part(self.folder / "head.glb")
        body = mh.read_part(self.folder / "body.glb")
        depth, rest = mh.find_depth(head.points, body.points, self.head, self.body, self.area)
        self.assertAlmostEqual(depth, self.middle[2], delta=0.004)
        self.assertLess(rest, 0.004)

    def test_the_fine_head_replaces_the_rough_one(self):
        self.write_head(self.fine)
        _x, y = self.body.pixels(self.middle[None])
        target = self.folder / "whole.glb"
        mh.join(
            self.folder / "body.glb", self.folder / "head.glb", self.body, self.head, self.area,
            float(y[0]), target,
        )  # fmt: skip
        from ruinedfooocus.core import mesh_export

        both = mesh_export.read(target).primitives
        body, head = sorted(both, key=lambda one: one.positions[:, 1].min())
        above = body.positions[:, 1] > self.middle[1] + 0.02
        self.assertFalse(above.any())  # The rough head is gone, the trunk is there.
        self.assertLess(body.positions[:, 1].min(), -0.39)
        away = np.linalg.norm(head.positions - self.middle, axis=1)
        np.testing.assert_allclose(away, self.radius, atol=0.004)

    def test_long_hair_behind_meets_at_the_cut(self):
        def cylinder(radius, low, high, colour):
            turn, height = np.meshgrid(
                np.linspace(0, 2 * np.pi, 400, endpoint=False), np.linspace(low, high, 60)
            )
            points = np.stack([radius * np.sin(turn), height, radius * np.cos(turn)], -1)
            faces = []
            for row in range(59):
                for one in range(400):
                    a, b = row * 400 + one, row * 400 + (one + 1) % 400
                    faces += [(a, b, a + 400), (b, b + 400, a + 400)]
            data = BytesIO()
            Image.new("RGB", (128, 128), colour).save(data, "PNG")
            made = part(points.reshape(-1, 3), np.array(faces), [(data.getvalue(), "image/png")])
            made.places = np.stack([turn / 7, (height - low) / (high - low)], -1).reshape(-1, 2)
            made.places = made.places.astype(np.float32)
            return made

        trunk = cylinder(0.12, -0.2, 0.2, (180, 150, 140))
        top = cylinder(0.10, 0.07, 0.3, (150, 130, 100))
        trunk_before, before = trunk.points.copy(), top.points.copy()
        cut_at = float(self.body.pixels(np.array([[0.0, 0.1, 0.0]]))[1][0])
        mh.meet_behind(trunk, top, self.body, self.head, cut_at, 0.0)

        # The head's surface comes to the body's, which stays; only behind, only near the cut.
        np.testing.assert_array_equal(trunk.points, trunk_before)
        reach = np.hypot(top.points[:, 0], top.points[:, 2])
        behind = before[:, 2] < -0.095
        at_cut = np.abs(before[:, 1] - 0.1) < 0.004
        np.testing.assert_allclose(reach[behind & at_cut], 0.12, atol=0.002)
        np.testing.assert_allclose(reach[before[:, 1] > 0.18], 0.10, atol=0.001)
        front = before[:, 2] > 0.05
        np.testing.assert_array_equal(top.points[front], before[front])
        # The body's colour comes to the head's at the cut and stays its own far below.
        _texture, colours = mh._colours(trunk)
        near = (trunk_before[:, 2] < -0.11) & (np.abs(trunk_before[:, 1] - 0.095) < 0.005)
        np.testing.assert_allclose(colours[near].mean(0), (150, 130, 100), atol=6)
        low = trunk_before[:, 1] < -0.19
        np.testing.assert_allclose(colours[low].mean(0), (180, 150, 140), atol=2)
        _texture, colours = mh._colours(top)
        np.testing.assert_allclose(colours[behind & at_cut].mean(0), (150, 130, 100), atol=6)

    def test_a_cut_goes_through_the_triangles(self):
        points, faces = ball(np.zeros(3), 1.0, 20)
        whole = part(points, faces)
        values = whole.points[:, 1] - 0.123

        def area(one):
            a, b, c = (one.points[one.faces[:, k]] for k in range(3))
            return np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2

        cut, values = mesh_seam.split(whole, values)
        corners = values[cut.faces]
        self.assertFalse(((corners > 1e-6).any(1) & (corners < -1e-6).any(1)).any())
        self.assertAlmostEqual(area(cut), area(whole), places=4)
        added = cut.points[len(points) :]
        np.testing.assert_allclose(added[:, 1], 0.123, atol=1e-5)
        self.assertEqual(len(cut.places), len(cut.points))
        same, _values = mesh_seam.split(whole, np.ones(len(points), np.float32))
        self.assertIs(same, whole)

    def test_a_line_of_the_picture_is_a_plane_in_space(self):
        points = np.random.default_rng(1).uniform(-0.4, 0.4, (500, 3))
        _x, y = self.body.pixels(points)
        np.testing.assert_array_equal(mh.below(points, self.body, 440.0) > 0, y > 440.0)

    def test_a_body_without_a_head_there_is_an_error(self):
        self.write_head(self.fine)
        head = mh.read_part(self.folder / "head.glb")
        body = mh.read_part(self.folder / "body.glb")
        elsewhere = np.zeros_like(self.area)
        elsewhere[:5, :5] = True
        with self.assertRaises(ValueError):
            mh.find_depth(head.points, body.points, self.head, self.body, elsewhere)

    def test_each_part_keeps_its_own_textures(self):
        points, faces = ball(np.zeros(3), 1, 8)
        parts = {"a": part(points, faces), "b": part(points, faces, [(b"other", "image/webp")])}
        mh.write_parts(self.folder / "two.glb", parts)
        from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb

        document, binary = _read_glb((self.folder / "two.glb").read_bytes())
        found = []
        for mesh in document["meshes"]:
            material = document["materials"][mesh["primitives"][0]["material"]]
            index = material["pbrMetallicRoughness"]["baseColorTexture"]["index"]
            view = document["bufferViews"][
                document["images"][document["textures"][index]["source"]]["bufferView"]
            ]
            found.append(binary[view["byteOffset"] :][: view["byteLength"]])
        self.assertEqual(found, [PIXEL, b"other"])


class JobTests(unittest.TestCase):
    """The steps of a 3D job; without a second head the whole model stays."""

    def job(self, faces, head_fails=False, separately=True):
        from ruinedfooocus.backends.comfy import mesh_nodes
        from ruinedfooocus.features.generation import mesh_picture as mp
        from ruinedfooocus.features.image_processing import face_finder

        with tempfile.TemporaryDirectory() as temporary:
            data, cameras = {}, []

            def make(picture):
                camera = dict(data[mh.CAMERA])
                cameras.append(camera)
                if "keep" in camera:
                    mesh_nodes.KEPT_NUMBERS[camera["keep"]] = 30.0
                elif head_fails:
                    raise RuntimeError("no memory")
                path = Path(temporary) / f"{len(cameras)}.glb"
                path.write_bytes(b"model %d" % len(cameras))
                return [type("One", (), {"path": path, "kind": "3d"})()]

            def join(_body, _head, _frame, _own, _area, _cut, target):
                target.write_bytes(b"joined")
                return 0.01

            worker = ModuleType("ruinedfooocus.app.async_worker")
            worker.check_interrupt = lambda _data: None
            with (
                patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
                patch.object(ruinedfooocus.app, "async_worker", worker, create=True),
                patch.object(face_finder, "find_faces", return_value=faces),
                patch.object(mh, "join", side_effect=join),
            ):
                picture = Image.new("RGB", (400, 600))
                results = mp._with_head(
                    picture, figure(), data, make, lambda _text: None, separately
                )
            self.assertEqual(data, {})
            left = [path.name for path in Path(temporary).iterdir()]
            return results[0].path.read_bytes(), cameras, left

    def test_the_head_is_made_with_the_bodys_camera_and_joined(self):
        model, cameras, left = self.job([FACE])
        self.assertEqual((model, left), (b"joined", ["1.glb"]))
        self.assertLess(cameras[1]["fov"], 30)

    def test_without_a_face_or_the_switch_it_runs_once(self):
        self.assertEqual(len(self.job([])[1]), 1)
        self.assertEqual(len(self.job([FACE], separately=False)[1]), 1)

    def test_a_head_that_fails_leaves_the_whole_model(self):
        model, cameras, left = self.job([FACE], head_fails=True)
        self.assertEqual((model, len(cameras), left), (b"model 1", 2, ["1.glb"]))


class TemplateTests(unittest.TestCase):
    def test_only_a_workflow_that_paints_with_the_picture_takes_part(self):
        kinds = ["Trellis2TextureGuide", "Pixal3DConditioning", "ImageCropToMask"]
        for given, expected in ((kinds, True), (kinds[1:], False)):
            prompt = {str(k): {"class_type": kind} for k, kind in enumerate(given)}
            flow = type("Flow", (), {"prompt": prompt})()
            with patch.object(ct, "workflow", return_value=flow):
                self.assertEqual(mh.applies("mesh"), expected)

    def test_the_frame_can_be_given_an_angle(self):
        frame = replace(mh.Frame(1, 2, 3), fov=90.0)
        self.assertAlmostEqual(frame.distance, 0.5)


if __name__ == "__main__":
    unittest.main()
