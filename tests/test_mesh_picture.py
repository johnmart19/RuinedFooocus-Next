"""A picture prepared for a 3D model, its colours put back, and pieces nobody drew."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2  # noqa: F401 - loaded before the tests swap sys.modules, as are scipy and torch
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage  # noqa: F401
import torch

from ruinedfooocus.backends.comfy import mesh_nodes
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.generation import mesh_paint, mesh_picture as mp


def drawing(lines=True, size=(400, 600)):
    """A flat figure on white, with ink lines or without: (picture, mask)."""
    picture, mask = Image.new("RGB", size, "white"), Image.new("L", size)
    box = (120, 80, 280, 520)
    ImageDraw.Draw(picture).rectangle(box, fill=(230, 200, 180))
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    if lines:
        for y in range(100, 510, 18):
            ImageDraw.Draw(picture).line((125, y, 275, y), fill=(20, 20, 30), width=3)
    return picture, np.asarray(mask) > 127


class PictureTests(unittest.TestCase):
    def test_only_a_picture_with_ink_lines_counts_as_a_drawing(self):
        self.assertGreater(mp.ink_share(*drawing()), mp.INK)
        self.assertLess(mp.ink_share(*drawing(lines=False)), mp.INK)

    def test_the_figure_fills_the_picture_an_edit_model_gets(self):
        picture, figure = mp.cropped(*drawing())
        self.assertEqual([side % 16 for side in picture.size], [0, 0])
        self.assertEqual(figure.shape, picture.size[::-1])
        self.assertAlmostEqual(np.ptp(np.flatnonzero(figure.any(1))) / picture.height, 0.83, 1)

    def test_a_prepared_figure_stands_on_an_even_square_in_the_drawings_colours(self):
        source, figure = drawing(lines=False)
        grey = Image.fromarray(np.where(figure[..., None], 120, 60).astype(np.uint8).repeat(3, 2))
        result = mp.in_colours_of(source, grey, figure)
        self.assertEqual(result.size, (600, 600))
        pixels = np.asarray(result)
        self.assertEqual(pixels[5, 5].tolist(), [mp.GROUND] * 3 + [0])
        self.assertEqual(pixels[300, 105 + 5, :3].tolist(), [mp.GROUND] * 3)
        red, _green, blue, alpha = (int(part) for part in pixels[300, 300])
        self.assertEqual(alpha, 255)
        self.assertGreater(red - blue, 25)


class AroundTests(unittest.TestCase):
    """The steps around a 3D job; none of them may cost the user the model."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "model.glb"
        self.painted = Path(folder.name) / "painted.glb"
        for path in (self.model, self.painted):
            path.write_bytes(b"glTF")
        self.sides = False
        self.source, self.figure = drawing()
        self.data = {"input_image": self.source, ct.OPTIONS_KEY: {}}
        self.given = []
        worker = ModuleType("ruinedfooocus.app.async_worker")
        worker.check_interrupt = lambda _data: None
        import ruinedfooocus.app

        for patcher in (
            patch.dict(sys.modules, {"ruinedfooocus.app.async_worker": worker}),
            patch.object(ruinedfooocus.app, "async_worker", worker, create=True),
            patch.object(mp, "applies", return_value=True),
            patch.object(ct, "takes_views", side_effect=lambda _template: self.sides),
            patch.object(mp, "figure_in", return_value=self.figure),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make(self, picture, views=None):
        self.views = views
        self.given.append(picture)
        return [SimpleNamespaceResult(self.model, "3d", {})]

    def run_job(self, prepared=None, painted=None, **chosen):
        self.data[ct.OPTIONS_KEY] = {"mesh": chosen}
        with (
            patch.object(mp, "as_figurine", side_effect=[prepared]) as edit,
            patch.object(mesh_paint, "run", side_effect=[painted]) as paint,
        ):
            return mp.around("mesh", self.data, None, self.make), edit, paint

    def test_a_drawing_is_prepared_and_the_model_painted(self):
        prepared = Image.new("RGBA", (64, 64), (9, 9, 9, 255))
        results, _edit, paint = self.run_job(prepared, self.painted)
        self.assertIs(self.given[0], prepared)
        self.assertIs(paint.call_args.args[1], prepared)
        self.assertEqual(results[0].path, self.painted)
        self.assertFalse(self.model.exists())

    def test_a_render_is_used_as_it_is(self):
        self.data["input_image"] = drawing(lines=False)[0]
        _results, edit, paint = self.run_job(None, self.painted)
        edit.assert_not_called()
        self.assertEqual(self.given, [None])
        self.assertIs(paint.call_args.args[1], self.data["input_image"])

    def test_a_failed_step_leaves_the_model(self):
        for prepared, painted in ((RuntimeError("x"), None), (None, ValueError("x"))):
            results, _edit, _paint = self.run_job(prepared, painted)
            self.assertEqual(results[0].path, self.model)
            self.assertTrue(self.model.exists())

    def test_every_side_of_a_turnaround_is_prepared(self):
        from ruinedfooocus.features.image_processing import turnaround

        self.sides = True
        asked = []

        def edit(picture, figure, _run_graph, view="front"):
            asked.append(view)
            ready = picture.convert("RGBA")
            ready.putalpha(Image.fromarray(figure.astype(np.uint8) * 255))
            return ready

        with (
            patch.object(
                turnaround, "split_views", return_value=dict.fromkeys(turnaround.VIEWS, self.source)
            ),
            patch.object(mp, "editor", return_value=("klein", "klein", "edit")),
            patch.object(mp, "as_figurine", side_effect=edit),
            patch.object(mesh_paint, "run", return_value=self.painted),
        ):
            results = mp.around("mesh", self.data, None, self.make)
        self.assertEqual(asked, ["front", "left", "back"])
        self.assertEqual(set(self.views), set(turnaround.VIEWS))
        self.assertEqual(results[0].path, self.painted)

    def test_both_switches_off_runs_the_plain_template(self):
        results, edit, paint = self.run_job(**{mp.PREPARE: False, mp.COLOURS: False})
        edit.assert_not_called()
        paint.assert_not_called()
        self.assertEqual((self.given, results[0].path), ([None], self.model))


class SimpleNamespaceResult(SimpleNamespace):
    def __init__(self, path, kind, info):
        super().__init__(path=path, kind=kind, info=info)


class PaintTests(unittest.TestCase):
    def test_the_camera_is_found_from_the_outline(self):
        points = np.random.default_rng(1).uniform(-1, 1, (60000, 3)) * (0.2, 0.5, 0.1)
        *_, outline = mesh_paint._seen_from(points, 30, 384)
        self.assertGreater(mesh_paint.find_camera(points, outline)["match"], 0.95)
        wrong = np.zeros((384, 384), bool)
        wrong[180:200, 20:360] = True
        self.assertLess(mesh_paint.find_camera(points, wrong)["match"], mesh_paint.LEAST_MATCH)

    def test_the_picture_corrects_what_it_shows_and_the_rest_to_match(self):
        guess = np.full((64, 64, 3), 0.5, np.float32)
        real = np.full((64, 64, 3), (0.9, 0.5, 0.3), np.float32)
        front = np.zeros((64, 64), np.float32)
        front[:, :32] = 1
        painted = np.where(front[..., None] > 0, real, guess)
        result = mesh_paint.recoloured(guess, painted, front, front)
        for column in (5, 60):  # Seen, and on the back.
            np.testing.assert_allclose(result[30, column], (0.9, 0.5, 0.3), atol=0.02)

    def test_a_grazed_surface_keeps_the_corrected_guess(self):
        guess = np.full((64, 64, 3), 0.5, np.float32)
        seen = np.ones((64, 64), np.float32)
        streaks = guess.copy()
        streaks[:, 40:] = 0
        facing = np.where(np.arange(64) < 40, 1, 0.1) * np.ones((64, 1))
        seen[:, 40:] = 0
        result = mesh_paint.recoloured(guess, streaks, seen, facing)
        np.testing.assert_allclose(result[30, 60], 0.5, atol=0.02)


class KeepFigureTests(unittest.TestCase):
    """A 16-cell cube seen straight on: column = x, row = y."""

    def keep(self, voxels, image):
        projection = SimpleNamespace(
            _coords_to_proj_world=lambda coords, _size, _scale: (coords[:, 1:].float(), None),
            _project_points_to_image=lambda world, _m, _a, side: (
                (world[..., :2] + 0.5) * side / 16,
                None,
                None,
            ),
        )
        package = ModuleType("comfy.ldm.trellis2")
        package.model = projection
        modules = {
            "comfy": ModuleType("comfy"),
            "comfy.ldm": ModuleType("comfy.ldm"),
            "comfy.ldm.trellis2": package,
        }
        one = torch.ones(1)
        pack = dict.fromkeys(("mesh_scale", "transform_matrix", "camera_angle_x"), one)
        voxel = SimpleNamespaceVoxel(torch.from_numpy(voxels)[None].float())
        with patch.dict(sys.modules, modules):
            (result,) = mesh_nodes.RFKeepFigure().keep(
                voxel, [[one, {"proj_feat_pack": pack}]], torch.from_numpy(image)[None].float()
            )
        return result.data[0].numpy()

    def test_a_loose_piece_outside_the_outline_goes_and_one_inside_stays(self):
        voxels = np.zeros((16, 16, 16), bool)
        voxels[6:10, 2:14, 4:8] = True  # The figure.
        voxels[7:9, 6:8, 12:14] = True  # Loose, but in front of the figure.
        voxels[14:16, 6:8, 4:6] = True  # Beside it.
        image = np.zeros((160, 160, 3), np.float32)
        image[20:140, 60:100] = 0.8
        kept = self.keep(voxels, image)
        self.assertTrue(kept[8, 5, 5] and kept[8, 7, 13])
        self.assertFalse(kept[14:16].any())


class SimpleNamespaceVoxel:
    def __init__(self, data):
        self.data = data


class GraphTests(unittest.TestCase):
    def test_the_check_sits_between_the_rough_and_the_fine_shape(self):
        prompt = {
            "1": {"class_type": "Pixal3DConditioning", "inputs": {"image": ["9", 0]}},
            "2": {"class_type": "VaeDecodeStructureTrellis2", "inputs": {}},
            "3": {
                "class_type": "Trellis2ShapeStage",
                "inputs": {"voxel": ["2", 0], "positive": ["5", 0]},
            },
        }
        mesh_nodes.keep_figure(prompt)
        added = prompt[prompt["3"]["inputs"]["voxel"][0]]
        self.assertEqual(added["class_type"], "RFKeepFigure")
        self.assertEqual(
            added["inputs"], {"voxel": ["2", 0], "conditioning": ["5", 0], "image": ["9", 0]}
        )

    def test_every_stage_takes_the_jobs_seed(self):
        prompt = {
            "1": {"class_type": "KSampler", "inputs": {"seed": 56}},
            "2": {"class_type": "KSampler", "inputs": {"seed": 42}},
            "3": {"class_type": "KSampler", "inputs": {"seed": ["1", 0]}},
        }
        ct._use_seed(prompt, 7)
        self.assertEqual([n["inputs"]["seed"] for n in prompt.values()], [7, 7, ["1", 0]])


if __name__ == "__main__":
    unittest.main()
