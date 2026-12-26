"""A picture prepared for a 3D model, its colours put back, and pieces nobody drew."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2  # noqa: F401 - loaded before the tests swap sys.modules, as are scipy and torch
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import ndimage  # noqa: F401
import torch

from ruinedfooocus.backends.comfy import mesh_nodes
from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.generation import mesh_paint, mesh_picture as mp, mesh_upright
from ruinedfooocus.features.generation.mesh_tools_pipeline import _read_glb, _write_glb


def drawing(lines=True, size=(400, 600)):
    """A flat figure on white, with ink lines or without: (picture, mask)."""
    picture, mask = Image.new("RGB", size, "white"), Image.new("L", size)
    box = (120, 80, 280, 520)
    ImageDraw.Draw(picture).rectangle(box, fill=(230, 200, 180))
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    if lines:
        for y in range(100, 510, 18):
            ImageDraw.Draw(picture).line((125, y, 275, y), fill=(20, 20, 30), width=3)
        ImageDraw.Draw(picture).rectangle(box, outline=(20, 20, 30), width=3)
    return picture, np.asarray(mask) > 127


class PictureTests(unittest.TestCase):
    def test_only_a_picture_with_ink_lines_counts_as_a_drawing(self):
        self.assertGreater(mp.ink_share(*drawing()), mp.INK)
        self.assertLess(mp.ink_share(*drawing(lines=False)), mp.INK)
        straps, figure = drawing(lines=False)
        for y in range(100, 510, 18):  # Dark details of a render, without a contour.
            ImageDraw.Draw(straps).line((140, y, 260, y), fill=(20, 20, 30), width=3)
        self.assertLess(mp.ink_share(straps, figure), mp.INK)
        portrait, figure = drawing()  # The picture's border cuts the figure off.
        half = portrait.crop((0, 0, 400, 220)), figure[:220]
        self.assertGreater(mp.ink_share(*half), 0.95)

    def test_the_background_does_not_colour_the_rim_of_the_drawing(self):
        source, figure = drawing(lines=False)
        pixels = np.asarray(source).copy()
        pixels[~figure] = (40, 90, 230)
        blurred = Image.fromarray(pixels).filter(ImageFilter.GaussianBlur(1.5))
        drawn = np.asarray(mp.as_drawn(blurred, figure)).astype(int)
        inside = drawn[..., 3] > 127
        # Skin everywhere on the figure, nowhere bluish.
        self.assertGreater((drawn[..., 0] - drawn[..., 2])[inside].min(), 0)

    def test_the_drawing_lies_where_its_figurine_does(self):
        source, figure = drawing()
        crop, _inside = mp.cropped(source, figure)
        drawn, figurine = mp.as_drawn(source, figure), mp.in_colours_of(source, crop, figure)
        self.assertEqual(drawn.mode, "RGBA")
        lines = np.asarray(drawn.convert("L"))[:, drawn.width // 2]
        self.assertLess(lines.min(), 60)  # Its ink is on the paint.
        if figurine.size == drawn.size:
            np.testing.assert_array_equal(
                np.asarray(drawn.getchannel("A")).any(), np.asarray(figurine.getchannel("A")).any()
            )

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

    def test_a_render_a_few_pixels_off_meets_the_drawing(self):
        source, _figure = drawing()
        moved = source.transform(source.size, Image.Transform.AFFINE, (1.02, 0, -9, 0, 1.02, -7))
        apart = [
            np.abs(np.asarray(one, float) - np.asarray(source, float)).mean()
            for one in (moved, mp.aligned(moved, source))
        ]
        self.assertLess(apart[1], apart[0] / 3)

    def test_a_painted_mark_the_edit_model_left_out_comes_back(self):
        source, figure = drawing(lines=False)
        plain = source.copy()
        middle = source.width // 2
        ImageDraw.Draw(source).ellipse((middle - 4, 290, middle + 4, 325), fill=(0, 60, 230))
        ground = (600 - source.width) // 2, (600 - source.height) // 2
        spot = middle + ground[0], 307 + ground[1]
        red, _green, blue = mp.in_colours_of(source, plain, figure).convert("RGB").getpixel(spot)
        self.assertGreater(blue - red, 80)

    def test_two_different_hands_are_named_for_every_side(self):
        picture, figure = Image.new("RGB", (400, 600), "white"), np.zeros((600, 400), bool)
        draw = ImageDraw.Draw(picture)
        for box, colour in (
            ((160, 50, 240, 550), (90, 30, 40)),
            ((40, 250, 160, 280), (225, 230, 232)),
            ((240, 250, 360, 280), (15, 15, 18)),
        ):
            draw.rectangle(box, fill=colour)
            figure[box[1] : box[3], box[0] : box[2]] = True
        self.assertEqual(mp.hands(picture, figure), ("white", "black"))
        self.assertIn(
            "left edge of this picture is black", mp.words_for("back", ("white", "black"))
        )
        self.assertIn("a black hand", mp.words_for("left", ("white", "black")))
        self.assertIn("a white hand", mp.words_for("right", ("white", "black")))
        self.assertNotIn("hand", mp.words_for("left", ("white", "white")))


class OwnLightTests(unittest.TestCase):
    """A model that takes the picture for paint gets the figurine in its own even light."""

    def test_the_figurine_keeps_its_colours_and_outline(self):
        picture, figure = drawing()
        render = Image.new("RGB", (400, 400), (90, 160, 220))
        seen = []

        def outline(image):
            seen.append(image.size)
            return mp.cropped(picture, figure)[1]

        with patch.object(mp, "_edited", return_value=render):
            made = mp.as_figurine(picture, figure, None, outline=outline)
            np.testing.assert_allclose(
                np.asarray(made)[np.asarray(made)[..., 3] > 0][:, :3].mean(0),
                (90, 160, 220),
                atol=8,
            )
            self.assertEqual(len(seen), 1)
            with self.assertRaises(RuntimeError):  # Another pose cannot stand in for it.
                mp.as_figurine(
                    picture, figure, None, outline=lambda i: np.zeros((i.height, i.width), bool)
                )


class AroundTests(unittest.TestCase):
    """The steps around a 3D job; none of them may cost the user the model."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = Path(folder.name) / "model.glb"
        self.painted = Path(folder.name) / "painted.glb"
        for path in (self.model, self.painted):
            path.write_bytes(b"glTF")
        self.sides = self.face = False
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
            patch.object(mp, "faces_viewer", side_effect=lambda _picture: self.face),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def make(self, picture, views=None, other=None):
        self.views, self.other = views, other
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
        # The paint is the drawing itself: a figurine's soft face is someone else's.
        paint_with = np.asarray(paint.call_args.args[1].convert("L"))
        self.assertLess(paint_with[:, paint_with.shape[1] // 2].min(), 60)
        self.assertEqual(results[0].path, self.painted)
        self.assertFalse(self.model.exists())

    def test_a_render_is_used_as_it_is(self):
        self.data["input_image"] = drawing(lines=False)[0]
        _results, edit, paint = self.run_job(None, self.painted)
        edit.assert_not_called()
        self.assertEqual(self.given, [None])
        self.assertIs(paint.call_args.args[1], self.data["input_image"])

    def test_a_failed_step_leaves_the_model(self):
        results, _edit, _paint = self.run_job(None, ValueError("x"))
        self.assertEqual(results[0].path, self.model)
        self.assertTrue(self.model.exists())
        # Without the figurine the drawing itself is still painted on.
        results, _edit, _paint = self.run_job(RuntimeError("x"), self.painted)
        self.assertEqual(results[0].path, self.painted)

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

    def drawn_sides(self, sides, **chosen):
        """A job of the one-picture workflow whose other sides are drawn by an edit model."""
        self.face = True
        self.data[ct.OPTIONS_KEY] = {mp.TEMPLATE: {mp.PREPARE: False, mp.SIDES: True, **chosen}}
        with (
            patch.object(mp, "multi_view_model", return_value=("multi", "multi.st")),
            patch.object(mp, "editor", return_value=("klein", "klein", "edit")),
            patch.object(mp, "other_sides", return_value=sides) as draw,
            patch.object(mesh_paint, "run", return_value=self.painted) as paint,
            patch.object(mesh_upright, "stand", return_value=0) as stand,
        ):
            results = mp.around(mp.TEMPLATE, self.data, None, self.make)
        stand.assert_called_once_with(self.painted)
        self.assertEqual(results[0].path, self.painted)
        return draw, paint

    def test_a_character_is_built_from_every_side(self):
        views, sides = {"front": 1}, {"back": 2}
        _draw, paint = self.drawn_sides((views, sides))
        self.assertEqual((self.views, self.other), (views, ("multi", "multi.st")))
        self.assertIs(self.given[0], self.source)
        self.assertEqual(paint.call_args.args[4], sides)

    def test_wrong_sides_leave_the_one_picture_workflow(self):
        _draw, paint = self.drawn_sides(None)
        self.assertEqual((self.given, self.views, self.other), ([None], None, None))
        self.assertEqual(paint.call_args.args[4], {})

    def test_values_set_by_hand_and_the_switch_keep_the_workflow(self):
        for chosen in ({"241.resolution": 512}, {mp.SIDES: False}):
            draw, _paint = self.drawn_sides(({}, {}), **chosen)
            draw.assert_not_called()
            self.assertIsNone(self.other)
            self.model.write_bytes(b"glTF")

    def test_front_and_back_in_one_picture_need_only_the_side_drawn(self):
        from ruinedfooocus.features.image_processing import turnaround

        self.sides, pair = True, {"front": self.source, "back": self.source}
        for found in (({"left": 1}, {"back": 2}), None):
            with patch.object(turnaround, "front_and_back", return_value=pair):
                self.given = []
                draw, _paint = self.drawn_sides(found)
            back = draw.call_args.args[4]
            self.assertEqual((back[0].size, back[1].shape), (self.source.size, self.figure.shape))
            self.assertEqual(self.views, found and found[0])
            # Without the side the workflow gets the whole picture and says what it misses.
            self.assertEqual(self.given, [self.source if found else None])
            self.model.write_bytes(b"glTF")

    def test_one_picture_is_built_as_it_is_unless_asked(self):
        self.assertFalse(mp.wanted({}, mp.SIDES))
        self.assertTrue(mp.wanted({}, mp.SIDES, many=True))
        shown = {option["name"]: option["default"] for option in mp.options(True)}
        switches = dict.fromkeys((mp.PREPARE, mp.SIDES, mp.COLOURS), True)
        self.assertEqual(shown, switches | {mp.DRAWS: mp.AUTOMATIC})
        self.face = True
        with (
            patch.object(mp, "TEMPLATE", "mesh"),
            patch.object(mp, "editor", return_value=("klein", "klein", "edit")),
            patch.object(mp, "other_sides") as draw,
        ):
            self.run_job(Image.new("RGBA", (64, 64)), self.painted)
        draw.assert_not_called()

    def test_a_back_the_picture_shows_is_used_without_the_switch(self):
        from ruinedfooocus.features.image_processing import turnaround

        pair = {"front": self.source, "back": self.source}
        self.face = True
        self.data[ct.OPTIONS_KEY] = {mp.TEMPLATE: {mp.PREPARE: False}}
        with (
            patch.object(turnaround, "front_and_back", return_value=pair),
            patch.object(mp, "multi_view_model", return_value=("multi", "multi.st")),
            patch.object(mp, "editor", return_value=("klein", "klein", "edit")),
            patch.object(mp, "other_sides", return_value=({"left": 1}, {"back": 2})) as draw,
            patch.object(mesh_paint, "run", return_value=self.painted),
            patch.object(mesh_upright, "stand", return_value=0),
        ):
            mp.around(mp.TEMPLATE, self.data, None, self.make)
        draw.assert_called_once()
        self.assertEqual(self.other, ("multi", "multi.st"))

    def test_hair_and_props_do_not_hide_that_a_figure_leans(self):
        rng = np.random.default_rng(3)
        body = rng.uniform(-1, 1, (40000, 3)) * (0.15, 0.5, 0.05)
        lantern = rng.uniform(-1, 1, (300, 3)) * (0.04, 0.07, 0.04) + (0.2, 0.15, 0.4)
        leaning = mesh_upright.turned(np.concatenate([body, lantern]), -15)
        self.assertAlmostEqual(mesh_upright.lean(leaning), 15, delta=3)
        self.assertEqual(mesh_upright.lean(np.concatenate([body, lantern])), 0)

    def test_a_given_side_is_set_to_the_size_of_the_front(self):
        front = np.zeros((600, 400), bool)
        front[50:550, 100:300] = True
        small, figure = drawing(lines=False, size=(200, 300))
        figure = np.zeros((300, 200), bool)
        figure[20:270, 60:160] = True
        picture, mask = mp._at_size_of(small, figure, (400, 600), front)
        self.assertEqual(picture.size, (400, 600))
        self.assertEqual(mp.bounds_of(mask), (100, 50, 300, 550))

    def test_drawn_sides_are_checked(self):
        front = np.zeros((600, 400), bool)
        front[50:550, 100:300] = True
        front[50:200, 60:100] = True  # An arm: on the other side from behind.
        side = np.zeros((600, 400), bool)
        side[50:550, 150:250] = True
        shapes = {"front": front, "back": front[:, ::-1], "left": side}
        drawn = dict.fromkeys(shapes, self.source)
        self.assertIsNone(mp._wrong_sides(drawn, shapes))
        self.assertIn("profile", mp._wrong_sides(drawn, {**shapes, "left": front.repeat(2, 1)}))
        small = np.zeros((600, 400), bool)
        small[300:550, 150:250] = True
        self.assertIn("height", mp._wrong_sides(drawn, {**shapes, "back": small}))
        self.face = True
        self.assertIn("face", mp._wrong_sides(drawn, shapes))

    def test_both_switches_off_runs_the_plain_template(self):
        results, edit, paint = self.run_job(
            **{mp.PREPARE: False, mp.COLOURS: False, mp.SIDES: False}
        )
        edit.assert_not_called()
        paint.assert_not_called()
        self.assertEqual((self.given, results[0].path), ([None], self.model))


class EditorChoiceTests(unittest.TestCase):
    """Which installed model redraws the picture."""

    KINDS = {"mage": "MageFlow", "qwen": "QwenImage", "small": "Flux2", "small-base": "Flux2"}

    def chosen(self, installed, choice=mp.AUTOMATIC, incomplete=()):
        import ruinedfooocus.app.state as shared

        models = SimpleNamespace(
            get_names=lambda _kind: installed, get_file=lambda _kind, name: Path(name)
        )
        token = mp._CHOSEN.set(choice)
        try:
            with (
                patch.object(shared, "models", models),
                patch.object(ct, "native_class", side_effect=lambda path: self.KINDS[path.name]),
                patch.object(
                    ct,
                    "companion_files",
                    side_effect=lambda path: ["encoder"] if path.name in incomplete else [],
                ),
                patch.object(
                    ct,
                    "instruction_edit_template_for",
                    side_effect=lambda name: None if name == "plain" else f"edit-{name}",
                ),
            ):
                found = mp.with_installed([{"name": mp.DRAWS}, {"name": "other"}])
                self.labels = found[0]["choice_labels"]
                return mp.editor(), found[0]["choices"]
        finally:
            mp._CHOSEN.reset(token)

    def test_automatic_takes_the_best_and_no_model_that_changes_the_character(self):
        row, choices = self.chosen(["plain", "mage", "qwen", "small-base", "small"])
        self.assertEqual(row, ("small", Path("small"), "edit-small"))
        self.assertEqual(choices, [mp.AUTOMATIC, "small", "small-base", "qwen", "mage"])
        self.assertEqual(set(self.labels), set(choices[1:]))
        self.assertEqual(self.chosen(["mage", "qwen"])[0][0], "qwen")
        self.assertEqual(self.chosen(["mage", "plain"]), (None, [mp.AUTOMATIC, "mage"]))

    def test_automatic_takes_a_model_whose_parts_are_there(self):
        both = ["qwen", "small"]
        self.assertEqual(self.chosen(both, incomplete=["small"])[0][0], "qwen")
        self.assertEqual(self.chosen(both, incomplete=both)[0][0], "small")
        self.assertEqual(self.chosen(both, "small", incomplete=["small"])[0][0], "small")

    def test_the_users_choice_counts_while_it_is_installed(self):
        self.assertEqual(self.chosen(["mage", "small"], "mage")[0][0], "mage")
        self.assertEqual(self.chosen(["mage", "small"], "deleted")[0][0], "small")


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

    def baked(self, texture, picture, share):
        """What ComfyUI's bake makes of a texture: the picture mixed in by its share."""
        mixed = texture * (1 - share[..., None]) + np.float32(picture) * share[..., None]
        return (mixed * 255 + 0.5).astype(np.uint8)

    def paint(self, guess, real, share):
        texture = (guess * 255 + 0.5).astype(np.uint8)
        arrived = mesh_paint.arrived(texture, self.baked(guess, (1, 0, 1), share))
        np.testing.assert_allclose(arrived, share, atol=0.02)
        seen = (share * 255).astype(np.uint8)
        views = [(self.baked(guess, real, share), arrived, seen)]
        return mesh_paint.recoloured(texture, views) / 255

    def test_the_picture_corrects_what_it_shows_and_the_rest_to_match(self):
        guess = np.full((64, 64, 3), 0.5, np.float32)
        share = np.zeros((64, 64), np.float32)
        share[:, :32] = 1
        result = self.paint(guess, (0.9, 0.5, 0.3), share)
        for column in (5, 60):  # Seen, and on the back.
            np.testing.assert_allclose(result[30, column], (0.9, 0.5, 0.3), atol=0.02)

    def test_a_grazed_surface_keeps_the_corrected_guess(self):
        guess = np.full((64, 64, 3), 0.5, np.float32)
        real = np.zeros((64, 64, 3), np.float32)
        real[:, :40] = 0.5
        share = np.where(np.arange(64) < 40, 1, 0.1).astype(np.float32) * np.ones((64, 1), "f4")
        result = self.paint(guess, real, share)
        np.testing.assert_allclose(result[30, 60], 0.5, atol=0.02)

    def test_a_guess_that_looks_like_the_picture_leaves_no_hole(self):
        # White cloth guessed right in patches was taken for "not painted" there.
        guess = np.full((64, 64, 3), 0.9, np.float32)
        guess[:, ::2] = 0.6
        result = self.paint(guess, (0.9, 0.9, 0.9), np.ones((64, 64), np.float32))
        np.testing.assert_allclose(result, 0.9, atol=0.01)

    def test_a_picture_is_not_laid_on_where_the_model_has_something_else(self):
        across, down = np.meshgrid(np.linspace(-0.5, 0.5, 700), np.linspace(-0.5, 0.5, 700))
        # Skin with a pattern, and a strand of hair hanging in front of it.
        strand = np.abs(across - 0.2) < 0.03
        points = np.stack([across.ravel(), down.ravel(), np.where(strand, 0.1, 0).ravel()], 1)
        skin, hair = np.uint8([240, 210, 195]), np.uint8([170, 165, 230])
        colours = np.where(strand.ravel()[:, None], hair, skin)
        camera = {"position": (0, 0, 3), "target": (0, 0, 0), "fov": 20.0}
        inside = np.zeros((768, 768), bool)
        inside[30:-30, 30:-30] = True
        # The drawing has a shorter strand, and a stripe the model lacks.
        drawn = np.full((768, 768, 3), skin)
        left, right = (
            round(384 + 768 * x / (2 * 2.9 * np.tan(np.radians(10)))) for x in (0.17, 0.23)
        )
        drawn[:620, left:right] = hair
        drawn[500:530, 100:350] = (60, 60, 70)
        same, pairs = mesh_paint.agreeing(
            (points, colours), camera, drawn, inside, mesh_paint.SAME_SIDE
        )
        self.assertEqual(len(pairs[0]), len(pairs[1]))
        middle = (left + right) // 2
        self.assertGreater(same[100:560, middle].min(), 0.9)  # Hair on hair.
        self.assertLess(same[660:720, middle].max(), 0.1)  # Skin on the strand.
        self.assertGreater(same[495:535, 150:300].min(), 0.9)  # The pattern on a wide surface.
        self.assertEqual(same[:20].max(), 0)

    def test_nothing_of_the_picture_leaks_across_a_seam(self):
        # Two pixels away in the texture lies quite another part of the model.
        share = np.ones((16, 16), np.float32)
        share[:, 8:] = 0
        used = mesh_paint._smooth(share)
        self.assertEqual((used[:, :8].min(), used[:, 8:].max()), (1, 0))

    def test_black_hair_does_not_learn_from_a_few_pixels_of_green_eyes(self):
        guess = np.tile(np.float32([0.09, 0.09, 0.11]), (1000, 1))
        real = np.tile(np.float32([0.25, 0.28, 0.38]), (1000, 1))
        real[:120] = (0, 1, 0)
        dark = np.zeros((3000, 3), np.float32)
        table = mesh_paint.colour_table(
            np.concatenate([guess, dark]), np.concatenate([real, dark + (0, 0.1, 0)])
        )
        cell = tuple((guess[0] * mesh_paint.BINS).astype(int))
        np.testing.assert_allclose(table[(slice(0, 3), *cell)], (0.16, 0.19, 0.27), atol=0.02)

    def test_colours_are_learnt_from_the_whole_view_when_it_is_given(self):
        pairs = [(np.full((8192, 3), 0.5, "f4"), np.full((8192, 3), (0.9, 0.5, 0.3), "f4"))]
        learnt = mesh_paint.pairs_picture(pairs)
        self.assertEqual(learnt.shape, (16, 1024, 3))
        texture = np.full((64, 64, 3), 128, np.uint8)
        nothing = np.zeros((64, 64), np.float32)
        views = [(texture, nothing, nothing.astype(np.uint8))]
        result = mesh_paint.recoloured(texture, views, learnt) / 255
        np.testing.assert_allclose(result[30, 30], (0.9, 0.5, 0.3), atol=0.02)

    def test_each_side_is_seen_by_its_own_camera(self):
        points = np.random.default_rng(1).uniform(-1, 1, (60000, 3)) * (0.25, 0.5, 0.1)
        for side, axis, sign in (("left", 0, 1), ("back", 2, -1), ("right", 0, -1)):
            turn = np.radians(mesh_paint.SIDES[side])
            right = (np.cos(turn), 0, -np.sin(turn))
            seen = points @ np.stack([right, (0, 1, 0), (np.sin(turn), 0, np.cos(turn))]).T
            *_, outline = mesh_paint._seen_from(seen, 30, 384)
            camera = mesh_paint.camera_of(points, outline, side)
            self.assertGreater(camera["match"], 0.95)
            towards = np.subtract(camera["position"], camera["target"])
            self.assertEqual(int(np.abs(towards).argmax()), axis)
            self.assertGreater(towards[axis] * sign, 0)


class UprightTests(unittest.TestCase):
    def figure(self, angle):
        points = np.random.default_rng(2).uniform(-1, 1, (40000, 3)) * (0.2, 0.5, 0.08)
        return mesh_upright.turned(points, -angle)

    def test_a_leaning_figure_is_told_from_a_standing_and_a_sitting_one(self):
        self.assertAlmostEqual(mesh_upright.lean(self.figure(12)), 12, delta=1)
        self.assertEqual(mesh_upright.lean(self.figure(1)), 0)
        sitting = self.figure(0)
        sitting[sitting[:, 1] < 0, 2] += 0.35
        self.assertEqual(mesh_upright.lean(sitting), 0)
        self.assertEqual(mesh_upright.lean(self.figure(0) * (1, 1, 5)), 0)

    def test_the_file_stands_in_the_same_place_and_size(self):
        points = self.figure(12).astype(np.float32)
        document = {
            "asset": {"version": "2.0"},
            "buffers": [{"byteLength": points.nbytes * 2 + 12}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": points.nbytes},
                {"buffer": 0, "byteOffset": points.nbytes, "byteLength": points.nbytes},
                {"buffer": 0, "byteOffset": points.nbytes * 2, "byteLength": 12},
            ],
            "accessors": [
                {"bufferView": 0, "componentType": 5126, "count": len(points), "type": "VEC3"},
                {"bufferView": 1, "componentType": 5126, "count": len(points), "type": "VEC3"},
                {"bufferView": 2, "componentType": 5125, "count": 3, "type": "SCALAR"},
            ],
            "meshes": [
                {"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}
            ],
            "nodes": [{"mesh": 0}],
        }
        normals = np.tile(np.float32([0, 0, 1]), (len(points), 1))
        packed = points.tobytes() + normals.tobytes() + np.uint32([0, 1, 2]).tobytes()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "a.glb")
            _write_glb(path, document, packed)
            self.assertAlmostEqual(mesh_upright.stand(path), 12, delta=1)
            after = mesh_paint.points_of(path)
            self.assertEqual(mesh_upright.stand(path), 0)
            kept, binary = _read_glb(path.read_bytes())
        self.assertAlmostEqual(np.ptp(after[:, 1]), np.ptp(points[:, 1]), places=4)
        middle = (after.min(0) + after.max(0)) / 2 - (points.min(0) + points.max(0)) / 2
        np.testing.assert_allclose(middle, 0, atol=1e-4)
        np.testing.assert_allclose(kept["accessors"][0]["min"], after.min(0), atol=1e-5)
        turned = np.frombuffer(binary, np.float32, 3, points.nbytes)
        self.assertAlmostEqual(float(np.linalg.norm(turned)), 1, places=5)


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

    def test_the_shape_can_be_built_from_some_sides_with_the_front_counted_more(self):
        def graph():
            sides = {name: [name, 0] for name in ("front", "left", "back", "right")}
            return {
                "1": {"class_type": "Pixal3DMultiViewConditioning", "inputs": sides},
                "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0]}},
            }

        prompt = graph()
        mesh_nodes.shape_views(prompt, None)
        self.assertEqual(prompt, graph())
        mesh_nodes.shape_views(prompt, "front back")
        self.assertEqual(set(prompt["1"]["inputs"]), {"front", "back"})
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["1", 0])
        prompt = graph()
        mesh_nodes.shape_views(prompt, "front front left back right")
        self.assertEqual(len(prompt["1"]["inputs"]), 4)
        self.assertEqual(prompt["2"]["inputs"]["positive"], ["1:front", 0])
        self.assertEqual(
            prompt["1:front"]["inputs"], {"positive": ["1", 0], "negative": ["1", 1], "times": 2}
        )

    def test_the_front_is_repeated_in_what_the_model_reads(self):
        seen = {}

        def project(pack, stage, **_given):
            seen.update(pack, stage=stage)
            return torch.zeros(2)

        package = ModuleType("comfy.ldm.trellis2")
        package.model = SimpleNamespace(compute_stage_proj_feats=project)
        modules = {name: ModuleType(name) for name in ("comfy", "comfy.ldm")}
        views = torch.arange(3.0)[:, None]
        stage = {"feature_map": views, "feature_map_hr": None, "image_resolution": 512}
        pack = {
            "stages": {"ss": stage},
            "transform_matrix": views,
            "camera_angle_x": views[:, 0],
            "mesh_scale": torch.ones(1),
            "num_views": 3,
        }
        side = [["tokens", {"proj_feat_pack": pack, "trellis2_proj_feats": torch.ones(2)}]]
        with patch.dict(sys.modules, {**modules, "comfy.ldm.trellis2": package}):
            positive, negative = mesh_nodes.RFFrontViews().weigh(side, side, 2)
        new = negative[0][1]["proj_feat_pack"]
        self.assertEqual((new["num_views"], seen["stage"]), (4, "ss"))
        self.assertEqual(new["stages"]["ss"]["feature_map"][:, 0].tolist(), [0, 0, 1, 2])
        self.assertEqual(new["camera_angle_x"].tolist(), [0, 0, 1, 2])
        self.assertEqual(positive[0][1]["trellis2_proj_feats"].sum(), 0)
        self.assertEqual(pack["num_views"], 3)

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
