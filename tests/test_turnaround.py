"""One picture of a character from several sides becomes the views 3D models read."""

import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.features.image_processing import turnaround

GREY, SKIN, HAIR, COAT = (150, 150, 155), (230, 190, 170), (60, 30, 20), (20, 60, 160)


def sheet(kinds, looks_left=True):
    """A row of simple people: "front", "back" or "side"."""
    image = Image.new("RGB", (300 * len(kinds), 600), GREY)
    draw = ImageDraw.Draw(image)
    for index, kind in enumerate(kinds):
        x = 300 * index + 150
        half = 30 if kind == "side" else 90
        draw.rectangle((x - half, 130, x + half, 540), fill=COAT)
        draw.ellipse((x - 30, 50, x + 30, 130), fill=SKIN if kind == "front" else HAIR)
        ahead = (-30, 0) if looks_left else (0, 30)
        toes = ahead if kind == "side" else (0, 0)
        draw.rectangle((x - 25 + toes[0], 535, x + 25 + toes[1], 560), fill=COAT)
    return image


class SplitTests(unittest.TestCase):
    def test_every_order_gives_the_four_sides(self):
        for kinds in (
            ("front", "side", "back", "side"),
            ("front", "back", "side", "back"),
            ("front", "side", "back"),
            ("front", "side", "back", "front"),
        ):
            with self.subTest(kinds):
                views = turnaround.split_views(sheet(kinds), lambda *_: None)
                self.assertEqual(set(views), set(turnaround.VIEWS))
                self.assertLess(views["left"].width, views["front"].width)
                head = views["back"].crop((0, 0, views["back"].width, 90)).getcolors(100000)
                self.assertNotIn(SKIN, [color for _count, color in head])

    def test_the_back_is_the_one_without_a_face(self):
        # Fair hair looks like skin: only the face finder tells the half-turned view.
        image = sheet(("front", "front", "back", "side"))
        seen = []

        def shows_face(_image, figure):
            seen.append(figure.left)
            return figure.left < 600

        back = turnaround.split_views(image, shows_face)["back"]
        self.assertEqual(back.getpixel((back.width // 2, 40)), HAIR)
        self.assertEqual(len(seen), 2)

    def test_long_hair_from_the_side_is_kept_whole(self):
        image = sheet(("front", "side", "back"))
        ImageDraw.Draw(image).line((470, 90, 520, 300, 575, 500), fill=HAIR, width=12)
        views = turnaround.split_views(image, lambda *_: None)
        colours = views["left"].crop((views["left"].width - 45, 380, views["left"].width, 500))
        self.assertIn(HAIR, [colour for _count, colour in colours.getcolors(100000)])

    def test_a_drawn_right_side_is_used_instead_of_a_mirror(self):
        image = sheet(("front", "side", "back", "side"))
        other = sheet(("side",), looks_left=False)
        ImageDraw.Draw(other).rectangle((130, 250, 170, 300), fill=(220, 220, 40))
        image.paste(other, (900, 0))
        views = turnaround.split_views(image, lambda *_: None)
        yellow = [
            any(colour == (220, 220, 40) for _count, colour in views[name].getcolors(100000))
            for name in ("left", "right")
        ]
        self.assertEqual(yellow, [False, True])

    def test_the_side_that_was_drawn_is_told_from_its_shoes(self):
        for looks_left in (True, False):
            image = sheet(("front", "side", "back"), looks_left)
            mask = turnaround.figure_mask(image)
            figure = turnaround.find_figures(mask)[1]
            self.assertEqual(turnaround.faces_left(mask, figure), looks_left)

    def test_arms_stretched_over_a_neighbour_do_not_join_them(self):
        image = sheet(("front", "side", "back", "side"))
        draw = ImageDraw.Draw(image)
        for x in (150, 750):  # T-pose, the hands above the neighbours' hair
            draw.rectangle((x, 135, x + 90, 150), fill=COAT)
            draw.rectangle((x + 85, 15, x + 95, 150), fill=COAT)
            draw.rectangle((x + 85, 15, x + 290, 30), fill=COAT)
        views = turnaround.split_views(image, lambda *_: None)
        self.assertGreater(views["front"].width, 2 * views["left"].width)
        # Nothing of the front view's arm is left above the side view's head.
        top = views["left"].crop((0, 0, views["left"].width, 5)).getcolors(1000)
        self.assertNotIn(COAT, [color for _count, color in top])

    def test_pictures_without_all_sides_are_refused(self):
        with self.assertRaisesRegex(ValueError, "Found 1 figure"):
            turnaround.split_views(sheet(("front",)))
        with self.assertRaisesRegex(ValueError, "same side every time"):
            turnaround.split_views(sheet(("front", "front", "front", "front")))

    def test_white_tpose_sleeves_are_not_sliced_into_fake_side_views(self):
        # Two white-outlined T-pose figures on a white background must report 2 figures
        # (refused cleanly), never slice the outstretched sleeves into bogus narrow views.
        image = Image.new("RGB", (900, 600), (255, 255, 255))
        draw = ImageDraw.Draw(image)
        for cx in (225, 675):
            # Outlined white torso + legs
            draw.rectangle(
                (cx - 45, 130, cx + 45, 520), fill=(255, 255, 255), outline=(20, 20, 20), width=3
            )
            # Outlined white T-pose sleeves stretching wide
            draw.rectangle(
                (cx - 170, 150, cx + 170, 195), fill=(255, 255, 255), outline=(20, 20, 20), width=3
            )
            # Head
            draw.ellipse(
                (cx - 30, 60, cx + 30, 130), fill=(240, 210, 190), outline=(20, 20, 20), width=3
            )
        with self.assertRaisesRegex(ValueError, "Found 2 figure"):
            turnaround.split_views(image, lambda *_: None)

    def test_the_sheet_has_four_equal_cells(self):
        views = turnaround.split_views(sheet(("front", "side", "back")), lambda *_: None)
        self.assertEqual(turnaround.compose_sheet(views, 256).size, (1024, 256))


class WorkflowTests(unittest.TestCase):
    FILES = {view: f"{view}.png" for view in turnaround.VIEWS}

    def test_pixal3d_cuts_the_cells_in_order(self):
        prompt = {
            str(index): {"class_type": "ImageCropV2", "inputs": {"crop_region": {"x": x}}}
            for index, x in enumerate((3182, 0, 4728, 1652))
        }
        prompt["9"] = {"class_type": "LoadImage", "inputs": {"image": "sheet_sample.png"}}
        ct._use_views(prompt, "mine.png", self.FILES)
        found = [prompt[str(i)]["inputs"]["crop_region"]["x"] for i in range(4)]
        self.assertEqual(found, [2048, 0, 3072, 1024])
        self.assertEqual(prompt["9"]["inputs"]["image"], "mine.png")

    def test_front_and_back_alone_are_told_from_two_people(self):
        def face(image, figure):
            x = (figure.left + figure.right) // 2
            return image.getpixel((x, figure.top + 40)) == SKIN

        pair = turnaround.front_and_back(sheet(("front", "back")), face)
        self.assertEqual(set(pair), {"front", "back"})
        self.assertLess(pair["front"].width, 300)
        for kinds in (("front", "front"), ("front",), ("front", "side"), ("front", "side", "back")):
            self.assertIsNone(turnaround.front_and_back(sheet(kinds), face), kinds)

    def test_hunyuan3d_gets_a_file_for_each_side(self):
        prompt = {
            side: {"class_type": "LoadImage", "inputs": {"image": f"3d_{side}_image.png"}}
            for side in ("front", "back")
        }
        ct._use_views(prompt, "mine.png", self.FILES)
        self.assertEqual(prompt["front"]["inputs"]["image"], "front.png")
        self.assertEqual(prompt["back"]["inputs"]["image"], "back.png")

    def test_a_workflow_with_a_file_per_side_takes_one_picture_of_all(self):
        for multi_view, images in ((True, 1), (False, None)):
            ct.media_loader_specs.cache_clear()
            self.addCleanup(ct.media_loader_specs.cache_clear)
            with (
                patch.object(ct, "template_kind", return_value="3d"),
                patch.object(ct, "_input_loaders", return_value=["LoadImage"] * 4),
                patch.object(ct, "_shape", return_value={"views": multi_view}),
            ):
                specs = ct.media_loader_specs("four_sides")
            self.assertEqual(specs and specs["images"], images)


if __name__ == "__main__":
    unittest.main()
