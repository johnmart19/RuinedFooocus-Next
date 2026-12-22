"""Edits by instruction (FLUX.2 Klein) limited to a painted area, or mixed by strength."""

import unittest
from unittest.mock import patch

from PIL import Image, ImageDraw

from ruinedfooocus.features.generation import comfy_templates as ct


def stage_into(saved):
    return lambda image: saved.append(image) or f"{len(saved)}.png"


class LimitedEditTests(unittest.TestCase):
    def setUp(self):
        self.picture = Image.new("RGB", (1600, 900), (40, 40, 50))
        self.mask = Image.new("L", self.picture.size, 0)
        ImageDraw.Draw(self.mask).ellipse((700, 300, 800, 380), fill=255)

    def test_a_small_area_is_edited_on_a_cutout_and_put_back_at_full_size(self):
        saved = []
        limit = {"mask": self.mask, "grow": 8, "strength": 1.0, "keep": False}
        part, back = ct._staged_limited_edit(self.picture, limit, stage_into(saved))
        left, top, right, bottom = back["box"]
        self.assertEqual(part.size, (right - left, bottom - top))
        self.assertLess(part.width, 800)
        self.assertEqual(saved[0].size, (1600, 900))  # the original it goes back into
        self.assertEqual(saved[1].getpixel((750 - left, 340 - top)), 255)
        self.assertEqual(saved[1].getpixel((2, 2)), 0)

    def test_strength_mixes_the_whole_result_with_the_original(self):
        saved = []
        limit = {"mask": None, "grow": 0, "strength": 0.4, "keep": True}
        part, back = ct._staged_limited_edit(self.picture, limit, stage_into(saved))
        self.assertEqual((part.size, back["box"]), ((1600, 900), (0, 0, 1600, 900)))
        self.assertEqual(saved[1].getextrema(), (255, 255))
        self.assertEqual(back["strength"], 0.4)

    def test_an_outpaint_tells_the_model_which_sides_to_fill(self):
        scene = Image.effect_noise((400, 300), 90).convert("RGB")
        saved = []
        limit = {"margins": (64, 0, 32, 0), "feather": 32}
        part, back = ct._staged_limited_edit(scene, limit, stage_into(saved))
        self.assertEqual(part.size, (496, 300))
        self.assertEqual(part.getpixel((5, 5)), ct.BLANK_SIDES)
        self.assertNotIn("extended", back)
        words = ct._outpaint_instruction(limit["margins"], "a forest")
        self.assertIn("on the left and right", words)
        self.assertTrue(words.endswith("The scene: a forest"))

    def test_the_result_is_scaled_and_composited_into_the_original(self):
        prompt = {"9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0]}}}
        nodes = {}
        back = {"image": "o.png", "mask": "m.png", "box": (10, 20, 410, 320)}
        ct._restore_unpainted(prompt, nodes, None, None, back)
        self.assertEqual(prompt["9"]["inputs"]["images"], ["rf:composite:9", 0])
        size = nodes["rf:whole-size:9"]["inputs"]
        self.assertEqual((size["width"], size["height"]), (400, 300))
        self.assertEqual(nodes["rf:composite:9"]["inputs"]["destination"], ["rf:whole", 0])

    def test_small_text_is_not_doubled_and_new_content_shows(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        old = torch.full((1, 400, 600, 3), 0.2)
        old[:, 100:200, 100:300:8] = 0.9  # thin lines, as small text
        drawn = torch.full((1, 400, 600, 3), 0.4)
        drawn[:, 100:200, 101:301:8] = 1.0  # the same lines, brighter and 1 px off
        drawn[:, 250:350, 420:520] = torch.tensor([1.0, 0.0, 0.0])  # a new red box
        (result,) = RFKeepDetail().keep(drawn, old, 0, 0, 0.5)
        row = result[0, 150, 140:260, 0]
        self.assertGreater(float(row[::8].max() - row[4::8].max()), 0.5)
        self.assertGreater(float(result[0, 300, 470, 0] - result[0, 300, 470, 1]), 0.3)
        self.assertAlmostEqual(float(result[0, 30, 30, 0]), 0.3, delta=0.03)

    def test_a_new_color_and_a_new_digit_are_not_undone(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        old = torch.full((1, 400, 1600, 3), 0.1)
        old[:, 100:200, 100:140] = torch.tensor([0.9, 0.1, 0.1])  # a red bar
        old[:, 100:140, 800:808] = 0.95  # a stroke of a digit
        drawn = old.clone()
        drawn[:, 100:200, 100:140] = torch.tensor([0.1, 0.4, 0.9])  # the same bar in blue
        drawn[:, 100:140, 800:808] = 0.1
        drawn[:, 116:124, 780:830] = 0.95  # another digit in its place
        (result,) = RFKeepDetail().keep(drawn, old, 0, 0, 1.0)
        self.assertLess(float((result - drawn).abs()[:, 90:210, 90:150].max()), 0.1)
        self.assertLess(float((result - drawn).abs()[:, 116:124, 785:825].max()), 0.1)
        self.assertLess(float((result - old).abs()[:, 100:200, 160:300].max()), 0.02)  # no glow

    def test_a_change_too_small_to_recognise_is_kept_as_the_model_drew_it(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        old = torch.full((1, 400, 600, 3), 0.3)
        drawn = old.clone()
        drawn[:, 200:204, 300:304] = 0.6
        self.assertIs(RFKeepDetail().keep(drawn, old, 0, 0, 1.0)[0], drawn)

    def test_text_in_quotes_is_recognised(self):
        from ruinedfooocus.server.routes.editor import QUOTED

        self.assertTrue(QUOTED.search('Change the date to "24 DEC 2026".'))
        self.assertTrue(QUOTED.search("Напиши «Привет» на вывеске"))
        self.assertFalse(QUOTED.search("Don't touch the girl's hat"))

    def test_only_models_that_edit_by_instruction_take_part(self):
        index = {"edit": {"tags": ["Image Edit"]}, "style": {"tags": ["Style Reference"]}}
        with patch.object(ct, "template_index", return_value=index):
            with patch.object(ct, "edit_template_for", return_value="edit"):
                self.assertEqual(ct.instruction_edit_template_for("klein"), "edit")
            with patch.object(ct, "edit_template_for", return_value="style"):
                self.assertIsNone(ct.instruction_edit_template_for("krea2"))
        self.assertIsNone(ct.instruction_edit_template_for(None))


if __name__ == "__main__":
    unittest.main()
