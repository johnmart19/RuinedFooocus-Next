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

    def test_a_painted_name_becomes_an_instruction_with_its_place(self):
        mask = Image.new("L", (1000, 500), 0)
        mask.paste(255, (850, 220, 910, 280))
        words = ct._painted_instruction("a camera icon", mask)
        self.assertIn("at the right of the picture, about 6% of its width", words)
        self.assertIn("with a camera icon.", words)
        self.assertIn("as the other icons beside it", words)
        self.assertNotIn("icons beside", ct._painted_instruction("a red cup", mask))
        # A sentence already says what to do.
        for own in ("Change 22 DEC to 24 DEC 2026", "Make the sky darker", ""):
            self.assertEqual(ct._painted_instruction(own, mask), own)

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
        result, _ = RFKeepDetail().keep(drawn, old, 0, 0, 0.5)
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
        result, _ = RFKeepDetail().keep(drawn, old, 0, 0, 1.0)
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

    def test_a_picture_drawn_a_few_pixels_off_is_put_back_in_place_first(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        noise = torch.rand((1, 50, 100, 3), generator=torch.Generator().manual_seed(2))
        old = 0.1 + 0.7 * (noise.repeat_interleave(16, 1).repeat_interleave(16, 2) > 0.7)
        drawn = (old.roll(5, 2) + 0.1).clamp(0, 1)
        result, _ = RFKeepDetail().keep(drawn, old, 0, 0, 0.5)
        middle = (slice(None), slice(100, 700), slice(100, 1500))
        apart = (result - old - 0.05)[middle].abs()
        self.assertLess(float(apart.mean()), 0.02)
        self.assertLess(float((apart > 0.15).float().mean()), 0.01)  # no second outline

    def test_a_painted_area_is_only_moved_back_into_place(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        noise = torch.rand((1, 50, 100, 3), generator=torch.Generator().manual_seed(2))
        old = 0.1 + 0.7 * (noise.repeat_interleave(16, 1).repeat_interleave(16, 2) > 0.7)
        drawn = old.roll(5, 2)
        drawn[:, 300:400, 600:800] = 0.5
        drawn[:, 500:540, 600:900] = torch.tensor([0.1, 0.2, 0.9])  # a bar in a new color
        old[:, 500:540, 600:900] = torch.tensor([0.9, 0.1, 0.1])
        painted = torch.zeros((1, 800, 1600))
        painted[:, 300:400, 600:800] = 1
        painted[:, 490:550, 640:860] = 1  # without the bar's ends
        result, area = RFKeepDetail().keep(drawn, old, 0, 0, 1.0, painted=painted)
        self.assertGreater(float(area[0, 510:530, 604:896].min()), 0.9)
        self.assertEqual(float(area[0, 100:200].max()), 0.0)
        apart = (result - old).abs()
        self.assertLess(float(apart[:, 100:280, 100:1500].mean()), 0.02)
        self.assertLess(float((result[:, 310:390, 620:780] - 0.5).abs().max()), 0.02)

    def test_a_redrawn_picture_is_not_mixed_with_the_old_one(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail

        noise = torch.Generator().manual_seed(1)
        old, drawn = (torch.rand((1, 25, 40, 3), generator=noise) for _ in range(2))
        old, drawn = (x.repeat_interleave(16, 1).repeat_interleave(16, 2) for x in (old, drawn))
        self.assertIs(RFKeepDetail().keep(drawn, old, 0, 0, 1.0)[0], drawn)

    def test_a_small_picture_comes_back_as_large_as_the_model_draws_it(self):
        data = {"edit_keep": True}
        with (
            patch.object(ct, "edit_request", return_value=True),
            patch.object(ct, "_model_path", return_value="klein"),
            patch.object(ct, "instruction_edit_template_for", return_value="edit"),
            patch("ruinedfooocus.features.models.effective_image_plan.get_effective_image_plan"),
        ):
            small, large = Image.new("RGB", (448, 446)), Image.new("RGB", (1672, 941))
            self.assertIsNone(ct.limited_edit({**data, "input_image": small}))
            self.assertTrue(ct.limited_edit({**data, "input_image": large})["keep"])
            text = {**data, "input_image": large, "edit_areas": True}
            self.assertTrue(ct.limited_edit(text)["areas"])
            self.assertFalse(ct.limited_edit({**text, "edit_strength": 0.4})["areas"])

    def test_a_slight_change_is_the_request_itself_not_a_word_of_a_description(self):
        from ruinedfooocus.server.routes.editor import _slight_change

        self.assertTrue(_slight_change("Make the sky slightly brighter."))
        self.assertFalse(_slight_change("Make the sky brighter."))
        self.assertFalse(_slight_change('Change the sign a little: "OPEN"'))
        self.assertFalse(_slight_change("Make the X a little bigger."))
        self.assertFalse(_slight_change("Сделай шляпу чуть больше."))
        long = "Restore this picture in a neon style with ice, snow and lightning. " * 4
        self.assertFalse(_slight_change(long + "Shrink the scene a little."))

    def test_a_new_word_is_taken_whole_and_the_rest_stays_sharp(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import RFKeepDetail, _blurred

        noise = torch.rand((1, 400, 800, 1), generator=torch.Generator().manual_seed(3))
        old = 0.2 + 0.1 * noise.repeat_interleave(2, 1).repeat_interleave(2, 2).expand(
            -1, -1, -1, 3
        )
        old = old.clone()
        old[:, 300:340, 600:1000] = 0.2
        drawn = _blurred(old.movedim(-1, 1), 3).movedim(1, -1)  # softer all over, as models draw
        for start in range(620, 960, 60):
            old[:, 305:335, start : start + 8] = 0.95
            drawn[:, 316:324, start - 12 : start + 28] = 0.95  # another letter in its place
        result, _ = RFKeepDetail().keep(drawn, old, 0, 0, 1.0, areas=True)
        self.assertLess(float((result - drawn).abs()[:, 305:335, 615:940].max()), 0.05)
        self.assertGreater(float(result[:, 500:700].std() / old[:, 500:700].std()), 0.95)

    def test_a_new_size_is_taken_as_a_whole_area(self):
        from ruinedfooocus.server.routes.editor import _new_shapes

        self.assertTrue(_new_shapes("Make the X a little bigger."))
        self.assertFalse(_new_shapes("Turn the big X in the title blue."))
        self.assertFalse(_new_shapes("Make the sky slightly brighter."))

    def test_text_in_quotes_is_recognised(self):
        from ruinedfooocus.server.routes.editor import NEW_TEXT

        self.assertTrue(NEW_TEXT.search('Change the sign to "OPEN".'))
        self.assertTrue(NEW_TEXT.search("Change the date to 24 DEC 2026."))
        self.assertTrue(NEW_TEXT.search("Напиши «Привет» на вывеске"))
        self.assertFalse(NEW_TEXT.search("Don't touch the girl's hat"))

    def test_minimax_draws_the_chosen_size_not_the_square_of_its_workflow(self):
        from types import SimpleNamespace

        node = {"prompt": "x", "width": ["2", 0], "height": ["2", 1]}
        prompt = {
            "1": {"class_type": "MiniMaxH3ImageConditioning", "inputs": node},
            "2": {"class_type": "ResolutionSelector", "inputs": {"aspect_ratio": "1:1 (Square)"}},
            "3": {"class_type": "SaveImage", "inputs": {"images": ["1", 1]}},
        }
        found = ct.roles(SimpleNamespace(prompt=prompt, controls=[], outputs=["3"]))
        self.assertEqual((found["width"].node, found["height"].widget), ("1", "height"))

    def test_a_large_picture_can_get_space_around_it(self):
        from ruinedfooocus.features.image_editing.inpaint_utils import fit_outpaint, outpaint_size

        borders = {"left": 128, "right": 128, "top": 0, "bottom": 512, "feather": 16}
        image, fitted = fit_outpaint(Image.new("RGB", (4096, 4064)), borders)
        margins = [fitted[side] for side in ("left", "top", "right", "bottom")]
        _, height = outpaint_size(image.size, margins)  # raised before
        self.assertGreater(height, 4000)
        self.assertAlmostEqual(image.width / image.height, 4096 / 4064, places=2)
        self.assertGreater(fitted["bottom"], 400)
        small = Image.new("RGB", (800, 600))
        self.assertIs(fit_outpaint(small, borders)[0], small)

    def test_a_large_sharp_picture_is_read_again(self):
        import base64
        import io

        from ruinedfooocus.app.api_runtime import decode_image

        buffer = io.BytesIO()
        Image.effect_noise((3000, 2600), 90).convert("RGB").save(buffer, "BMP")
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        self.assertGreater(len(encoded), 28_000_000)
        self.assertEqual(decode_image(encoded).size, (3000, 2600))

    def test_a_large_square_model_offers_wide_sizes_too(self):
        from ruinedfooocus.features.models.native_resolutions import _fallback_aspect_presets

        sizes = _fallback_aspect_presets(4096, 4096, 32)
        self.assertIn((4096, 4096), sizes)
        self.assertIn((4096, 2304), sizes)
        self.assertTrue(all(max(size) <= 4096 for size in sizes))

    def test_only_an_object_that_ends_nearby_is_finished(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import _finished

        painted, found = torch.zeros((1, 1, 400, 1600)), torch.zeros((1, 1, 400, 1600))
        painted[..., 180:220, 600:700] = 1
        found[..., 190:210, 660:740] = 1  # a bar painted without its end
        self.assertGreater(float(_finished(painted, found, 1.0)[..., 195:205, 705:735].min()), 0.9)
        found[..., 190:210, 660:1300] = 1  # light that changes over half the picture
        self.assertEqual(float(_finished(painted, found, 1.0)[..., 710:].max()), 0.0)

    def test_a_painted_edge_moves_out_of_a_letter_it_would_cut(self):
        import torch

        from ruinedfooocus.backends.comfy.rf_nodes import _to_a_clean_edge

        old = torch.full((1, 3, 400, 1600), 0.1)
        drawn = old.clone()
        drawn[..., 180:220, 700:760] = 0.9  # a new letter, half outside the painted area
        area = torch.zeros((1, 1, 400, 1600))
        area[..., 160:240, 600:730] = 1
        wider = _to_a_clean_edge(area, old, drawn, 1.0)
        self.assertGreater(float(wider[..., 182:218, 702:758].min()), 0.9)
        self.assertEqual(float(wider[..., 1100:].max()), 0.0)
        area[..., 700:730] = 0
        drawn[..., 180:220, 700:760] = 0.1
        self.assertIs(_to_a_clean_edge(area, old, drawn, 1.0), area)

    def test_each_purpose_names_an_installed_model(self):
        from ruinedfooocus.features.image_editing.edit_tasks import models_by_purpose

        found = models_by_purpose(
            [
                ("anima-base-v1.0.safetensors", "Anima"),
                ("flux-2-klein-9b-kv-fp8.safetensors", "Flux2Klein9B"),
                ("krea2_turbo_fp8_scaled.safetensors", "Krea2"),
                ("minimax_h3_image_pruned.safetensors", "MiniMaxH3Image"),
            ]
        )
        self.assertTrue(found["text"].startswith("minimax"))
        self.assertTrue(found["photo"].startswith("krea2_turbo"))
        self.assertTrue(found["anime"].startswith("anima"))
        self.assertTrue(found["quick"].startswith("flux-2-klein"))
        self.assertEqual(models_by_purpose([("sd_xl_base.safetensors", "SDXL")]), {})

    def test_a_first_model_is_offered_with_its_files_and_licence(self):
        from ruinedfooocus.features.image_editing import edit_tasks
        from ruinedfooocus.features.models import comfy_template_catalogue as catalogue

        self.assertEqual(set(edit_tasks.STARTERS), set(edit_tasks.MADE_FOR))
        for purpose, starter in edit_tasks.STARTERS.items():
            required = catalogue.required_files(starter["template"]) or []
            files = edit_tasks.starter_files(purpose, required, lambda item: False)
            # Every file is one the workflow really names, so it can be downloaded.
            self.assertEqual({item["name"] for item in files}, set(starter["files"]), purpose)
            self.assertTrue(starter["license_url"].startswith("https://huggingface.co/"))
            # The model it brings is the one the button then picks.
            model = next(iter(starter["files"]))
            self.assertEqual(edit_tasks.models_by_purpose([(model, "")])[purpose], model)
        have = edit_tasks.starter_files("anime", required, lambda item: True)
        self.assertEqual(have, [])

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
