"""Several character LoRAs in one picture, each on its own part."""

import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ruinedfooocus.backends.comfy import placed_loras
from ruinedfooocus.features.generation import comfy_templates as ct


def graph():
    return {
        "model": {"class_type": "UNETLoader", "inputs": {"unet_name": "m.sft"}},
        "clip": {"class_type": "CLIPLoader", "inputs": {}},
        "text": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "best quality, 2girls, solo, cafe", "clip": ["clip", 0]},
        },
        "none": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad", "clip": ["clip", 0]}},
        "size": {
            "class_type": "EmptyLatentImage",
            "inputs": {"width": 1216, "height": 832, "batch_size": 1},
        },
        "sample": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["model", 0],
                "positive": ["text", 0],
                "negative": ["none", 0],
                "latent_image": ["size", 0],
            },
        },
    }


class PlaceTests(unittest.TestCase):
    LORAS = [{"name": "b.sft", "weight": 0.9}, {"name": "a.sft", "weight": 0.8}]
    PLACES = {
        "a.sft": {"place": "left", "prompt": "drinking tea", "words": "anna, red hair"},
        "b.sft": {"place": "right", "prompt": "", "words": "bella"},
    }

    def test_everyone_is_described_in_one_text(self):
        text, own = ct.placed_prompt("best quality, 2girls, solo, cafe", self.LORAS, self.PLACES)
        self.assertEqual(
            text,
            "2girls, best quality, cafe, one continuous scene. "
            "The girl on the left: anna, red hair, drinking tea. The girl on the right: bella.",
        )
        self.assertTrue(own[0].startswith("anna, red hair, drinking tea, 2girls"))
        self.assertTrue(own[1].startswith("bella, 2girls"))
        self.assertEqual(ct.placed_prompt("cafe", self.LORAS, {}), ("cafe", []))
        one = {"a.sft": {"place": "right", "words": "anna", "prompt": ""}}
        self.assertEqual(
            ct.placed_prompt("1boy, beach", self.LORAS, one)[0],
            "1boy, beach. The boy on the right: anna.",
        )

    def place(self, prompt, loras=None, places=None, blocks=0, own=0):
        paths = SimpleNamespace(get_filename_list=lambda kind: ["a.sft", "b.sft", "style.sft"])
        with (
            patch.dict(sys.modules, {"folder_paths": paths}),
            patch.object(ct, "_loaded_model_blocks", return_value=blocks),
            patch.object(ct, "_lora_block_count", return_value=own),
        ):
            return ct._use_places(
                prompt,
                "model",
                self.LORAS if loras is None else loras,
                self.PLACES if places is None else places,
            )

    def test_each_lora_is_on_its_side(self):
        prompt = graph()
        rest = self.place(prompt, [*self.LORAS, {"name": "style.sft"}])
        self.assertEqual(rest, [{"name": "style.sft"}])
        spec = json.loads(prompt["rf:placed"]["inputs"]["loras"])
        self.assertEqual(
            [(s["name"], s["strength"], s["left"], s["right"]) for s in spec],
            [("a.sft", 0.8, 0.0, 0.5), ("b.sft", 0.9, 0.5, 1.0)],
        )
        self.assertEqual(prompt["sample"]["inputs"]["model"], ["rf:placed", 0])
        self.assertEqual(prompt["rf:placed"]["inputs"]["model"], ["model", 0])
        self.assertEqual(prompt["text"]["inputs"]["clip"], ["rf:placed", 1])

    def test_a_model_with_more_blocks_moves_the_lora(self):
        prompt = graph()
        self.place(prompt, blocks=40, own=28)
        spec = json.loads(prompt["rf:placed"]["inputs"]["loras"])
        self.assertEqual(spec[0]["blocks"], [28, 40])

    def test_a_prompt_that_comes_from_another_node_works_too(self):
        prompt = graph()
        prompt["text"]["inputs"]["text"] = ["other", 0]
        self.assertEqual(self.place(prompt), [])

    def test_a_graph_without_a_text_encoder_keeps_the_loras_everywhere(self):
        prompt = graph()
        del prompt["text"]["inputs"]["clip"]
        self.assertEqual(self.place(prompt), self.LORAS)
        self.assertNotIn("rf:placed", prompt)

    def test_nothing_placed_changes_nothing(self):
        prompt = graph()
        self.assertEqual(self.place(prompt, places={}), self.LORAS)
        self.assertEqual(prompt, graph())


class MaskTests(unittest.TestCase):
    def setUp(self):
        self.state = placed_loras._State([(0, 0.5, 0.125), (0.5, 1, 0.125)])
        self.state.size = (104, 152)

    def test_the_parts_cover_the_picture_and_blend_in_the_middle(self):
        rows = self.state.masks(76, torch.zeros(1))
        self.assertTrue(torch.allclose(rows.sum(0), torch.ones(76)))
        self.assertEqual((rows[0, 0].item(), rows[0, -1].item()), (1, 0))
        self.assertTrue(0 < rows[0, 37] < 1)

    def test_every_shape_of_picture_tokens(self):
        for shape in ((1, 1, 52, 76, 8), (1, 52 * 76, 8), (1, 8, 52, 76)):
            with self.subTest(shape=shape):
                x = torch.zeros(shape)
                self.assertEqual((x + self.state.mask(0, x)).shape, x.shape)
        joint = self.state.mask(0, torch.zeros(1, 40 + 52 * 76, 8)).flatten()
        self.assertTrue((joint[:40] == 0.5).all())
        self.assertEqual((joint[40].item(), joint[-1].item()), (1, 0))
        self.assertTrue((self.state.mask(0, torch.zeros(1, 40, 8)) == 0.5).all())
        flat = self.state.mask(1, torch.zeros(1, 52 * 76, 8)).view(52, 76)
        self.assertTrue(torch.equal(flat[0], flat[-1]))

    def test_a_crop_sees_the_mask_of_its_own_place(self):
        with placed_loras.view(0.5, 1.0):
            rows = self.state.masks(8, torch.zeros(1))
        self.assertEqual(rows[1, -1].item(), 1)
        self.assertLess(rows[0, 1].item(), 0.1)
        self.assertIsNone(placed_loras._view)


class OwnTextTests(unittest.TestCase):
    def test_each_side_reads_its_own_text_and_the_negative_stays(self):
        state = placed_loras._State([(0, 0.5, 0.1), (0.5, 1, 0.1)])
        shared = torch.stack([torch.zeros(77, 4), torch.ones(77, 4)])
        kwargs = {"context": shared, "transformer_options": {"cond_or_uncond": [1, 0]}}
        self.assertEqual(state.own_context(0, kwargs), {})
        state.contexts = [torch.full((1, 154, 4), 5.0), torch.full((1, 77, 4), 6.0)]
        own = state.own_context(0, kwargs)["context"]
        self.assertEqual(own.shape, (2, 154, 4))
        self.assertEqual((own[0].max().item(), own[1].min().item()), (0, 5))
        self.assertEqual(state.own_context(1, kwargs)["context"].shape, (2, 77, 4))


class LightRefiningTests(unittest.TestCase):
    def test_the_limit_is_on_the_noise_not_on_the_number(self):
        models = SimpleNamespace(
            Anima=SimpleNamespace(sampling_settings={"shift": 3.0}),
            SDXL=SimpleNamespace(sampling_settings={}),
        )
        with patch.dict(
            sys.modules,
            {"comfy": SimpleNamespace(supported_models=models), "comfy.supported_models": models},
        ):
            self.assertAlmostEqual(ct.light_denoise("Anima", 0.35), 0.125)
            self.assertAlmostEqual(ct.light_denoise("Anima", 0.05), 0.05)
            self.assertAlmostEqual(ct.light_denoise("SDXL", 0.35), 0.3)
            self.assertAlmostEqual(ct.light_denoise(None, 0.2), 0.2)


if __name__ == "__main__":
    unittest.main()
