"""What the user chose reaches the model: LoRA strengths, speed LoRAs, components."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.generation import comfy_templates as ct
from ruinedfooocus.server.schemas import GenerationJobRequest

TURBO = "anima-turbo-lora-v0.2.safetensors"
SWITCH = [{"name": "value", "label": "Turbo mode", "kind": "BOOLEAN", "default": False}]


class SpeedLoraTests(unittest.TestCase):
    def chosen(self, loras, **data):
        with (
            patch.object(ct, "speed_lora", return_value=TURBO),
            patch.object(ct, "options", return_value=SWITCH),
        ):
            ct.turbo_by_lora("own", loras, data)
        return (data.get(ct.OPTIONS_KEY) or {}).get("own")

    def test_a_speed_lora_chosen_by_hand_brings_its_steps_and_cfg(self):
        lora = {"name": "speed/" + TURBO, "weight": 0.7}
        self.assertEqual(self.chosen([lora], cfg=4.0), {"value": True})
        self.assertEqual(self.chosen([lora]), {"value": True})

    def test_other_loras_and_a_low_cfg_of_the_users_change_nothing(self):
        self.assertIsNone(self.chosen([{"name": "a.safetensors"}]))
        self.assertIsNone(self.chosen([{"name": TURBO}], cfg=1.0))

    def test_its_strength_counts_and_it_is_loaded_once(self):
        prompt = {
            "1": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": TURBO, "strength_model": 1.0},
            }
        }
        other = {"name": "a.safetensors", "weight": 1.0}
        self.assertEqual(
            ct._without_loaded(prompt, [{"name": TURBO, "weight": 0.7}, other]), [other]
        )
        self.assertEqual(prompt["1"]["inputs"]["strength_model"], 0.7)


class UnfittingLoraTests(unittest.TestCase):
    def test_a_lora_of_another_family_is_told(self):
        from types import SimpleNamespace

        from ruinedfooocus.features.models import lora_compat

        told = []
        worker = SimpleNamespace(add_result=lambda *event: told.append(event))
        with (
            patch.dict(
                "sys.modules",
                {
                    "folder_paths": SimpleNamespace(get_full_path=lambda _kind, name: "x/" + name),
                    "ruinedfooocus.app.async_worker": worker,
                },
            ),
            patch("ruinedfooocus.app.async_worker", worker, create=True),
            patch.object(
                lora_compat,
                "fit",
                side_effect=lambda _model, path: lora_compat.NO if "sdxl" in path else "fits",
            ),
        ):
            loras = [{"name": "sdxl.safetensors"}, {"name": "own.safetensors"}]
            ct.tell_unfitting_loras("m", loras, {"task_id": 3})
        self.assertEqual([event[:2] for event in told], [(3, "notice")])
        self.assertTrue(told[0][2].endswith(" sdxl"))


class ExampleNegativeTests(unittest.TestCase):
    SDXL = "color, colored, lowres, blurry, bad anatomy, watermark, text, logo, signature"

    def test_an_examples_negative_does_not_work_against_the_prompt(self):
        kept = ct.example_negative(self.SDXL, "red beret, yellow raincoat")
        self.assertEqual(kept, "lowres, blurry, bad anatomy, watermark, text, logo, signature")
        kept = ct.example_negative(self.SDXL, 'a sign with "OPEN"')
        self.assertEqual(kept, "lowres, blurry, bad anatomy, watermark")
        # What the prompt names goes too; longer items and sentences stay.
        self.assertEqual(ct.example_negative("sepia, blurry", "an old sepia photo"), "blurry")
        for whole in ("worst quality, low quality", "This sketch is flawed.", "", None):
            self.assertEqual(ct.example_negative(whole, "low quality camera"), whole)


class RequestTests(unittest.TestCase):
    def test_weight_is_the_strength_of_a_lora(self):
        job = GenerationJobRequest(
            loras=[{"name": "a", "weight": 0.4}, {"name": "b", "strength": 0.6}, {"name": "c"}]
        )
        self.assertEqual([lora.strength for lora in job.loras], [0.4, 0.6, 1.0])

    def test_a_missing_component_is_told_with_its_reason(self):
        from ruinedfooocus.features.generation.image_preparation import MissingComponent

        # The server answers a ValueError with its text and anything else with "error 500".
        self.assertIsInstance(MissingComponent("x is missing"), ValueError)
        self.assertEqual(str(MissingComponent("x is missing")), "x is missing")


if __name__ == "__main__":
    unittest.main()
