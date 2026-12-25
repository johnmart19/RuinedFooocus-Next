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
