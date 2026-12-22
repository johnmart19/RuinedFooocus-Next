"""Turbo runs: RF sees that Turbo is on, and the negative prompt counts."""

import unittest
from unittest import mock

from ruinedfooocus.features.generation import comfy_templates


def graph(turbo, negative="bad hands, text"):
    return {
        "1": {"class_type": "UNETLoader", "inputs": {}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": negative}},
        "3": {"class_type": "PrimitiveBoolean", "inputs": {"value": turbo}},
        "4": {"class_type": "PrimitiveFloat", "inputs": {"value": 4}},
        "5": {"class_type": "PrimitiveFloat", "inputs": {"value": 1}},
        "6": {
            "class_type": "ComfySwitchNode",
            "inputs": {"switch": ["3", 0], "on_false": ["4", 0], "on_true": ["5", 0]},
        },
        "7": {
            "class_type": "KSampler",
            "inputs": {"model": ["1", 0], "negative": ["2", 0], "cfg": ["6", 0], "steps": 8},
        },
    }


class TurboNegativeTests(unittest.TestCase):
    def run_steps(self, prompt):
        comfy_templates._settle_sampling(prompt)
        comfy_templates._use_early_negative(prompt)
        return prompt["7"]["inputs"], prompt

    def test_the_switch_decides_the_cfg(self):
        self.assertEqual(self.run_steps(graph(False))[0]["cfg"], 4)
        self.assertEqual(self.run_steps(graph(True))[0]["cfg"], 1)

    def test_turbo_follows_the_negative_prompt_in_its_first_steps(self):
        sampler, prompt = self.run_steps(graph(True))
        override = prompt[sampler["model"][0]]
        self.assertEqual(override["class_type"], "CFGOverride")
        self.assertEqual(override["inputs"]["model"], ["1", 0])
        self.assertLess(override["inputs"]["end_percent"], 0.5)

    def test_nothing_is_added_without_need(self):
        for prompt in (graph(False), graph(True, " ")):
            self.assertEqual(self.run_steps(prompt)[0]["model"], ["1", 0])

    def test_the_workflows_own_choices_say_whether_turbo_is_on(self):
        option = {"name": "value", "label": "Turbo mode", "kind": "BOOLEAN", "default": False}
        with mock.patch.object(comfy_templates, "options", return_value=[option]):
            self.assertTrue(comfy_templates.few_step_mode("a", {"value": True}))
            self.assertFalse(comfy_templates.few_step_mode("a", {"value": False}))
            self.assertFalse(comfy_templates.few_step_mode("a", {}))


if __name__ == "__main__":
    unittest.main()
