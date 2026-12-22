"""[from:to:0.5] changes words between steps, on any workflow with a text encoder."""

import unittest

from ruinedfooocus.features.generation import comfy_templates
from ruinedfooocus.features.prompting.prompt_schedule import scheduled, segments


class PromptScheduleTests(unittest.TestCase):
    def test_the_three_forms(self):
        self.assertEqual(segments("a [cat:dog:0.5]", 20), [(0, 0.5, "a cat"), (0.5, 1, "a dog")])
        self.assertEqual(segments("a cat[, snow:0.25]", 20)[0], (0, 0.25, "a cat"))
        self.assertEqual(segments("a cat, [fog::5]", 20)[1], (0.25, 1, "a cat"))

    def test_two_schedules_share_the_steps(self):
        parts = segments("[a:b:0.3] [c:d:0.6]", 10)
        self.assertEqual([p[2] for p in parts], ["a c", "b c", "b d"])

    def test_ordinary_brackets_and_structured_prompts_stay(self):
        for text in ("a [cat]", "[a, b]", "time 10:30", '{"box": [1:2:0.5]}', "(cat:1.2)"):
            self.assertFalse(scheduled(text), text)

    def test_each_part_gets_its_own_steps_through_a_text_node(self):
        prompt = {
            "1": {"class_type": "PrimitiveStringMultiline", "inputs": {"value": "[cat:dog:4]"}},
            "2": {"class_type": "CLIPTextEncode", "inputs": {"text": ["1", 0], "clip": ["9", 0]}},
            "3": {
                "class_type": "KSampler",
                "inputs": {"positive": ["2", 0], "negative": ["4", 0], "steps": 8},
            },
            "4": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad", "clip": ["9", 0]}},
        }
        comfy_templates._use_prompt_schedule(prompt)
        sampler = prompt["3"]["inputs"]
        self.assertEqual(sampler["negative"], ["4", 0])
        combined = prompt[sampler["positive"][0]]
        self.assertEqual(combined["class_type"], "ConditioningCombine")
        ranges = [prompt[combined["inputs"][f"conditioning_{n}"][0]]["inputs"] for n in (1, 2)]
        self.assertEqual([(r["start"], r["end"]) for r in ranges], [(0, 0.5), (0.5, 1)])
        words = []
        for item in ranges:
            text = prompt[item["conditioning"][0]]["inputs"]["text"]
            words.append(prompt[text[0]]["inputs"]["value"])
        self.assertEqual(words, ["cat", "dog"])


if __name__ == "__main__":
    unittest.main()
