"""Chat and agents are told how to write a prompt for the selected image model."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting.one_button import prompt_formats


class WritingRuleTests(unittest.TestCase):
    def test_every_format_has_a_rule(self):
        for _, value in prompt_formats.FORMAT_CHOICES:
            if value != prompt_formats.AUTO:
                self.assertIn(value, prompt_formats.WRITING_RULES)

    def test_the_rule_follows_the_family(self):
        cases = {
            "Anima": "danbooru tags plus a short plain description",
            "Illustrious": "danbooru tags starting with",
            "SDXL 1.0": "descriptive keywords",
            "Flux.1 D": "plain descriptive sentences",
        }
        for family, expected in cases.items():
            with patch.object(prompt_formats, "checkpoint_family", return_value=family):
                rule = prompt_formats.writing_rule("model.safetensors")
            self.assertIn(f"The image model is {family}", rule)
            self.assertIn(expected, rule)

    def test_no_family_gives_no_rule(self):
        with patch.object(prompt_formats, "checkpoint_family", return_value=None):
            self.assertEqual(prompt_formats.writing_rule("x.safetensors"), "")


if __name__ == "__main__":
    unittest.main()
