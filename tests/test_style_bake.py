"""Styles written into the prompt (Images, Styles, the button that puts them in the text)."""

import unittest

from ruinedfooocus.server.routes.prompting import bake_styles
from ruinedfooocus.server.schemas import StyleTextRequest


class StyleBakeTests(unittest.TestCase):
    def bake(self, *styles):
        return bake_styles(StyleTextRequest(prompt="a cat", negative_prompt="", styles=styles))

    def test_lora_keywords_do_not_stop_the_other_styles(self):
        self.assertEqual(self.bake("LoRA keywords")["prompt"], "a cat")
        alone, both = (
            self.bake("Style: sai-3d-model"),
            self.bake("LoRA keywords", "Style: sai-3d-model"),
        )
        self.assertIn("a cat", alone["prompt"])
        self.assertNotEqual(alone["prompt"], "a cat")
        self.assertEqual(both["prompt"], alone["prompt"])


if __name__ == "__main__":
    unittest.main()
