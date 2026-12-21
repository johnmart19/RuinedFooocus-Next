"""Chat's Review: a verdict, a mismatch's improved prompt, and several images."""

import sys
import unittest
from contextlib import ExitStack
from types import ModuleType

from tests.test_comfy_template_route import stand_in_module


def review_verdict():
    name = "ruinedfooocus.features.chat.llama_pipeline"
    if name in sys.modules:
        return sys.modules[name].review_verdict
    comfy = ModuleType("comfy")
    comfy.model_management = ModuleType("comfy.model_management")
    with ExitStack() as stack:
        for module_name, module in (
            ("ruinedfooocus.app.async_worker", ModuleType("async_worker")),
            ("comfy", comfy),
            ("comfy.model_management", comfy.model_management),
        ):
            stack.enter_context(stand_in_module(module_name, module))
        from ruinedfooocus.features.chat import llama_pipeline
    sys.modules.pop(name, None)  # Imported against stand-ins: not kept for others.
    return llama_pipeline.review_verdict


class ReviewVerdictTests(unittest.TestCase):
    def test_a_match_starts_no_new_round(self):
        text, improved = review_verdict()("MATCH\nThe fox is red and the light golden.")
        self.assertIsNone(improved)
        self.assertIn("matches the request", text)

    def test_a_fix_carries_the_improved_prompt(self):
        reply = (
            "<think>looking</think>FIX: photorealistic red fox in white snow, golden hour, "
            "Canon EOS R5\nThe fox looks like a cartoon."
        )
        text, improved = review_verdict()(reply)
        self.assertEqual(
            improved, "photorealistic red fox in white snow, golden hour, Canon EOS R5"
        )
        self.assertIn("looks like a cartoon", text)
        self.assertIn("Improved prompt", text)

    def test_a_reply_in_another_form_is_shown_as_it_is(self):
        text, improved = review_verdict()("It mostly works but the snow is grey.")
        self.assertIsNone(improved)
        self.assertIn("snow is grey", text)
        self.assertEqual(review_verdict()("FIX:"), ("\n\nFIX:", None))  # No prompt: no round.


if __name__ == "__main__":
    unittest.main()


class ImageCountTests(unittest.TestCase):
    def test_count_is_bounded_and_defaults_to_one(self):
        from types import SimpleNamespace

        from ruinedfooocus.features.chat.image_tool_requests import (
            MAX_IMAGE_COUNT,
            image_tool_count,
        )

        def request(arguments):
            return SimpleNamespace(arguments=arguments)

        self.assertEqual(image_tool_count(request({"prompt": "fox"})), 1)
        self.assertEqual(image_tool_count(request({"prompt": "fox", "count": "3"})), 3)
        self.assertEqual(image_tool_count(request({"count": "99"})), MAX_IMAGE_COUNT)
        self.assertEqual(image_tool_count(request({"count": "many"})), 1)
