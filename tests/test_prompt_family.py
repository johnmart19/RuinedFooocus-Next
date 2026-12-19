"""Prompt enhancement writes in the format the selected model reads."""

import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting import prompt_enhancement, prompt_processing
from ruinedfooocus.features.prompting.one_button import prompt_formats as formats


class PromptFamilyTests(unittest.TestCase):
    def test_tag_models_get_tags_and_others_a_sentence(self):
        for model_type in ("SDXL", "Anime Model", "Anima"):
            self.assertIn("tags", prompt_enhancement.image_prompt_instruction(model_type))
        self.assertIn("sentence", prompt_enhancement.image_prompt_instruction("Stable Cascade"))

    def test_models_outside_checkpoints_are_known_by_their_comfyui_class(self):
        from ruinedfooocus.features.generation import comfy_templates

        for native, expected in (
            ("Anima", formats.ANIMA),
            ("Krea2", formats.NATURAL),
            ("QwenImage", formats.NATURAL),
            ("SDXL", formats.TAGS),
        ):
            with (
                self.subTest(native=native),
                patch("ruinedfooocus.app.state.models", None, create=True),
                patch.object(comfy_templates, "native_class", return_value=native),
            ):
                self.assertEqual(formats.format_for(formats.AUTO, "model.safetensors"), expected)

    def test_a_style_enhancement_uses_the_models_format(self):
        seen = []

        def enhance(text, model_type="", preset_focus="", *, check_cancelled=None):
            seen.append(model_type)
            return text + ", soft light"

        def apply_style(styles, prompt, negative, keywords, *, enhancer, provenance):
            return enhancer(prompt), negative

        with (
            patch.object(prompt_enhancement, "enhance_prompt", side_effect=enhance),
            patch.object(prompt_processing, "apply_style", side_effect=apply_style),
            patch.object(prompt_processing, "load_styles", return_value={}),
            patch.object(formats, "checkpoint_family", return_value="Anima"),
        ):
            positive, _ = prompt_processing.process_prompt(
                [], "a fox", "", {"base_model_name": "anima.safetensors"}
            )
        self.assertEqual(seen, [formats.ANIMA])
        self.assertEqual(positive, "a fox, soft light")


if __name__ == "__main__":
    unittest.main()
