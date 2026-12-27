"""A rewrite keeps the user's syntax and drops what no RF model reads."""

from pathlib import Path
import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting import prompt_rewrite
from ruinedfooocus.features.prompting.prompt_rewrite import safe_rewrite

ORIGINAL = "a red fox in a snowy forest"


class SafeRewriteTests(unittest.TestCase):
    def test_invented_midjourney_flags_are_removed(self):
        proposed = ORIGINAL + ", soft rim light --ar 16:9 --v 5, :, , ."
        self.assertEqual(safe_rewrite(ORIGINAL, proposed), ORIGINAL + ", soft rim light")

    def test_flags_the_user_wrote_stay(self):
        self.assertEqual(
            safe_rewrite("cat --no dog", "cat --no dog, soft light"), "cat --no dog, soft light"
        )

    def test_quoted_text_survives_a_model_that_changes_or_drops_it(self):
        sign = 'a cat holds a sign that says "OPEN"'
        for reply, kept in (
            ('a grumpy cat with a sign reading "Open"', 'a grumpy cat with a sign reading "OPEN"'),
            ("a grumpy cat with a sign", 'a grumpy cat with a sign, "OPEN"'),
            ('a cat, "OPEN" in neon', 'a cat, "OPEN" in neon'),
        ):
            self.assertEqual(safe_rewrite(sign, reply), kept)
        with self.assertRaises(ValueError):
            safe_rewrite(sign, "  ")

    def test_filled_placeholders_do_not_come_back(self):
        prompt = "a __animal__ on a __object__ <lora:neon:0.6>"
        filled = "a capybara on a piano"
        self.assertEqual(safe_rewrite(prompt, filled, fill=True), filled + " <lora:neon:0.6>")
        self.assertIn("__animal__", safe_rewrite(prompt, filled))
        for reply in ('a sign "HELLO"', 'a "HELLO" sign'):
            self.assertEqual(safe_rewrite('a sign "__word__"', reply, fill=True), reply)

    def test_presets_do_not_forbid_the_quotes_they_have_to_keep(self):
        from ruinedfooocus.features.prompting.presets import rewrite_presets

        names = {Path(path).stem for _, path in rewrite_presets()}
        self.assertIn(prompt_rewrite.FILLS_PLACEHOLDERS, names)
        for _, path in rewrite_presets():
            self.assertNotRegex(
                Path(path).read_text(encoding="utf-8"), r"No preamble[^\n]*\bquotes"
            )

    def test_a_clean_rewrite_is_unchanged(self):
        proposed = ORIGINAL + ", soft rim lighting, crisp fur texture"
        self.assertEqual(safe_rewrite(ORIGINAL, proposed), proposed)


class EditToolTests(unittest.TestCase):
    """The tool's own text and what it accepts agree, with a painted mask and without."""

    def _tool(self, mask):
        import json

        from ruinedfooocus.features.chat import image_tool_requests as tools

        context = tools.ImageToolContext(
            owner=("test",),
            intent="run",
            settings={},
            session_id="session-12345678",
            source_id="source-12345678",
            mask_id=mask,
            revision=1,
            edit_operations=("edit", "inpaint"),
        )
        ready = {"available": True, "binding": "x"}

        def check(**extra):
            arguments = dict(prompt="red sky", source_id="source-12345678", operation="edit")
            call = {"name": "edit_image", "arguments": json.dumps(arguments | extra)}
            return tools.validate_image_tool_call(
                {"id": "call-12345678", "type": "function", "function": call}, context, ready
            )

        schemas = tools.image_tool_schemas(context, ready)
        about = next(t["function"] for t in schemas if t["function"]["name"] == "edit_image")
        return about["description"], check, tools.ImageToolValidationError

    def test_no_mask_is_accepted_where_there_is_none(self):
        with (
            patch("ruinedfooocus.features.chat.image_tool_requests.edit_models", return_value=[]),
            patch(
                "ruinedfooocus.features.chat.image_tool_requests.generation_models",
                return_value=[],
            ),
        ):
            about, check, refused = self._tool(None)
            self.assertNotIn("mask_id", about)
            for extra in ({}, {"mask_id": None}, {"mask_id": "null"}):
                self.assertNotIn("mask_id", check(**extra).arguments)
            with self.assertRaises(refused):
                check(mask_id="mask-of-another")
            about, check, _ = self._tool("mask-12345678")
            self.assertIn("mask_id", about)
            check(mask_id=None)


class RewriteMessageTests(unittest.TestCase):
    def _rewrite(self, reply):
        with (
            patch.object(prompt_rewrite, "preset_path", return_value="preset.txt"),
            patch("ruinedfooocus.features.prompting.local_model.run_prompt", return_value=reply),
        ):
            return prompt_rewrite.rewrite(ORIGINAL, "Preset")

    def test_a_reply_with_nothing_usable_does_not_blame_the_model_choice(self):
        with self.assertRaises(ValueError) as caught:
            self._rewrite(ORIGINAL + ", --ar 16:9")
        self.assertIn("nothing usable", str(caught.exception))

    def test_the_prompt_echoed_back_names_another_model(self):
        with self.assertRaises(ValueError) as caught:
            self._rewrite(ORIGINAL)
        self.assertIn("another model", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
