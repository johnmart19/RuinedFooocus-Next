"""A rewrite keeps the user's syntax and drops what no RF model reads."""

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

    def test_a_clean_rewrite_is_unchanged(self):
        proposed = ORIGINAL + ", soft rim lighting, crisp fur texture"
        self.assertEqual(safe_rewrite(ORIGINAL, proposed), proposed)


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

    def test_the_prompt_echoed_back_means_no_model_ran(self):
        with self.assertRaises(ValueError) as caught:
            self._rewrite(ORIGINAL)
        self.assertIn("download a model", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
