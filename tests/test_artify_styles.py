"""An Artify style names itself and leaves no placeholder in the prompt."""

import contextlib
import io
import re
import unittest

from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import artify_prompt
from ruinedfooocus.features.prompting.style_catalog import load_catalog


class ArtifyStyleTests(unittest.TestCase):
    def prompts(self, style, count=12):
        with contextlib.redirect_stdout(io.StringIO()):
            return [artify_prompt(prompt="a fox", artists=style, seed=n) for n in range(count)]

    def test_no_bundled_style_leaves_a_placeholder(self):
        styles = [s for s in load_catalog(user_file="no-user-styles.csv") if s[:7] == "Artify:"]
        self.assertGreater(len(styles), 50)
        for style in styles:
            for text in self.prompts(style.removeprefix("Artify: ")):
                self.assertIn("a fox", text)
                self.assertIsNone(re.search(r"-artist\w*-|art by ,", text), (style, text))

    def test_the_prompt_names_the_chosen_style(self):
        for text in self.prompts("watercolor"):
            self.assertTrue(text.startswith("watercolor art by "), text)
        self.assertEqual(self.prompts("line drawing", 1), ["line drawing, a fox"])


if __name__ == "__main__":
    unittest.main()
