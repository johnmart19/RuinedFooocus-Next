"""One Button repairs its own grammar and leaves words and the typed subject alone."""

import contextlib
import io
import random
import re
import unittest

from ruinedfooocus.features.prompting.one_button.build_dynamic_prompt import cleanup
from ruinedfooocus.features.prompting.one_button.one_button_presets import OneButtonPresets
from ruinedfooocus.features.prompting.one_button.prompt_formats import ANIMA, NATURAL, finalize
from ruinedfooocus.features.prompting.one_button.random_prompt import random_prompt


class WordingTests(unittest.TestCase):
    def test_words_that_only_contain_a_repaired_word_stay(self):
        for text in (
            "a haunted mansion on the white cliffs of Dover",
            "two chefs under the roofs of Paris",
            "a hero with a herd of sheep near a historic castle",
            "a unicorn in a uniform, a one-eyed cat, a European city",
            "Mansion at night, stone reliefs, floral motifs",
            "sea 2 miles away, a 3D render",
            "humans and Germans, the 24 hours of Le Mans",
        ):
            self.assertEqual(cleanup(text, False), text)

    def test_the_grammar_of_the_generator_is_repaired(self):
        for text, repaired in (
            ("photo of a old ship", "photo of an old ship"),
            ("landscape of a Evernight forest", "landscape of an Evernight forest"),
            ("a hour, a 8k photo", "an hour, an 8k photo"),
            ("a 2 wolfs, 3 elfs, 5 mans", "2 wolves, 3 elves, 5 men"),
            ("(womans:1.1), princesss", "(women:1.1), princess"),
            ("a his hat, they is here", "his hat, they are here"),
            ("photo of a The Hulk", "photo of The Hulk"),
        ):
            self.assertEqual(cleanup(text, False), repaired)

    def test_a_typed_subject_is_not_repaired(self):
        typed = "5 Mans [x|y],  a old Ship"
        self.assertEqual(
            cleanup(f"photo of a {typed}, a old hat", False, 5, [typed]),
            f"photo of a {typed}, an old hat",
        )
        self.assertEqual(
            finalize(f"a Old Oak, 1girl, {typed}", ANIMA, [typed]),
            f"masterpiece, best quality, an old oak, 1girl, {typed}",
        )
        self.assertEqual(finalize("(a (b):1.2), 8k", NATURAL, ["a (b)"]), "a (b)")

    def test_every_preset_keeps_the_typed_subject(self):
        subjects = ("Mansion on a cliff (1920) at 10:30", "a hero, two chefs", "Old Unicorn")
        formats = ("SDXL", "Anime Model", ANIMA, NATURAL)
        for index, preset in enumerate(OneButtonPresets().opb_presets):
            subject = subjects[index % len(subjects)]
            random.seed(index)
            options = {
                "preset": preset,
                "subject": subject,
                "model_type": formats[index % len(formats)],
                "prompt_enhance": "none",
            }
            with contextlib.redirect_stdout(io.StringIO()):
                text = random_prompt(options)
            with self.subTest(preset=preset):
                self.assertIn(subject, text)
                self.assertIsNone(re.search(r"[oz]q\d+qz|,\s*,", text), text)


if __name__ == "__main__":
    unittest.main()
