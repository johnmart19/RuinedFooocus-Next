"""Word variations change content words and leave the words that join them."""

import random
import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting import evolve


class WordVariationTests(unittest.TestCase):
    def _vary(self, prompt):
        vocabulary = {"a", "red", "fox", "in", "snowy", "forest", "the"}
        with patch.object(evolve, "wildcard_word_index", return_value=(["NEW"], vocabulary)):
            return evolve.randomize_words(prompt, 100, rng=random.Random(1))

    def test_function_words_stay(self):
        self.assertEqual(self._vary("a red fox in the snowy forest"), "a NEW NEW in the NEW NEW")

    def test_prompt_syntax_words_stay(self):
        self.assertEqual(self._vary("fox AND forest"), "NEW AND NEW")


if __name__ == "__main__":
    unittest.main()
