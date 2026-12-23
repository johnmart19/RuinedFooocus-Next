"""Prompt variations change a word for one of its kind and keep the rest."""

import random
import unittest

from ruinedfooocus.features.prompting import evolve, similar_words


class SimilarWordTests(unittest.TestCase):
    def vary(self, prompt, strength=100, seed=1):
        return similar_words.vary(prompt, strength, rng=random.Random(seed))

    def test_a_word_becomes_another_of_its_kind(self):
        for seed in range(30):
            words = self.vary("a red fox in deep snow", seed=seed).split(" ")
            self.assertEqual((words[3], words[4]), ("in", "deep"))
            self.assertIn(words[1], similar_words._KIND["red"])
            self.assertIn(words[2], similar_words._KIND["fox"])
            self.assertEqual(words[0], "an" if words[1][0] in "aeio" else "a")

    def test_lettering_wildcards_and_prompt_syntax_stay(self):
        prompt = 'fox, "RED SNOW", __red__, <lora:red:1>, [cat:dog:0.5], {red|blue}'
        for seed in range(10):
            self.assertTrue(self.vary(prompt, seed=seed).endswith(prompt[3:]))

    def test_the_same_word_changes_the_same_way(self):
        first, second = self.vary("red hat, red coat").split(", ")
        self.assertEqual(first.split()[0], second.split()[0])

    def test_something_always_changes_and_strength_0_changes_nothing(self):
        for prompt in ("a fox", "RUINED"):
            self.assertNotEqual(self.vary(prompt, 1), prompt)
        self.assertEqual(self.vary("a fox", 0), "a fox")

    def test_candidates_are_all_different(self):
        found = evolve.prompt_variants("a red fox in snow", "Words", 30, 9)
        self.assertEqual(len(set(found)), 9)


if __name__ == "__main__":
    unittest.main()
