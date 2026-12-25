"""Wildcards, weights and batches read what a user would expect from the text."""

import locale
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ruinedfooocus.features.prompting import prompt_processing, wildcards
from ruinedfooocus.features.prompting.one_button.prompt_formats import NATURAL, finalize
from ruinedfooocus.features.prompting.prompt_batches import split_prompt_batch
from ruinedfooocus.features.prompting.prompt_weights import strip_weights


class WildcardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def fill(self, text):
        return prompt_processing.process_wildcards(text, self.folder)

    def test_a_file_in_the_system_s_own_encoding_is_read(self):
        (self.folder / "color.txt").write_bytes("красный".encode("cp1251"))
        with patch.object(locale, "getpreferredencoding", return_value="cp1251"):
            self.assertEqual(self.fill("a __color__ car"), "a красный car")

    def test_an_empty_choice_leaves_no_separator(self):
        (self.folder / "maybe.txt").write_text("\n", encoding="utf-8")
        for text, filled in (
            ("a, __maybe__, b", "a, b"),
            ("__maybe__, b", "b"),
            ("a, __maybe__", "a"),
            ("a __maybe__ car", "a car"),
            ("a, __maybe__\nb", "a\nb"),
            ("a, __maybe__, __maybe__, b", "a, b"),
        ):
            self.assertEqual(self.fill(text), filled)

    def test_the_negative_prompt_has_wildcards_too(self):
        (self.folder / "color.txt").write_text("red", encoding="utf-8")
        paths = {"path_wildcards": str(self.folder)}
        with patch.dict(prompt_processing.path_manager.paths, paths):
            result = prompt_processing.process_prompt([], "a __color__ cat", "__color__ dog", {})
        self.assertEqual(result, ("a red cat", "red dog"))
        self.assertTrue(wildcards.wildcard_files(self.folder)["color"].is_file())


class WeightTests(unittest.TestCase):
    def test_times_and_ratios_are_not_weights(self):
        for text in ("a clock (showing 10:30) on a wall", "a frame (16:9)", "(ratio 4:3)"):
            self.assertEqual(strip_weights(text), text)
        self.assertEqual(finalize("A clock (showing 10:30)", NATURAL), "A clock showing 10:30")

    def test_weights_are_removed(self):
        self.assertEqual(
            strip_weights("((red:1.2) cat:1.3), (1920:1.1), (a:2)"), "red cat, 1920, a"
        )
        self.assertEqual(finalize("(old (red) cat:1.3)", NATURAL), "Old red cat")


class BatchTests(unittest.TestCase):
    def test_inch_marks_do_not_join_prompts(self):
        self.assertEqual(
            split_prompt_batch('a 6" ruler\n---\na 5" nail'), ['a 6" ruler', 'a 5" nail']
        )

    def test_quoted_text_keeps_a_separator(self):
        text = 'a sign "one\n---\n24"'
        self.assertEqual(split_prompt_batch(text), [text])


if __name__ == "__main__":
    unittest.main()
