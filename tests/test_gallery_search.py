"""The Gallery finds a prompt in any script, by any of its words."""

import json
import unittest

from ruinedfooocus.features.gallery.index_store import matches


def words(text):
    return "\n".join(text.casefold().split())


class GallerySearchTests(unittest.TestCase):
    def setUp(self):
        inner = {"Prompt": 'Кіт на вікні, "вечір" 100%', "seed": 4242, "model": "anima_base"}
        # As the index keeps it: JSON inside JSON, other scripts as \uXXXX codes.
        self.raw = json.dumps({"parameters": json.dumps(inner), "width": 832})

    def found(self, text, path="2026-12-24/cat.png"):
        return matches(self.raw, path, words(text))

    def test_other_scripts_are_found_without_regard_to_case(self):
        for text in ("Кіт", "КІТ", "вікні кіт", '"вечір"', "100%", "4242", "anima cat.png"):
            with self.subTest(text):
                self.assertTrue(self.found(text))

    def test_every_word_must_be_there_and_signs_are_not_wildcards(self):
        for text in ("Кіт море", "animaXbase", "anima%base", "42_2"):
            with self.subTest(text):
                self.assertFalse(self.found(text))

    def test_field_names_do_not_find_every_picture(self):
        self.assertFalse(self.found("Prompt"))
        self.assertFalse(self.found("parameters"))

    def test_a_file_without_settings_is_found_by_its_name(self):
        self.assertTrue(matches(None, "x/Море.png", words("море")))
        self.assertTrue(matches("not json", "x.png", words("json")))


if __name__ == "__main__":
    unittest.main()
