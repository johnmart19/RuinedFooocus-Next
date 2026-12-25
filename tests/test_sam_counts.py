"""How many objects a text category asks SAM for."""

import unittest

from PIL import Image

from ruinedfooocus.features.image_processing import sam_prompts


def asked(text, size=(1000, 1000), **values):
    data = {"segment_text": text, "segment_max_instances": 64, **values}
    return sam_prompts.capture(data, Image.new("RGB", size))["_sam_text"]


class SamCountTests(unittest.TestCase):
    def test_a_category_without_a_count_finds_all(self):
        self.assertEqual(asked("person"), "person:64")
        self.assertEqual(asked("person, dog"), "person:32, dog:32")

    def test_a_count_still_limits(self):
        self.assertEqual(asked("person:5"), "person:5")
        self.assertEqual(asked("person:2, dog"), "person:2, dog:62")

    def test_a_large_picture_asks_for_what_fits(self):
        self.assertEqual(asked("person", (4000, 4000)), "person:4")


if __name__ == "__main__":
    unittest.main()
