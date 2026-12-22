"""Every bundled style has a card picture, and a subject to make it again from."""

import unittest

from PIL import Image

from ruinedfooocus.core.paths import asset_path
from ruinedfooocus.features.prompting.style_catalog import load_catalog, style_preview_slug
from tools import make_style_previews


class StylePreviewTests(unittest.TestCase):
    def setUp(self):
        self.styles = set(load_catalog(user_file="no-user-styles.csv"))

    def test_every_style_has_a_subject(self):
        subjects = {style for style, _model, _subject in make_style_previews.subjects()}
        self.assertEqual(subjects, self.styles)

    def test_every_style_has_a_picture_in_the_cards_shape(self):
        for style in self.styles:
            path = f"{asset_path('style_previews')}/{style_preview_slug(style)}.webp"
            with Image.open(path) as image:
                self.assertEqual(image.size, make_style_previews.CARD, style)


if __name__ == "__main__":
    unittest.main()
