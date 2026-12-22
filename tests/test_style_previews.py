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

    def test_every_card_has_the_recipe_that_drew_it(self):
        cards = make_style_previews.cards()
        self.assertEqual(set(cards), self.styles)
        for style, made in cards.items():
            self.assertNotIn("-artist", made["prompt"], style)
            self.assertNotIn("{prompt}", made["prompt"], style)
            job = make_style_previews.request_of(made)
            self.assertEqual((job["styles"], job["random_seed"]), ([], False))
            if "crop" in made:
                left, top, right, bottom = made["crop"]
                self.assertTrue(0 <= left < right <= made["width"], style)
                self.assertTrue(0 <= top < bottom <= made["height"], style)

    def test_words_about_bodies_only_where_there_is_one(self):
        models = make_style_previews.MODELS
        nova, klein = models["N"], models["F"]
        self.assertIn("bad hands", make_style_previews.negative_for(nova, "1girl, hoodie"))
        self.assertNotIn("nsfw", make_style_previews.negative_for(nova, "a lake at dawn"))
        self.assertEqual(make_style_previews.negative_for(klein, "a woman"), "")


if __name__ == "__main__":
    unittest.main()
