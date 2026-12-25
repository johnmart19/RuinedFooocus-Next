"""Text on a picture is written in a font that has its letters, never as empty boxes."""

import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageFont

from ruinedfooocus.features.image_processing import still_image_utilities as tools
from ruinedfooocus.features.image_processing import text_fonts


def written(text, picture=None):
    data = {
        "controlnet": {"type": "image-color"},
        "input_image": picture or Image.new("RGB", (240, 80), (40, 80, 120)),
        "color_operation": "text-overlay",
        "color_text": text,
        "color_text_font_size": 30.0,
    }
    data, _ = tools.capture_assets(data, None)
    return np.asarray(tools.process(None, data, None, lambda: None)[0])


class TextFontTests(unittest.TestCase):
    def setUp(self):
        text_fonts.font_for.cache_clear()
        self.addCleanup(text_fonts.font_for.cache_clear)

    def test_english_keeps_the_bundled_font(self):
        self.assertIsNone(text_fonts.font_for("Hello, World! 100%"))
        with patch.object(text_fonts, "TextFonts", return_value=ImageFont):
            before = written("Hello, World!")
        np.testing.assert_array_equal(written("Hello, World!"), before)

    @unittest.skipUnless(text_fonts._installed(), "no known font is installed")
    def test_other_scripts_are_not_drawn_as_boxes(self):
        for text in ("Привет", "Їжак", "żółć é ü ß", "Ωμέγα"):
            with self.subTest(text=text):
                name = text_fonts.font_for(text)
                self.assertIsNotNone(name)
                font = text_fonts._font(name, 24)
                self.assertEqual(text_fonts._missing(font, [c for c in text if c != " "]), [])
                self.assertGreater(np.ptp(written(text)[..., 0]), 100)

    def test_without_a_font_the_characters_are_named(self):
        with (
            patch.object(text_fonts, "_installed", return_value=()),
            patch.object(text_fonts, "_from_fontconfig", return_value=()),
            self.assertRaisesRegex(ValueError, "П р и"),
        ):
            written("Hi При")

    def test_right_to_left_text_needs_shaping(self):
        with patch("PIL.features.check", return_value=False), self.assertRaises(ValueError):
            text_fonts.font_for("שלום")


if __name__ == "__main__":
    unittest.main()
