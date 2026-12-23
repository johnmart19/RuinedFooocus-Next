"""A video that names no size takes the shape of its start picture."""

import unittest
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.server.routes import generation


class VideoShapeTests(unittest.TestCase):
    def shape(self, size):
        with patch.object(generation, "_load_pil", return_value=Image.new("RGB", size)):
            return generation._shape_of("a.png", 1280, 704)

    def test_the_shape_follows_the_picture_with_as_many_pixels(self):
        self.assertEqual(self.shape((1024, 1024)), (960, 960))
        self.assertEqual(self.shape((1920, 1080)), (1280, 704))
        width, height = self.shape((1080, 1920))
        self.assertLess(width, height)
        self.assertAlmostEqual(width * height, 1280 * 704, delta=1280 * 704 * 0.06)

    def test_without_a_picture_the_models_own_size_stays(self):
        self.assertEqual(generation._shape_of(None, 1280, 704), (1280, 704))


if __name__ == "__main__":
    unittest.main()
