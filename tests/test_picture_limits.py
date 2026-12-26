"""No picture is saved above the size RF itself can open, and none is bent for it."""

import unittest

import torch

from ruinedfooocus.core import picture_limits
from unittest.mock import patch


class PictureLimitTests(unittest.TestCase):
    def test_sizes_are_fitted_in_the_same_proportions(self):
        self.assertEqual(picture_limits.fitted(8192, 8192), (8192, 8192))
        width, height = picture_limits.fitted(15360, 8640)
        self.assertLessEqual(width * height, picture_limits.MAX_PIXELS)
        self.assertGreater(width * height, 0.999 * picture_limits.MAX_PIXELS)
        self.assertAlmostEqual(width / height, 16 / 9, places=3)
        self.assertEqual(picture_limits.fitted(65536, 100), (32768, 50))

    def test_only_pictures_above_the_limit_are_changed(self):
        with patch.object(picture_limits, "MAX_PIXELS", 40 * 20):
            small = torch.rand(1, 20, 40, 3)
            self.assertIs(picture_limits.limited(small), small)
            large = torch.zeros(2, 80, 160, 4)
            large[:, :, 80:] = 1.0
            fitted = picture_limits.limited(large)
        self.assertEqual(tuple(fitted.shape), (2, 20, 40, 4))
        self.assertAlmostEqual(float(fitted[0, 10, 5, 0]), 0.0, places=3)
        self.assertAlmostEqual(float(fitted[1, 10, 35, 3]), 1.0, places=3)


if __name__ == "__main__":
    unittest.main()
