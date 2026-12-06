"""One owner decides which image tools bypass the generation checkpoint."""

import unittest

from ruinedfooocus.features.image_processing import still_image_utilities, utility_kinds


class UtilityKindTests(unittest.TestCase):
    def test_native_utilities_are_vision_kinds_and_still_image_utilities(self):
        for kind in (*utility_kinds.NATIVE_VISION_KINDS, *still_image_utilities.KINDS):
            with self.subTest(kind=kind):
                self.assertTrue(utility_kinds.is_native_utility(kind))
                self.assertTrue(utility_kinds.is_native_utility(kind.upper()))
                self.assertTrue(utility_kinds.skips_generation(kind))

    def test_pixel_tools_skip_generation_without_being_native_utilities(self):
        for kind in utility_kinds.PIXEL_KINDS:
            with self.subTest(kind=kind):
                self.assertFalse(utility_kinds.is_native_utility(kind))
                self.assertTrue(utility_kinds.skips_generation(kind))

    def test_generation_controls_and_missing_kinds_still_generate(self):
        for kind in ("img2img", "canny", "qwen-union", "latent-compose", "", None):
            with self.subTest(kind=kind):
                self.assertFalse(utility_kinds.is_native_utility(kind))
                self.assertFalse(utility_kinds.skips_generation(kind))


if __name__ == "__main__":
    unittest.main()
