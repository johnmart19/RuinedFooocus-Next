"""An exact repeat shows the picture already saved instead of a copy."""

import tempfile
import unittest
from pathlib import Path


class ReusedPictureTests(unittest.TestCase):
    def test_same_pixels_and_settings_reuse_the_saved_file(self):
        from PIL import Image

        from ruinedfooocus.features.gallery import reused_pictures as worker

        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "a.png"
            image = Image.new("RGB", (8, 8), (10, 20, 30))
            image.save(saved)
            worker.remember(image, '{"seed": 1}', saved)
            self.assertEqual(worker.same_picture(image.copy(), '{"seed": 1}'), str(saved))
            # Other settings, or other pixels, are a new picture.
            self.assertIsNone(worker.same_picture(image, '{"seed": 2}'))
            self.assertIsNone(worker.same_picture(Image.new("RGB", (8, 8)), '{"seed": 1}'))
            # A deleted file is not reused.
            saved.unlink()
            self.assertIsNone(worker.same_picture(image, '{"seed": 1}'))


if __name__ == "__main__":
    unittest.main()
