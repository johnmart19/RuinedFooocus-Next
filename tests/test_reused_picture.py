"""An exact repeat shows the picture already saved instead of a copy."""

import tempfile
import unittest
from pathlib import Path


class ReusedPictureTests(unittest.TestCase):
    def test_same_pixels_and_settings_reuse_the_saved_file(self):
        from PIL import Image

        from ruinedfooocus.app import async_worker as worker

        with tempfile.TemporaryDirectory() as tmp:
            saved = Path(tmp) / "a.png"
            image = Image.new("RGB", (8, 8), (10, 20, 30))
            image.save(saved)
            worker._remember_picture(image, '{"seed": 1}', saved)
            self.assertEqual(worker._same_picture(image.copy(), '{"seed": 1}'), str(saved))
            # Other settings, or other pixels, are a new picture.
            self.assertIsNone(worker._same_picture(image, '{"seed": 2}'))
            self.assertIsNone(worker._same_picture(Image.new("RGB", (8, 8)), '{"seed": 1}'))
            # A deleted file is not reused.
            saved.unlink()
            self.assertIsNone(worker._same_picture(image, '{"seed": 1}'))


if __name__ == "__main__":
    unittest.main()
