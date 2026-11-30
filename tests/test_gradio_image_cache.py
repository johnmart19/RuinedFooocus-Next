"""Cached output images are never readable half-written."""

from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from ruinedfooocus.ui import gradio_image_cache

ROOT = Path(__file__).resolve().parents[1]


class GradioImageCacheTests(unittest.TestCase):
    def test_rewriting_the_same_image_never_exposes_a_partial_file(self):
        from gradio import processing_utils

        pixels = np.random.default_rng(0).integers(0, 255, (720, 1280, 4), dtype=np.uint8)
        image = Image.fromarray(pixels, "RGBA")
        with TemporaryDirectory() as cache, patch.object(processing_utils, "save_pil_to_cache"):
            gradio_image_cache.install()
            save = processing_utils.save_pil_to_cache
            self.assertIs(save, gradio_image_cache.save_pil_to_cache)
            path = save(image, cache, format="png")
            stop, broken = threading.Event(), []

            def rewrite():
                while not stop.is_set():
                    self.assertEqual(save(image, cache, format="png"), path)

            writer = threading.Thread(target=rewrite)
            writer.start()
            try:
                for _ in range(40):
                    try:
                        with Image.open(path) as opened:
                            opened.load()
                    except (OSError, SyntaxError) as error:
                        broken.append(str(error))
            finally:
                stop.set()
                writer.join()
            self.assertEqual(broken, [])
            self.assertEqual([item.name for item in Path(path).parent.iterdir()], ["image.png"])

    def test_a_truncated_leftover_is_replaced_and_failures_leave_nothing_behind(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "image.png"
            path.write_bytes(b"part")
            gradio_image_cache.publish_once(path, b"complete image")
            self.assertEqual(path.read_bytes(), b"complete image")
            with patch("os.replace", side_effect=OSError("disk")):
                with self.assertRaises(OSError):
                    gradio_image_cache.publish_once(Path(folder) / "other.png", b"data")
            self.assertEqual([item.name for item in Path(folder).iterdir()], ["image.png"])

    def test_the_application_installs_it_before_serving(self):
        app = (ROOT / "ruinedfooocus/ui/app.py").read_text(encoding="utf-8")
        launch = app[app.index("def launch_app(") :]
        self.assertLess(launch.index("gradio_image_cache.install()"), launch.index(".queue("))


if __name__ == "__main__":
    unittest.main()
