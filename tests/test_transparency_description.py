"""A transparent image is described as a subject without a background."""

import unittest
from unittest.mock import patch

from PIL import Image

from ruinedfooocus.features.image_processing import interrogate, transparency


def cutout():
    """A red square on a transparent canvas whose hidden pixels are black."""
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    image.paste((255, 0, 0, 255), (16, 16, 48, 48))
    return image


class TransparencyTests(unittest.TestCase):
    def test_only_a_see_through_background_counts_as_transparent(self):
        self.assertTrue(transparency.has_transparent_background(cutout()))
        self.assertFalse(transparency.has_transparent_background(Image.new("RGB", (8, 8))))
        opaque = Image.new("RGBA", (100, 100), (9, 9, 9, 255))
        opaque.putpixel((0, 0), (0, 0, 0, 0))  # A stray pixel is not a background.
        self.assertFalse(transparency.has_transparent_background(opaque))
        palette = Image.new("P", (8, 8), 0)
        palette.info["transparency"] = 0
        self.assertTrue(transparency.has_transparent_background(palette))

    def test_flattening_shows_white_where_the_image_is_transparent(self):
        flat = transparency.flatten(cutout())
        self.assertEqual(flat.mode, "RGB")
        self.assertEqual(flat.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(flat.getpixel((32, 32)), (255, 0, 0))
        self.assertEqual(
            transparency.flatten(Image.new("L", (4, 4), 7)).getpixel((0, 0)), (7, 7, 7)
        )

    def test_tags_name_the_transparent_background_once(self):
        name = transparency.name_transparent_background
        self.assertEqual(
            name("1girl, white background, simple background, red eyes", tags=True),
            "1girl, simple background, red eyes, transparent background",
        )
        self.assertEqual(
            name("1girl, transparent background, dark background", tags=True),
            "1girl, transparent background",
        )
        # A tag that merely contains a colour is kept.
        self.assertIn("white background lighting", name("white background lighting", tags=True))

    def test_prose_names_the_transparent_background(self):
        name = transparency.name_transparent_background
        self.assertEqual(
            name("A girl stands against a plain white background."),
            "A girl stands against a transparent background.",
        )
        self.assertEqual(name("A girl smiling"), "A girl smiling. Transparent background.")
        self.assertEqual(
            name("anime style, white background, transparent background, red eyes"),
            "anime style, transparent background, red eyes",
        )
        self.assertEqual(name(""), "")

    def run_caption(self, image, kind, **options):
        seen = {}

        def engine(picture, prompt, gr, **kwargs):
            seen.update(kwargs, picture=picture)
            return "1girl, black background" if options.get("style") == "tags" else "A girl."

        def submit(operation):
            return operation(object(), "task")

        with (
            patch.dict(interrogate.looks, {kind: engine}),
            patch.object(interrogate, "_identity", return_value=None),
            patch("ruinedfooocus.app.api_runtime.submit", side_effect=submit),
            patch("ruinedfooocus.app.api_runtime.wait_for_result", side_effect=lambda job: job),
        ):
            gr = type("Gr", (), {"Info": staticmethod(lambda *_: None)})
            return interrogate.queued_caption(image, kind, gr, **options), seen

    def test_every_engine_sees_white_and_reports_transparency(self):
        for kind in ("vlm", "florence", "anime", "brainblip"):
            with self.subTest(kind=kind):
                result, seen = self.run_caption(cutout(), kind, style="tags")
                self.assertEqual(seen["picture"].mode, "RGB")
                self.assertEqual(seen["picture"].getpixel((0, 0)), (255, 255, 255))
                self.assertEqual(result, "1girl, transparent background")
        result, seen = self.run_caption(cutout(), "vlm", style="detailed", extra_instructions="x")
        self.assertEqual(result, "A girl. Transparent background.")
        self.assertIn("transparent background", seen["extra_instructions"])
        self.assertTrue(seen["extra_instructions"].startswith("x"))

    def test_an_opaque_image_is_described_unchanged(self):
        result, seen = self.run_caption(Image.new("RGB", (8, 8)), "vlm", style="tags")
        self.assertEqual(result, "1girl, black background")
        self.assertNotIn("transparent", seen["extra_instructions"] or "")

    def test_chat_vision_shows_white_under_transparency(self):
        import base64
        from io import BytesIO

        from ruinedfooocus.features.chat.llama_vision import image_content

        url = image_content(cutout(), lossless=True)["image_url"]["url"]
        sent = Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1])))
        self.assertEqual(sent.convert("RGB").getpixel((0, 0)), (255, 255, 255))


if __name__ == "__main__":
    unittest.main()
