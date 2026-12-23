"""What the Editor says when a painted edit did not do what was asked."""

import io
from pathlib import Path
import tempfile
import unittest

from PIL import Image, ImageDraw

from ruinedfooocus.server.routes.editor import _same_notice, _unchanged_notice


def letters(text):
    picture = Image.new("RGB", (400, 120), (20, 20, 22))
    draw = ImageDraw.Draw(picture)
    for index, letter in enumerate(text):
        draw.text((30 + index * 40, 45), letter, fill=(120, 120, 120), font_size=34)
    return picture


class EditNoticeTests(unittest.TestCase):
    def notice(self, after, prompt, better=False):
        painted = io.BytesIO()
        Image.new("L", (400, 120), 255).save(painted, "PNG")
        with tempfile.TemporaryDirectory() as folder:
            before, result = Path(folder, "before.png"), Path(folder, "after.png")
            letters("CAENRUZA").save(before)
            after.save(result)
            return _unchanged_notice(
                before, [result], painted.getvalue(), prompt=prompt, better=better
            )

    def test_letters_drawn_again_as_others_are_still_there(self):
        remove = "Remove the gray letters completely, with its shadow."
        self.assertIn("still there", self.notice(letters("GAFNKUSA"), remove))
        self.assertIn("Best quality", self.notice(letters("GAFNKUSA"), remove, better=True))
        self.assertIsNone(self.notice(letters(""), remove))
        self.assertIsNone(self.notice(letters("GAFNKUSA"), 'Change it to "GAFNKUSA"'))

    def test_an_unchanged_place_offers_the_better_model(self):
        same = letters("CAENRUZA")
        self.assertIn("Say it in full", self.notice(same, "Change 120 Hz to 90 Hz"))
        self.assertIn("Best quality", self.notice(same, "Change 120 Hz to 90 Hz", better=True))

    def test_a_painted_cutout_changed_what_is_around_it(self):
        cut = letters("CAENRUZA").convert("RGBA")
        cut.putalpha(Image.linear_gradient("L").resize(cut.size))
        self.assertIsNone(self.notice(cut, ""))

    def test_a_tool_that_changed_nothing_says_so(self):
        with tempfile.TemporaryDirectory() as folder:
            before, same, other = (Path(folder, f"{name}.png") for name in ("a", "b", "c"))
            letters("ABC").save(before)
            letters("ABC").save(same)
            letters("ABD").save(other)
            self.assertIn("Nothing changed", _same_notice("image-color", before, [same]))
            self.assertIsNone(_same_notice("image-color", before, [other]))
            self.assertIsNone(_same_notice("upscale", before, [same]))


if __name__ == "__main__":
    unittest.main()
