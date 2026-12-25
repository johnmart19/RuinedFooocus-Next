"""Pictures of video and 3D results for Chat's review."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


def cube():
    from ruinedfooocus.core.mesh_export import Document, Material, Primitive

    corners = np.array(
        [[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], dtype=np.float64
    )
    faces = np.array(
        [
            [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
            [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
        ]
    )  # fmt: skip
    return Document(
        primitives=[Primitive(positions=corners, faces=faces, material=0)],
        materials=[Material(name="red", base_color=(0.9, 0.1, 0.1, 1.0))],
    )


class MeshViewTests(unittest.TestCase):
    def test_a_model_is_drawn_from_four_sides_in_its_colour(self):
        from ruinedfooocus.core import mesh_export
        from ruinedfooocus.features.chat import media_review

        with patch.object(mesh_export, "read", return_value=cube()):
            grid = media_review.mesh_views("cube.glb")
        side = media_review.VIEW
        self.assertEqual(grid.size, (side * 2 + 8, side * 2 + 8))
        pixels = np.asarray(grid)
        # Each view shows the red cube in its middle on a dark background.
        for row in (0, 1):
            for column in (0, 1):
                y = row * (side + 8) + side // 2
                x = column * (side + 8) + side // 2
                red, green, _ = pixels[y, x]
                self.assertGreater(red, 80)
                self.assertLess(green, red / 2)
        self.assertLess(pixels[5, 5].max(), 40)

    def test_other_files_are_refused(self):
        from ruinedfooocus.features.chat import media_review

        with self.assertRaises(ValueError):
            media_review.preview(Path("song.wav"), tempfile.mkdtemp())


class VideoStripTests(unittest.TestCase):
    def test_only_the_frames_shown_are_kept(self):
        import av

        from ruinedfooocus.core import media_files
        from ruinedfooocus.features.chat import media_review

        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.mp4"
            with av.open(str(clip), "w") as out:
                stream = out.add_stream("libx264", rate=24)
                stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
                for index in range(40):
                    shade = np.full((48, 64, 3), index * 6, np.uint8)
                    out.mux(stream.encode(av.VideoFrame.from_ndarray(shade, format="rgb24")))
                out.mux(stream.encode(None))
            with patch.object(
                media_files, "upright_image", side_effect=media_files.upright_image
            ) as made:
                strip = np.asarray(media_review.video_strip(clip))
        self.assertEqual(made.call_count, 3)
        middle = strip[strip.shape[0] // 2]
        for place, index in enumerate((4, 20, 36)):
            column = place * (media_review.VIEW + 8) + 100
            self.assertAlmostEqual(int(middle[column, 0]), index * 6, delta=8)

    def test_three_frames_side_by_side(self):
        import av

        from ruinedfooocus.features.chat import media_review

        path = Path(tempfile.mkdtemp()) / "clip.mp4"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
            for index in range(20):
                frame = np.full((48, 64, 3), index * 12, dtype=np.uint8)
                for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                    container.mux(packet)
            for packet in stream.encode():
                container.mux(packet)
        out = media_review.preview(path, path.parent)
        from PIL import Image

        with Image.open(out) as strip:
            self.assertEqual(strip.size, (media_review.VIEW * 3 + 16, media_review.VIEW * 48 // 64))
            left = strip.getpixel((5, 5))[0]
            right = strip.getpixel((strip.width - 5, 5))[0]
        self.assertGreater(right, left)  # Later frames are brighter.


if __name__ == "__main__":
    unittest.main()
