"""Model cards from any publisher media: pictures, animations and videos."""

import unittest
from pathlib import Path
import tempfile

from PIL import Image

from ruinedfooocus.features.models import model_previews
from ruinedfooocus.features.models import model_sources
from test_catalogue_previews import fade_in_clip


class PreviewMediaTests(unittest.TestCase):
    def test_civitai_media_becomes_a_small_static_jpeg_request(self):
        base = "https://image.civitai.com/key/uuid"
        # The host renders a video frame only with transcode=true, and returns
        # a picture's full original when transcode=true is asked for it.
        for original, video, transform in (
            (f"{base}/original=true/132991479.mp4", None, "anim=false,transcode=true,width=320"),
            (f"{base}/original=true/132991479.jpeg", True, "anim=false,transcode=true,width=320"),
            (f"{base}/width=1024/7.gif", None, "anim=false,width=320"),
            (f"{base}/7.png", False, "anim=false,width=320"),
        ):
            with self.subTest(original=original):
                still = model_previews.civitai_still_url(original, 320, video=video)
                self.assertTrue(still.startswith(f"{base}/{transform}/"), still)
                self.assertTrue(still.endswith(".jpeg"))
        self.assertIsNone(model_previews.civitai_still_url("https://example.com/a/b/c.png"))
        self.assertIsNone(model_previews.civitai_still_url("http://image.civitai.com/a/b/c.png"))

    def test_video_bytes_publish_a_bright_still_and_never_replace_artwork(self):
        clip = fade_in_clip()
        self.assertTrue(model_previews.is_video(clip))
        self.assertFalse(model_previews.is_video(bytes.fromhex("89504e470d0a1a0a") + b"0" * 8))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "model.safetensors"
            published = model_previews.write_preview(clip, target)
            with Image.open(published) as still:
                self.assertGreater(max(still.convert("L").getextrema()), 150)
            # A clip fills an empty card but never replaces a published picture.
            with self.assertRaises(ValueError):
                model_previews.write_preview(clip, target)

    def test_broken_video_is_a_value_error(self):
        broken = bytes.fromhex("00000018") + b"ftypmp42" + bytes(64)
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(ValueError):
            model_previews.write_preview(broken, Path(folder) / "model.safetensors")

    def test_hugging_face_clips_rank_after_pictures_and_readme_videos_count(self):
        metadata = dict(
            siblings=[
                dict(rfilename="clip.mp4"),
                dict(rfilename="still.png"),
                dict(rfilename="loop.gif"),
            ]
        )
        urls = model_sources.extract_hf_artwork_urls(metadata, "o/m", "a" * 40, offline=True)
        self.assertEqual([Path(url).name for url in urls], ["still.png", "loop.gif", "clip.mp4"])
        resolved = model_sources._resolve_hf_image_url("media/demo.webm", "o/m", "a" * 40)
        self.assertTrue(resolved.endswith("/media/demo.webm"))
        found = model_sources._HF_README_IMAGE_RE.findall('<video controls src="media/a.mp4">')
        self.assertEqual(found, [("", "media/a.mp4")])


if __name__ == "__main__":
    unittest.main()
