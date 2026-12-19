"""Real encodes of short synthetic clips into every offered format (CPU only)."""

import math
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

from ruinedfooocus.core import media_convert


def _write_clip(path, *, video=True, audio=True, seconds=1.0):
    with av.open(str(path), "w") as out:
        v = a = None
        if video:
            v = out.add_stream("libx264", rate=12)
            v.width, v.height, v.pix_fmt = 66, 50, "yuv420p"
        if audio:
            a = out.add_stream("aac" if video else "pcm_s16le", rate=44100)
            a.layout = "stereo"
        if v is not None:
            for i in range(int(12 * seconds)):
                img = np.full((50, 66, 3), (i * 20) % 255, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(img, format="rgb24")
                out.mux(v.encode(frame))
            out.mux(v.encode(None))
        if a is not None:
            total = int(44100 * seconds)
            t = np.arange(total) / 44100
            wave = (0.3 * np.sin(2 * math.pi * 440 * t) * 32767).astype(np.int16)
            stereo = np.vstack([wave, wave])
            fmt = "fltp" if video else "s16"
            data = stereo.astype(np.float32) / 32767 if video else stereo.reshape(1, -1, order="F")
            chunk = 1024
            for start in range(0, total, chunk):
                piece = (
                    data[:, start : start + chunk]
                    if video
                    else data[:, start * 2 : (start + chunk) * 2]
                )
                frame = av.AudioFrame.from_ndarray(
                    np.ascontiguousarray(piece), format=fmt, layout="stereo"
                )
                frame.sample_rate = 44100
                out.mux(a.encode(frame))
            out.mux(a.encode(None))


def _duration(path):
    with av.open(str(path)) as f:
        return (
            float(f.duration / av.time_base) if f.duration else 0.0,
            bool(f.streams.video),
            bool(f.streams.audio),
        )


class MediaConvertTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.video = self.dir / "clip.mp4"
        _write_clip(self.video)
        self.audio = self.dir / "tone.wav"
        _write_clip(self.audio, video=False)

    def test_video_to_every_video_format(self):
        for fmt in ("mkv", "webm", "mov"):
            out = media_convert.convert(self.video, fmt, self.dir / "out")
            seconds, has_video, has_audio = _duration(out)
            self.assertTrue(has_video and has_audio, fmt)
            self.assertAlmostEqual(seconds, 1.0, delta=0.35, msg=fmt)

    def test_audio_to_every_audio_format(self):
        for fmt in ("mp3", "flac", "ogg", "opus", "m4a"):
            out = media_convert.convert(self.audio, fmt, self.dir / "out")
            seconds, has_video, has_audio = _duration(out)
            self.assertTrue(has_audio and not has_video, fmt)
            self.assertAlmostEqual(seconds, 1.0, delta=0.15, msg=fmt)

    def test_soundtrack_of_a_video(self):
        out = media_convert.convert(self.video, "mp3", self.dir / "out")
        self.assertEqual(_duration(out)[1:], (False, True))

    def test_extract_audio(self):
        out = media_convert.extract_audio(self.video, self.dir / "out")
        self.assertEqual(out.suffix, ".wav")
        seconds, has_video, has_audio = _duration(out)
        self.assertEqual((has_video, has_audio), (False, True))
        self.assertAlmostEqual(seconds, 1.0, delta=0.15)
        silent = self.dir / "silent.mp4"
        _write_clip(silent, audio=False)
        self.assertFalse(media_convert.has_audio(silent))
        with self.assertRaises(ValueError):
            media_convert.extract_audio(silent, self.dir / "out")
        with self.assertRaises(ValueError):
            media_convert.extract_audio(self.video, self.dir / "out", "mp4")

    def test_offered_formats(self):
        self.assertNotIn("mp4", media_convert.formats_for(self.video))
        self.assertIn("mkv", media_convert.formats_for(self.video))
        self.assertIn("mp3", media_convert.formats_for(self.video))
        self.assertEqual(
            media_convert.formats_for(self.audio), ["mp3", "flac", "ogg", "opus", "m4a"]
        )
        with self.assertRaises(ValueError):
            media_convert.convert(self.audio, "mp4", self.dir / "out")


if __name__ == "__main__":
    unittest.main()
