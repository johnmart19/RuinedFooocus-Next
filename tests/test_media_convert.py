"""Real encodes of short synthetic clips into every offered format (CPU only)."""

from fractions import Fraction
import math
import struct
import tempfile
import unittest
import wave
from pathlib import Path

import av
import numpy as np

from ruinedfooocus.core import media_convert, media_files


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
            tone = (0.3 * np.sin(2 * math.pi * 440 * t) * 32767).astype(np.int16)
            stereo = np.vstack([tone, tone])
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

    def _timed_video(self, name, times, *, sound_from=None):
        """A clip whose frames are shown at ``times``; its tone, if any, begins later."""
        path = self.dir / name
        with av.open(str(path), "w") as out:
            v = out.add_stream("libx264", rate=30)
            v.width, v.height, v.pix_fmt = 64, 48, "yuv420p"
            v.codec_context.time_base = Fraction(1, 1000)
            a = out.add_stream("aac", rate=48000) if sound_from is not None else None
            for at in times:
                pixels = np.zeros((48, 64, 3), np.uint8)
                pixels[:24, :32] = 255  # The upper left quarter is white.
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts, frame.time_base = round(at * 1000), Fraction(1, 1000)
                out.mux(v.encode(frame))
            out.mux(v.encode(None))
            if a is not None:
                tone = np.sin(2 * np.pi * 440 * np.arange(48000) / 48000).astype("<f4") * 0.4
                for start in range(0, 48000, 1024):
                    piece = tone[start : start + 1024]
                    frame = av.AudioFrame.from_ndarray(
                        np.stack([piece, piece]), format="fltp", layout="stereo"
                    )
                    frame.sample_rate = 48000
                    frame.pts = start + round(sound_from * 48000)
                    frame.time_base = Fraction(1, 48000)
                    out.mux(a.encode(frame))
                out.mux(a.encode(None))
        return path

    @staticmethod
    def _frame_times(path):
        with av.open(str(path)) as clip:
            return [frame.time for frame in clip.decode(video=0)]

    def test_a_varying_frame_rate_keeps_each_frame_at_its_time(self):
        times = [i / 30 for i in range(15)] + [0.5 + i / 10 for i in range(5)]
        source = self._timed_video("phone.mp4", times)
        for fmt in ("mkv", "mov", "webm"):
            out = media_convert.convert(source, fmt, self.dir / "out")
            for wanted, found in zip(times, self._frame_times(out), strict=True):
                self.assertAlmostEqual(wanted, found, delta=0.002, msg=fmt)

    def test_an_even_frame_rate_stays_even(self):
        source = self._timed_video("even.mp4", [i / 30 for i in range(30)])
        out = media_convert.convert(source, "mov", self.dir / "out")
        with av.open(str(out)) as clip:
            self.assertAlmostEqual(float(clip.streams.video[0].average_rate), 30, delta=0.05)

    def test_sound_that_begins_late_still_does(self):
        source = self._timed_video("late.mp4", [i / 30 for i in range(60)], sound_from=1.0)
        for fmt in ("mkv", "mov", "webm"):
            out = media_convert.convert(source, fmt, self.dir / "out")
            with av.open(str(out)) as clip:
                begins = next(
                    frame.time
                    for frame in clip.decode(audio=0)
                    if np.abs(frame.to_ndarray()).max() > 0.05
                )
            self.assertAlmostEqual(begins, 1.0, delta=0.06, msg=fmt)

    def test_a_video_filmed_sideways_is_turned_upright(self):
        source = self._timed_video("portrait.mp4", [i / 30 for i in range(6)])
        data = bytearray(source.read_bytes())
        # The track header's matrix: a quarter turn to the right, as phones write it.
        at = data.index(b"tkhd") + 44
        data[at : at + 36] = struct.pack(
            ">9i", 0, 65536, 0, -65536, 0, 0, 48 * 65536, 0, 0x40000000
        )
        source.write_bytes(data)
        info = media_files.video_info(source)
        self.assertEqual((info["width"], info["height"]), (48, 64))
        self.assertEqual(media_files.poster(source).size, (48, 64))
        out = media_convert.convert(source, "mkv", self.dir / "out")
        with av.open(str(out)) as clip:
            frame = next(clip.decode(video=0))
        self.assertEqual((frame.width, frame.height, frame.rotation), (48, 64, 0))
        pixels = frame.to_ndarray(format="rgb24")
        self.assertGreater(int(pixels[8, 40].min()), 200)  # White is at the upper right.
        self.assertLess(int(pixels[8, 8].max()), 60)

    def test_sample_rates_an_encoder_lacks_are_lowered(self):
        for rate in (96000, 192000):
            source = self.dir / f"studio-{rate}.wav"
            with wave.open(str(source), "wb") as clip:
                clip.setnchannels(2)
                clip.setsampwidth(2)
                clip.setframerate(rate)
                clip.writeframes(bytes(4 * rate // 4))
            for fmt in ("mp3", "m4a", "opus", "flac"):
                out = media_convert.convert(source, fmt, self.dir / "out")
                self.assertAlmostEqual(_duration(out)[0], 0.25, delta=0.1, msg=(rate, fmt))

    def test_a_file_with_no_sound_in_it_says_so(self):
        source = self.dir / "empty.wav"
        with wave.open(str(source), "wb") as clip:
            clip.setnchannels(1)
            clip.setsampwidth(2)
            clip.setframerate(44100)
        for fmt in ("mp3", "flac"):
            with self.assertRaisesRegex(ValueError, "no sound"):
                media_convert.convert(source, fmt, self.dir / "out")
        self.assertEqual(list((self.dir / "out").iterdir()), [])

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
